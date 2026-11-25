#ifndef HN_FFT_H
#define HN_FFT_H

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifndef HN_PI
#define HN_PI 3.141592653589793238462643383279502884
#endif

/* ============================================================================
 * L1-resident Radix-8x8x8 4-frame-parallel NEON 1024-pt real inverse FFT
 * (c2r, scale = 1/1024) + 4-frame-parallel NEON 240-pt real forward FFT (r2c)
 * + precomputed Hann window tables for direct NEON OLA.
 * ============================================================================ */

static float hn_c2r_cos[256], hn_c2r_sin[256];
static uint16_t hn_inv_rev888[512];
static float hn_tw_s1[8][14];
static float hn_tw_s2[64][14];

static float hn_r2c240_cos[60], hn_r2c240_sin[60];
static float hn_tw120_c[120], hn_tw120_s[120];
static float hn_han240[240];

/* Hann 1024 window + pre-scaled by 2/3 (exact interior OLA COLA divisor = 1.5)
 * + exact edge divisors for first block (b=2: frames 0,1,2) and last block (b=T: frames T-3,T-2,T-1) */
static float hn_win1024[1024];
static float hn_win1024_s[1024];       /* win[i] * (2.0/3.0) for interior 4-frame blocks */
static float hn_inv_env_start[256];    /* 1 / (w[j+512]^2 + w[j+256]^2 + w[j]^2) */
static float hn_inv_env_end[256];      /* 1 / (w[j+768]^2 + w[j+512]^2 + w[j+256]^2) */
static float hn_inv_env_t2[256];       /* 1 / (w[j+512]^2 + w[j+256]^2) for T==2 */
static int hn_fft_inited = 0;

static void hn_fft_init(void) {
    if (hn_fft_inited) return;
    for (int k = 0; k < 256; k++) {
        double a = 2.0 * HN_PI * k / 1024.0;
        hn_c2r_cos[k] = (float)cos(a);
        hn_c2r_sin[k] = (float)sin(a);
    }
    for (int a = 0; a < 8; a++)
      for (int b = 0; b < 8; b++)
        for (int c = 0; c < 8; c++) {
            int dst = (a * 8 + b) * 8 + c;
            int src = (c * 8 + b) * 8 + a;
            hn_inv_rev888[src] = (uint16_t)dst;
        }
    for (int j = 0; j < 8; j++) {
        for (int m = 1; m <= 7; m++) {
            double ang = 2.0 * HN_PI * (j * m) / 64.0;
            hn_tw_s1[j][2 * (m - 1)]     = (float)cos(ang);
            hn_tw_s1[j][2 * (m - 1) + 1] = (float)sin(ang);
        }
    }
    for (int j = 0; j < 64; j++) {
        for (int m = 1; m <= 7; m++) {
            double ang = 2.0 * HN_PI * (j * m) / 512.0;
            hn_tw_s2[j][2 * (m - 1)]     = (float)cos(ang);
            hn_tw_s2[j][2 * (m - 1) + 1] = (float)sin(ang);
        }
    }
    for (int k = 0; k < 60; k++) {
        double ang = -2.0 * HN_PI * k / 240.0;
        hn_r2c240_cos[k] = (float)cos(ang);
        hn_r2c240_sin[k] = (float)sin(ang);
    }
    for (int k = 0; k < 120; k++) {
        double ang = -2.0 * HN_PI * k / 120.0;
        hn_tw120_c[k] = (float)cos(ang);
        hn_tw120_s[k] = (float)sin(ang);
    }
    for (int i = 0; i < 240; i++) {
        hn_han240[i] = (float)(0.5 - 0.5 * cos(2.0 * HN_PI * i / 239.0));
    }
    for (int i = 0; i < 1024; i++) {
        hn_win1024[i] = (float)(0.5 - 0.5 * cos(2.0 * HN_PI * i / 1024.0));
    }
    for (int j = 0; j < 256; j++) {
        float w0 = hn_win1024[j], w1 = hn_win1024[j + 256], w2 = hn_win1024[j + 512], w3 = hn_win1024[j + 768];
        float e_full = w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3;
        float inv_full = 1.0f / e_full;
        hn_win1024_s[j]       = w0 * inv_full;
        hn_win1024_s[j + 256] = w1 * inv_full;
        hn_win1024_s[j + 512] = w2 * inv_full;
        hn_win1024_s[j + 768] = w3 * inv_full;
        hn_inv_env_start[j] = 1.0f / (w0 * w0 + w1 * w1 + w2 * w2);
        hn_inv_env_end[j]   = 1.0f / (w1 * w1 + w2 * w2 + w3 * w3);
        hn_inv_env_t2[j]    = 1.0f / (w1 * w1 + w2 * w2);
    }
    hn_fft_inited = 1;
}

static inline void hn_rad8_inv(
    float32x4_t x0r, float32x4_t x0i, float32x4_t x1r, float32x4_t x1i,
    float32x4_t x2r, float32x4_t x2i, float32x4_t x3r, float32x4_t x3i,
    float32x4_t x4r, float32x4_t x4i, float32x4_t x5r, float32x4_t x5i,
    float32x4_t x6r, float32x4_t x6i, float32x4_t x7r, float32x4_t x7i,
    float32x4_t *yr, float32x4_t *yi, int sp) {
    const float32x4_t kS = vdupq_n_f32(0.7071067811865475244f);
    float32x4_t e0r = vaddq_f32(x0r, x4r), e0i = vaddq_f32(x0i, x4i);
    float32x4_t e1r = vsubq_f32(x0r, x4r), e1i = vsubq_f32(x0i, x4i);
    float32x4_t e2r = vaddq_f32(x2r, x6r), e2i = vaddq_f32(x2i, x6i);
    float32x4_t e3r = vsubq_f32(x2r, x6r), e3i = vsubq_f32(x2i, x6i);
    float32x4_t E0r = vaddq_f32(e0r, e2r), E0i = vaddq_f32(e0i, e2i);
    float32x4_t E2r = vsubq_f32(e0r, e2r), E2i = vsubq_f32(e0i, e2i);
    float32x4_t E1r = vsubq_f32(e1r, e3i), E1i = vaddq_f32(e1i, e3r);
    float32x4_t E3r = vaddq_f32(e1r, e3i), E3i = vsubq_f32(e1i, e3r);

    float32x4_t o0r = vaddq_f32(x1r, x5r), o0i = vaddq_f32(x1i, x5i);
    float32x4_t o1r = vsubq_f32(x1r, x5r), o1i = vsubq_f32(x1i, x5i);
    float32x4_t o2r = vaddq_f32(x3r, x7r), o2i = vaddq_f32(x3i, x7i);
    float32x4_t o3r = vsubq_f32(x3r, x7r), o3i = vsubq_f32(x3i, x7i);
    float32x4_t O0r = vaddq_f32(o0r, o2r), O0i = vaddq_f32(o0i, o2i);
    float32x4_t O2r = vsubq_f32(o0r, o2r), O2i = vsubq_f32(o0i, o2i);
    float32x4_t O1r = vsubq_f32(o1r, o3i), O1i = vaddq_f32(o1i, o3r);
    float32x4_t O3r = vaddq_f32(o1r, o3i), O3i = vsubq_f32(o1i, o3r);

    yr[0 * sp] = vaddq_f32(E0r, O0r); yi[0 * sp] = vaddq_f32(E0i, O0i);
    yr[4 * sp] = vsubq_f32(E0r, O0r); yi[4 * sp] = vsubq_f32(E0i, O0i);
    float32x4_t u1r = vmulq_f32(vsubq_f32(O1r, O1i), kS), u1i = vmulq_f32(vaddq_f32(O1r, O1i), kS);
    yr[1 * sp] = vaddq_f32(E1r, u1r); yi[1 * sp] = vaddq_f32(E1i, u1i);
    yr[5 * sp] = vsubq_f32(E1r, u1r); yi[5 * sp] = vsubq_f32(E1i, u1i);
    yr[2 * sp] = vsubq_f32(E2r, O2i); yi[2 * sp] = vaddq_f32(E2i, O2r);
    yr[6 * sp] = vaddq_f32(E2r, O2i); yi[6 * sp] = vsubq_f32(E2i, O2r);
    float32x4_t u3r = vmulq_f32(vaddq_f32(O3r, O3i), kS), u3i = vmulq_f32(vsubq_f32(O3r, O3i), kS);
    yr[3 * sp] = vsubq_f32(E3r, u3r); yi[3 * sp] = vaddq_f32(E3i, u3i);
    yr[7 * sp] = vaddq_f32(E3r, u3r); yi[7 * sp] = vsubq_f32(E3i, u3i);
}

static void hn_ifft512_888(float32x4_t yr[512], float32x4_t yi[512]) {
    for (int b = 0; b < 512; b += 8) {
        hn_rad8_inv(yr[b+0],yi[b+0], yr[b+1],yi[b+1], yr[b+2],yi[b+2], yr[b+3],yi[b+3],
                    yr[b+4],yi[b+4], yr[b+5],yi[b+5], yr[b+6],yi[b+6], yr[b+7],yi[b+7],
                    yr + b, yi + b, 1);
    }
    #define HN_CM(idx, k) \
        float32x4_t c##k = vdupq_n_f32(tw[2*(k-1)]), s##k = vdupq_n_f32(tw[2*(k-1)+1]); \
        float32x4_t a##k##r = yr[idx], a##k##i = yi[idx]; \
        float32x4_t x##k##r = vfmsq_f32(vmulq_f32(a##k##r, c##k), a##k##i, s##k); \
        float32x4_t x##k##i = vfmaq_f32(vmulq_f32(a##k##i, c##k), a##k##r, s##k);
    for (int b = 0; b < 512; b += 64) {
        hn_rad8_inv(yr[b+0],yi[b+0], yr[b+8],yi[b+8], yr[b+16],yi[b+16], yr[b+24],yi[b+24],
                    yr[b+32],yi[b+32], yr[b+40],yi[b+40], yr[b+48],yi[b+48], yr[b+56],yi[b+56],
                    yr + b, yi + b, 8);
        for (int j = 1; j < 8; j++) {
            const float *tw = hn_tw_s1[j];
            int i = b + j;
            HN_CM(i+8,1) HN_CM(i+16,2) HN_CM(i+24,3) HN_CM(i+32,4) HN_CM(i+40,5) HN_CM(i+48,6) HN_CM(i+56,7)
            hn_rad8_inv(yr[i],yi[i], x1r,x1i, x2r,x2i, x3r,x3i, x4r,x4i, x5r,x5i, x6r,x6i, x7r,x7i, yr+i, yi+i, 8);
        }
    }
    hn_rad8_inv(yr[0],yi[0], yr[64],yi[64], yr[128],yi[128], yr[192],yi[192],
                yr[256],yi[256], yr[320],yi[320], yr[384],yi[384], yr[448],yi[448],
                yr, yi, 64);
    for (int j = 1; j < 64; j++) {
        const float *tw = hn_tw_s2[j];
        HN_CM(j+64,1) HN_CM(j+128,2) HN_CM(j+192,3) HN_CM(j+256,4) HN_CM(j+320,5) HN_CM(j+384,6) HN_CM(j+448,7)
        hn_rad8_inv(yr[j],yi[j], x1r,x1i, x2r,x2i, x3r,x3i, x4r,x4i, x5r,x5i, x6r,x6i, x7r,x7i, yr+j, yi+j, 64);
    }
    #undef HN_CM
}

/* 1024-pt c2r (scale 1/1024) from SoA4 complex spectrum zr[513], zi[513] -> nf (1..4) frames at framed_out.
 * Bins 0 and 512 are assumed 0 if zero_dc_nyq != 0 (true for sanoTTS). */
static inline void hn_c2r1024_soa4(const float32x4_t zr[513], const float32x4_t zi[513],
                                   float *framed_out, int nf, int zero_dc_nyq) {
    float32x4_t yr[512], yi[512];
    const float32x4_t kScale = vdupq_n_f32(0.5f / 512.0f);
    if (zero_dc_nyq) {
        yr[0] = vdupq_n_f32(0.0f);
        yi[0] = vdupq_n_f32(0.0f);
    } else {
        yr[0] = vmulq_f32(vaddq_f32(zr[0], zr[512]), kScale);
        yi[0] = vmulq_f32(vsubq_f32(zr[0], zr[512]), kScale);
    }
    float32x4_t k2 = vdupq_n_f32(1.0f / 512.0f);
    yr[hn_inv_rev888[256]] = vmulq_f32(zr[256], k2);
    yi[hn_inv_rev888[256]] = vnegq_f32(vmulq_f32(zi[256], k2));
    for (int k = 1; k < 256; k++) {
        int mk = 512 - k;
        float32x4_t zkr = zr[k], zki = zi[k], zmr = zr[mk], zmi = zi[mk];
        float32x4_t er = vaddq_f32(zkr, zmr), ei = vsubq_f32(zki, zmi);
        float32x4_t dr = vsubq_f32(zkr, zmr), di = vaddq_f32(zki, zmi);
        float32x4_t c = vdupq_n_f32(hn_c2r_cos[k]), s = vdupq_n_f32(hn_c2r_sin[k]);
        float32x4_t xor_ = vfmsq_f32(vmulq_f32(dr, c), di, s);
        float32x4_t xoi_ = vfmaq_f32(vmulq_f32(dr, s), di, c);
        int d1 = hn_inv_rev888[k], d2 = hn_inv_rev888[mk];
        yr[d1] = vmulq_f32(vsubq_f32(er, xoi_), kScale);
        yi[d1] = vmulq_f32(vaddq_f32(ei, xor_), kScale);
        yr[d2] = vmulq_f32(vaddq_f32(er, xoi_), kScale);
        yi[d2] = vmulq_f32(vsubq_f32(xor_, ei), kScale);
    }
    hn_ifft512_888(yr, yi);
    if (nf == 4) {
        float *o0 = framed_out, *o1 = framed_out + 1024, *o2 = framed_out + 2048, *o3 = framed_out + 3072;
        for (int m = 0; m < 512; m += 2) {
            float32x4_t v0 = yr[m], v1 = yi[m], v2 = yr[m + 1], v3 = yi[m + 1];
            float32x4_t t00 = vtrn1q_f32(v0, v1), t01 = vtrn2q_f32(v0, v1);
            float32x4_t t10 = vtrn1q_f32(v2, v3), t11 = vtrn2q_f32(v2, v3);
            vst1q_f32(o0 + 2 * m, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t00), vreinterpretq_f64_f32(t10))));
            vst1q_f32(o1 + 2 * m, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01), vreinterpretq_f64_f32(t11))));
            vst1q_f32(o2 + 2 * m, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t00), vreinterpretq_f64_f32(t10))));
            vst1q_f32(o3 + 2 * m, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01), vreinterpretq_f64_f32(t11))));
        }
    } else {
        float tmp[4][4];
        for (int m = 0; m < 512; m += 2) {
            float32x4_t v0 = yr[m], v1 = yi[m], v2 = yr[m + 1], v3 = yi[m + 1];
            float32x4_t t00 = vtrn1q_f32(v0, v1), t01 = vtrn2q_f32(v0, v1);
            float32x4_t t10 = vtrn1q_f32(v2, v3), t11 = vtrn2q_f32(v2, v3);
            vst1q_f32(tmp[0], vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t00), vreinterpretq_f64_f32(t10))));
            vst1q_f32(tmp[1], vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01), vreinterpretq_f64_f32(t11))));
            vst1q_f32(tmp[2], vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t00), vreinterpretq_f64_f32(t10))));
            for (int f = 0; f < nf; f++) vst1q_f32(framed_out + (size_t)f * 1024 + 2 * m, vld1q_f32(tmp[f]));
        }
    }
}

/* 4-frame-parallel NEON 240-pt real forward FFT -> (all_power, hf_power) for consonant lift */
static inline void hn_rfft240_power4(const float *f0, const float *f1, const float *f2, const float *f3,
                                     int k0, double out_all[4], double out_hf[4]) {
    float32x4_t ar[120], ai[120], br[120], bi[120];
    for (int m = 0; m < 120; m += 2) {
        float32x4_t hv = vld1q_f32(hn_han240 + 2 * m);
        float32x4_t x0 = vmulq_f32(vld1q_f32(f0 + 2 * m), hv);
        float32x4_t x1 = vmulq_f32(vld1q_f32(f1 + 2 * m), hv);
        float32x4_t x2 = vmulq_f32(vld1q_f32(f2 + 2 * m), hv);
        float32x4_t x3 = vmulq_f32(vld1q_f32(f3 + 2 * m), hv);
        float32x4_t t00 = vtrn1q_f32(x0, x1), t01 = vtrn2q_f32(x0, x1);
        float32x4_t t10 = vtrn1q_f32(x2, x3), t11 = vtrn2q_f32(x2, x3);
        ar[m]     = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t00), vreinterpretq_f64_f32(t10)));
        ai[m]     = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01), vreinterpretq_f64_f32(t11)));
        ar[m + 1] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t00), vreinterpretq_f64_f32(t10)));
        ai[m + 1] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01), vreinterpretq_f64_f32(t11)));
    }
    /* Stage 1: radix-5 (24 groups) */
    {
        const float32x4_t c1 = vdupq_n_f32(0.30901699437494742f);
        const float32x4_t s1 = vdupq_n_f32(-0.95105651629515357f);
        const float32x4_t c2 = vdupq_n_f32(-0.80901699437494742f);
        const float32x4_t s2 = vdupq_n_f32(-0.58778525229247313f);
        for (int p = 0; p < 24; p++) {
            float32x4_t x0r = ar[p],      x0i = ai[p];
            float32x4_t x1r = ar[p + 24], x1i = ai[p + 24];
            float32x4_t x2r = ar[p + 48], x2i = ai[p + 48];
            float32x4_t x3r = ar[p + 72], x3i = ai[p + 72];
            float32x4_t x4r = ar[p + 96], x4i = ai[p + 96];
            float32x4_t t1r = vaddq_f32(x1r, x4r), t1i = vaddq_f32(x1i, x4i);
            float32x4_t t2r = vaddq_f32(x2r, x3r), t2i = vaddq_f32(x2i, x3i);
            float32x4_t t3r = vsubq_f32(x1r, x4r), t3i = vsubq_f32(x1i, x4i);
            float32x4_t t4r = vsubq_f32(x2r, x3r), t4i = vsubq_f32(x2i, x3i);
            int o = p * 5;
            br[o] = vaddq_f32(x0r, vaddq_f32(t1r, t2r));
            bi[o] = vaddq_f32(x0i, vaddq_f32(t1i, t2i));
            float32x4_t m1r = vfmaq_f32(vfmaq_f32(x0r, t1r, c1), t2r, c2);
            float32x4_t m1i = vfmaq_f32(vfmaq_f32(x0i, t1i, c1), t2i, c2);
            float32x4_t m2r = vfmaq_f32(vfmaq_f32(x0r, t1r, c2), t2r, c1);
            float32x4_t m2i = vfmaq_f32(vfmaq_f32(x0i, t1i, c2), t2i, c1);
            float32x4_t n1r = vfmaq_f32(vmulq_f32(t3i, s1), t4i, s2);
            float32x4_t n1i = vfmaq_f32(vmulq_f32(t3r, s1), t4r, s2);
            float32x4_t n2r = vfmsq_f32(vmulq_f32(t3i, s2), t4i, s1);
            float32x4_t n2i = vfmsq_f32(vmulq_f32(t3r, s2), t4r, s1);
            br[o + 1] = vsubq_f32(m1r, n1r); bi[o + 1] = vaddq_f32(m1i, n1i);
            br[o + 4] = vaddq_f32(m1r, n1r); bi[o + 4] = vsubq_f32(m1i, n1i);
            br[o + 2] = vsubq_f32(m2r, n2r); bi[o + 2] = vaddq_f32(m2i, n2i);
            br[o + 3] = vaddq_f32(m2r, n2r); bi[o + 3] = vsubq_f32(m2i, n2i);
        }
    }
    /* Stage 2: radix-3 (8 groups) */
    {
        const float32x4_t c3 = vdupq_n_f32(-0.5f);
        const float32x4_t s3 = vdupq_n_f32(-0.86602540378443865f);
        for (int p = 0; p < 8; p++) {
            for (int j = 0; j < 5; j++) {
                int i0 = p * 5 + j, i1 = i0 + 40, i2 = i0 + 80;
                float32x4_t x0r = br[i0], x0i = bi[i0];
                float32x4_t x1r = br[i1], x1i = bi[i1];
                float32x4_t x2r = br[i2], x2i = bi[i2];
                if (j > 0) {
                    int k1 = j * 8, k2 = (j * 16) % 120;
                    float32x4_t wc1 = vdupq_n_f32(hn_tw120_c[k1]), ws1 = vdupq_n_f32(hn_tw120_s[k1]);
                    float32x4_t wc2 = vdupq_n_f32(hn_tw120_c[k2]), ws2 = vdupq_n_f32(hn_tw120_s[k2]);
                    float32x4_t t;
                    t = vfmsq_f32(vmulq_f32(x1r, wc1), x1i, ws1); x1i = vfmaq_f32(vmulq_f32(x1i, wc1), x1r, ws1); x1r = t;
                    t = vfmsq_f32(vmulq_f32(x2r, wc2), x2i, ws2); x2i = vfmaq_f32(vmulq_f32(x2i, wc2), x2r, ws2); x2r = t;
                }
                float32x4_t t1r = vaddq_f32(x1r, x2r), t1i = vaddq_f32(x1i, x2i);
                float32x4_t t2r = vsubq_f32(x1r, x2r), t2i = vsubq_f32(x1i, x2i);
                int o = p * 15 + j;
                ar[o] = vaddq_f32(x0r, t1r); ai[o] = vaddq_f32(x0i, t1i);
                float32x4_t mr = vfmaq_f32(x0r, t1r, c3), mi = vfmaq_f32(x0i, t1i, c3);
                float32x4_t nr = vmulq_f32(t2i, s3), ni = vmulq_f32(t2r, s3);
                ar[o + 5]  = vsubq_f32(mr, nr); ai[o + 5]  = vaddq_f32(mi, ni);
                ar[o + 10] = vaddq_f32(mr, nr); ai[o + 10] = vsubq_f32(mi, ni);
            }
        }
    }
    /* Stage 3: radix-2 (4 groups) */
    for (int p = 0; p < 4; p++) {
        for (int j = 0; j < 15; j++) {
            int i0 = p * 15 + j, i1 = i0 + 60;
            float32x4_t x0r = ar[i0], x0i = ai[i0], x1r = ar[i1], x1i = ai[i1];
            if (j > 0) {
                int k = j * 4;
                float32x4_t wc = vdupq_n_f32(hn_tw120_c[k]), ws = vdupq_n_f32(hn_tw120_s[k]);
                float32x4_t t = vfmsq_f32(vmulq_f32(x1r, wc), x1i, ws);
                x1i = vfmaq_f32(vmulq_f32(x1i, wc), x1r, ws); x1r = t;
            }
            int o = p * 30 + j;
            br[o]      = vaddq_f32(x0r, x1r); bi[o]      = vaddq_f32(x0i, x1i);
            br[o + 15] = vsubq_f32(x0r, x1r); bi[o + 15] = vsubq_f32(x0i, x1i);
        }
    }
    /* Stage 4: radix-4 (1 group, forward) */
    for (int j = 0; j < 30; j++) {
        float32x4_t x0r = br[j], x0i = bi[j];
        float32x4_t x1r = br[j + 30], x1i = bi[j + 30];
        float32x4_t x2r = br[j + 60], x2i = bi[j + 60];
        float32x4_t x3r = br[j + 90], x3i = bi[j + 90];
        if (j > 0) {
            int k1 = j, k2 = (j * 2) % 120, k3 = (j * 3) % 120;
            float32x4_t c1 = vdupq_n_f32(hn_tw120_c[k1]), s1 = vdupq_n_f32(hn_tw120_s[k1]);
            float32x4_t c2 = vdupq_n_f32(hn_tw120_c[k2]), s2 = vdupq_n_f32(hn_tw120_s[k2]);
            float32x4_t c3 = vdupq_n_f32(hn_tw120_c[k3]), s3 = vdupq_n_f32(hn_tw120_s[k3]);
            float32x4_t t;
            t = vfmsq_f32(vmulq_f32(x1r, c1), x1i, s1); x1i = vfmaq_f32(vmulq_f32(x1i, c1), x1r, s1); x1r = t;
            t = vfmsq_f32(vmulq_f32(x2r, c2), x2i, s2); x2i = vfmaq_f32(vmulq_f32(x2i, c2), x2r, s2); x2r = t;
            t = vfmsq_f32(vmulq_f32(x3r, c3), x3i, s3); x3i = vfmaq_f32(vmulq_f32(x3i, c3), x3r, s3); x3r = t;
        }
        float32x4_t t0r = vaddq_f32(x0r, x2r), t0i = vaddq_f32(x0i, x2i);
        float32x4_t t1r = vsubq_f32(x0r, x2r), t1i = vsubq_f32(x0i, x2i);
        float32x4_t t2r = vaddq_f32(x1r, x3r), t2i = vaddq_f32(x1i, x3i);
        float32x4_t t3r = vsubq_f32(x1r, x3r), t3i = vsubq_f32(x1i, x3i);
        ar[j]      = vaddq_f32(t0r, t2r); ai[j]      = vaddq_f32(t0i, t2i);
        ar[j + 60] = vsubq_f32(t0r, t2r); ai[j + 60] = vsubq_f32(t0i, t2i);
        ar[j + 30] = vaddq_f32(t1r, t3i); ai[j + 30] = vsubq_f32(t1i, t3r);
        ar[j + 90] = vsubq_f32(t1r, t3i); ai[j + 90] = vaddq_f32(t1i, t3r);
    }

    float64x2_t all_lo = vdupq_n_f64(0.0), all_hi = vdupq_n_f64(0.0);
    float64x2_t hf_lo  = vdupq_n_f64(0.0), hf_hi  = vdupq_n_f64(0.0);
    #define HN_ACC_PWR(vr, vi, bin) do { \
        float64x2_t r0 = vcvt_f64_f32(vget_low_f32(vr)), r1 = vcvt_high_f64_f32(vr); \
        float64x2_t i0 = vcvt_f64_f32(vget_low_f32(vi)), i1 = vcvt_high_f64_f32(vi); \
        float64x2_t p0 = vfmaq_f64(vmulq_f64(r0, r0), i0, i0); \
        float64x2_t p1 = vfmaq_f64(vmulq_f64(r1, r1), i1, i1); \
        all_lo = vaddq_f64(all_lo, p0); all_hi = vaddq_f64(all_hi, p1); \
        if ((bin) >= k0) { hf_lo = vaddq_f64(hf_lo, p0); hf_hi = vaddq_f64(hf_hi, p1); } \
    } while (0)
    {
        float32x4_t z0 = vaddq_f32(ar[0], ai[0]), zN = vsubq_f32(ar[0], ai[0]), zero = vdupq_n_f32(0.0f);
        HN_ACC_PWR(z0, zero, 0);
        HN_ACC_PWR(zN, zero, 120);
        HN_ACC_PWR(ar[60], ai[60], 60);
    }
    const float32x4_t kH = vdupq_n_f32(0.5f);
    for (int k = 1; k < 60; k++) {
        int mk = 120 - k;
        float32x4_t ykr = ar[k], yki = ai[k], ymr = ar[mk], ymi = ai[mk];
        float32x4_t er = vmulq_f32(vaddq_f32(ykr, ymr), kH);
        float32x4_t ei = vmulq_f32(vsubq_f32(yki, ymi), kH);
        float32x4_t or_ = vmulq_f32(vaddq_f32(yki, ymi), kH);
        float32x4_t oi_ = vmulq_f32(vsubq_f32(ymr, ykr), kH);
        float32x4_t c = vdupq_n_f32(hn_r2c240_cos[k]), s = vdupq_n_f32(hn_r2c240_sin[k]);
        float32x4_t tr = vfmsq_f32(vmulq_f32(or_, c), oi_, s);
        float32x4_t ti = vfmaq_f32(vmulq_f32(oi_, c), or_, s);
        HN_ACC_PWR(vaddq_f32(er, tr), vaddq_f32(ei, ti), k);
        HN_ACC_PWR(vsubq_f32(er, tr), vsubq_f32(ti, ei), mk);
    }
    #undef HN_ACC_PWR
    vst1q_f64(out_all, all_lo); vst1q_f64(out_all + 2, all_hi);
    vst1q_f64(out_hf,  hf_lo);  vst1q_f64(out_hf + 2,  hf_hi);
}

#endif /* HN_FFT_H */
