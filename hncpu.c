/* hncpu.c -- heart-nano's frame-level layers on the CPU, for splitting one sentence between CPU cores and
 * the GPU (2026-10-08). Same math as hn_np.py / hngpu.c (acoustic frame stage + merged embed conv + ConvNeXt
 * decoder). Every step is per-frame except the convolutions, which see at most 27 frames either side, so a
 * piece computed with 27 frames of overlap gives exactly the same frames as the whole sentence.
 *
 * hn_cpu_decode(w, x, T, a, b, threads, spec):   w = 61 weight pointers in the order of hn_gpu.py CPU_ORDER,
 *   x = (40, T) rows: 34 frame inputs, 1 "inside" row (all 1), 4 noise rows, then 1 spare row;
 *   writes spectrum rows spec[t * 1026 ..] for frames a <= t < b, split over `threads` pthreads.
 * Build: make
 */
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define HALO 27
#ifdef PROF
#include <stdio.h>
#include <time.h>
static double pnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static double pt[16]; static const char *pn[16] = {"frame stage", "embed", "ln", "dw", "pw1", "gelu", "pw2", "head", "transpose"};
#define TICK(i) do { double n_ = pnow(); if (j->a == 0) pt[i] += n_ - p_; p_ = n_; } while (0)
void hn_prof(void) { for (int i = 0; i < 9; i++) fprintf(stderr, "%-12s %6.1f ms\n", pn[i], pt[i]); }
#else
#define TICK(i)
#endif

/* y = conv(x (cin, T), w (cout, cin, K)) + b, zero padding K/2. NEON inner block: 4 output channels x 16 time
 * steps in 16 registers; per input channel and tap, 4 weights (one load) times 16 inputs (4 loads) = 16 FMAs.
 * rows_ld > 0 writes (T, rows_ld) rows instead of (cout, T) -- the layout the iSTFT wants. */
static void conv_any(const float *in, int cin, int T, const float *w, const float *b, int cout, int K, float *out, int rows_ld) {
    int pad = K / 2, Tr = (T + 15) & ~15, P = Tr + 2 * pad + 16, co4 = (cout + 3) & ~3, R = cin * K;
    float *xp = calloc((size_t)cin * P, sizeof(float));          /* zero-padded copy: no edge checks inside */
    for (int c = 0; c < cin; c++) memcpy(xp + (size_t)c * P + pad, in + (size_t)c * T, sizeof(float) * T);
    float *wt = calloc((size_t)R * co4 + co4, sizeof(float));   /* [cin*K][cout rounded up to 4], then bias */
    for (int o = 0; o < cout; o++) {
        for (int r = 0; r < R; r++) wt[(size_t)r * co4 + o] = w[(size_t)o * R + r];
        wt[(size_t)R * co4 + o] = b[o];
    }
    /* 1x1 layers: repack so the inner loop reads ONE sequential stream each for inputs and weights
     * (inputs [16-step block][cin][16], weights [4-channel block][cin][4]) instead of cin separate rows. */
    float *xb = NULL, *wb = NULL;
    if (K == 1) {
        int nb = Tr / 16;
        xb = malloc(sizeof(float) * (size_t)nb * cin * 16);
        for (int tb = 0; tb < nb; tb++)
            for (int c = 0; c < cin; c++) memcpy(xb + ((size_t)tb * cin + c) * 16, xp + (size_t)c * P + tb * 16, 64);
        wb = malloc(sizeof(float) * (size_t)co4 * cin);
        for (int ob = 0; ob < co4 / 4; ob++)
            for (int c = 0; c < cin; c++) memcpy(wb + ((size_t)ob * cin + c) * 4, wt + (size_t)c * co4 + ob * 4, 16);
    }
    for (int o0 = 0; o0 < cout; o0 += 4) {
        int no = cout - o0 < 4 ? cout - o0 : 4;
        float32x4_t bv = vld1q_f32(wt + (size_t)R * co4 + o0);
        for (int t0 = 0; t0 < T; t0 += 16) {
            float32x4_t a[4][4];
            for (int j = 0; j < 4; j++) {
                float32x4_t bj = vdupq_n_f32(vgetq_lane_f32(bv, 0));
                if (j == 1) bj = vdupq_n_f32(vgetq_lane_f32(bv, 1));
                if (j == 2) bj = vdupq_n_f32(vgetq_lane_f32(bv, 2));
                if (j == 3) bj = vdupq_n_f32(vgetq_lane_f32(bv, 3));
                for (int q = 0; q < 4; q++) a[j][q] = bj;
            }
            if (K == 1) {
                const float *xq = xb + (size_t)(t0 / 16) * cin * 16, *wq = wb + (size_t)(o0 / 4) * cin * 4;
                for (int c = 0; c < cin; c++, xq += 16, wq += 4) {
                    float32x4_t wv = vld1q_f32(wq);
                    float32x4_t x0 = vld1q_f32(xq), x1 = vld1q_f32(xq + 4), x2 = vld1q_f32(xq + 8), x3 = vld1q_f32(xq + 12);
                    a[0][0] = vfmaq_laneq_f32(a[0][0], x0, wv, 0); a[0][1] = vfmaq_laneq_f32(a[0][1], x1, wv, 0);
                    a[0][2] = vfmaq_laneq_f32(a[0][2], x2, wv, 0); a[0][3] = vfmaq_laneq_f32(a[0][3], x3, wv, 0);
                    a[1][0] = vfmaq_laneq_f32(a[1][0], x0, wv, 1); a[1][1] = vfmaq_laneq_f32(a[1][1], x1, wv, 1);
                    a[1][2] = vfmaq_laneq_f32(a[1][2], x2, wv, 1); a[1][3] = vfmaq_laneq_f32(a[1][3], x3, wv, 1);
                    a[2][0] = vfmaq_laneq_f32(a[2][0], x0, wv, 2); a[2][1] = vfmaq_laneq_f32(a[2][1], x1, wv, 2);
                    a[2][2] = vfmaq_laneq_f32(a[2][2], x2, wv, 2); a[2][3] = vfmaq_laneq_f32(a[2][3], x3, wv, 2);
                    a[3][0] = vfmaq_laneq_f32(a[3][0], x0, wv, 3); a[3][1] = vfmaq_laneq_f32(a[3][1], x1, wv, 3);
                    a[3][2] = vfmaq_laneq_f32(a[3][2], x2, wv, 3); a[3][3] = vfmaq_laneq_f32(a[3][3], x3, wv, 3);
                }
            }
            const float *wp = wt + o0;
            for (int c = 0; K > 1 && c < cin; c++) {
                const float *xc = xp + (size_t)c * P + t0;
                for (int k = 0; k < K; k++, wp += co4) {
                    float32x4_t wv = vld1q_f32(wp);
                    float32x4_t x0 = vld1q_f32(xc + k), x1 = vld1q_f32(xc + k + 4), x2 = vld1q_f32(xc + k + 8), x3 = vld1q_f32(xc + k + 12);
                    a[0][0] = vfmaq_laneq_f32(a[0][0], x0, wv, 0); a[0][1] = vfmaq_laneq_f32(a[0][1], x1, wv, 0);
                    a[0][2] = vfmaq_laneq_f32(a[0][2], x2, wv, 0); a[0][3] = vfmaq_laneq_f32(a[0][3], x3, wv, 0);
                    a[1][0] = vfmaq_laneq_f32(a[1][0], x0, wv, 1); a[1][1] = vfmaq_laneq_f32(a[1][1], x1, wv, 1);
                    a[1][2] = vfmaq_laneq_f32(a[1][2], x2, wv, 1); a[1][3] = vfmaq_laneq_f32(a[1][3], x3, wv, 1);
                    a[2][0] = vfmaq_laneq_f32(a[2][0], x0, wv, 2); a[2][1] = vfmaq_laneq_f32(a[2][1], x1, wv, 2);
                    a[2][2] = vfmaq_laneq_f32(a[2][2], x2, wv, 2); a[2][3] = vfmaq_laneq_f32(a[2][3], x3, wv, 2);
                    a[3][0] = vfmaq_laneq_f32(a[3][0], x0, wv, 3); a[3][1] = vfmaq_laneq_f32(a[3][1], x1, wv, 3);
                    a[3][2] = vfmaq_laneq_f32(a[3][2], x2, wv, 3); a[3][3] = vfmaq_laneq_f32(a[3][3], x3, wv, 3);
                }
            }
            int nt = T - t0 < 16 ? T - t0 : 16;
            float tmp[4][16];
            for (int j = 0; j < 4; j++) for (int q = 0; q < 4; q++) vst1q_f32(tmp[j] + 4 * q, a[j][q]);
            if (rows_ld > 0) {
                for (int t = 0; t < nt; t++) for (int j = 0; j < no; j++) out[(size_t)(t0 + t) * rows_ld + o0 + j] = tmp[j][t];
            } else {
                for (int j = 0; j < no; j++) memcpy(out + (size_t)(o0 + j) * T + t0, tmp[j], sizeof(float) * nt);
            }
        }
    }
    free(xb);
    free(wb);
    free(wt);
    free(xp);
}

static void conv(const float *in, int cin, int T, const float *w, const float *b, int cout, int K, float *out) {
    conv_any(in, cin, T, w, b, cout, K, out, 0);
}

static void silu(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = x[i] / (1.0f + expf(-x[i])); }

static inline float32x4_t exp4(float32x4_t x) {    /* e^x for x <= 0 here, ~2 ulp: 2^n * poly(r) */
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, n, vdupq_n_f32(1.428606765330187045e-06f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), vmulq_f32(p, r), r);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

static int gelu_exact = 0;                        /* HNCPU_ERF=libm: erff() per value, as before */
static void gelu(float *x, size_t n) {            /* GELU with erf: libm, or A-S 7.1.26 (|error| < 1.5e-7) in NEON */
    if (gelu_exact) {
        for (size_t i = 0; i < n; i++) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752f));
        return;
    }
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i), z = vmulq_f32(v, vdupq_n_f32(0.70710678118654752f)), az = vabsq_f32(z);
        float32x4_t t = vdivq_f32(vdupq_n_f32(1.0f), vfmaq_f32(vdupq_n_f32(1.0f), az, vdupq_n_f32(0.3275911f)));
        float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.453152027f), t, vdupq_n_f32(1.061405429f));
        p = vfmaq_f32(vdupq_n_f32(1.421413741f), p, t);
        p = vfmaq_f32(vdupq_n_f32(-0.284496736f), p, t);
        p = vfmaq_f32(vdupq_n_f32(0.254829592f), p, t);
        float32x4_t er = vfmsq_f32(vdupq_n_f32(1.0f), vmulq_f32(p, t), exp4(vnegq_f32(vmulq_f32(az, az))));
        er = vbslq_f32(vcltq_f32(z, vdupq_n_f32(0.0f)), vnegq_f32(er), er);
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), v), vaddq_f32(vdupq_n_f32(1.0f), er)));
    }
    for (; i < n; i++) x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752f));
}

static void layernorm(const float *in, int C, int T, const float *g, const float *b, float *out, float *tmp) {
    float *m = tmp, *v = tmp + T;
    for (int t = 0; t < T; t++) m[t] = v[t] = 0.0f;
    for (int c = 0; c < C; c++) for (int t = 0; t < T; t++) m[t] += in[(size_t)c * T + t];
    for (int t = 0; t < T; t++) m[t] /= C;
    for (int c = 0; c < C; c++) for (int t = 0; t < T; t++) { float d = in[(size_t)c * T + t] - m[t]; v[t] += d * d; }
    for (int t = 0; t < T; t++) v[t] = 1.0f / sqrtf(v[t] / C + 1e-6f);
    for (int c = 0; c < C; c++) for (int t = 0; t < T; t++)
        out[(size_t)c * T + t] = (in[(size_t)c * T + t] - m[t]) * v[t] * g[c] + b[c];
}

typedef struct { const float **w; const float *x; int T, a, b; float *spec; int cplx; } Job;

/* frames [a, b) of the sentence, computed on the piece [a - HALO, b + HALO) */
static void *piece(void *arg) {
    Job *j = arg;
    const float **w = j->w;
    int s0 = j->a - HALO < 0 ? 0 : j->a - HALO, s1 = j->b + HALO > j->T ? j->T : j->b + HALO, n = s1 - s0;
    float *in = malloc(sizeof(float) * 40 * n), *f = malloc(sizeof(float) * 36 * n), *h = malloc(sizeof(float) * 31 * n);
    float *d = malloc(sizeof(float) * 62 * n), *x = malloc(sizeof(float) * 62 * n), *e = malloc(sizeof(float) * 62 * n);
    float *hid = malloc(sizeof(float) * 186 * n), *tmp = malloc(sizeof(float) * 2 * n), *sp = malloc(sizeof(float) * 1026 * n);
    for (int r = 0; r < 40; r++) memcpy(in + (size_t)r * n, j->x + (size_t)r * j->T + s0, sizeof(float) * n);
#ifdef PROF
    double p_ = pnow();
#endif
    /* acoustic frame stage: proj 34 -> 31, then 3 residual blocks (k5, SiLU) */
    conv(in, 34, n, w[0], w[1], 31, 1, f);
    for (int i = 0; i < 3; i++) {
        const float **q = w + 2 + 5 * i;
        conv(f, 31, n, q[0], q[1], 31, 5, h);
        silu(h, (size_t)31 * n);
        conv(h, 31, n, q[2], q[3], 31, 5, d);
        float s = q[4][0];
        for (size_t k = 0; k < (size_t)31 * n; k++) f[k] += s * d[k];
    }
    /* merged acoustic.output + decoder.embed + noise_adapter: 36 rows = 31 frame + inside + 4 noise */
    TICK(0);
    memcpy(f + (size_t)31 * n, in + (size_t)34 * n, sizeof(float) * 5 * n);
    conv(f, 36, n, w[17], w[18], 62, 7, d);
    TICK(1);
    layernorm(d, 62, n, w[19], w[20], x, tmp);
    TICK(2);
    for (int i = 0; i < 4; i++) {
        const float **q = w + 21 + 9 * i;
        for (int c = 0; c < 62; c++) {                 /* depthwise k7 */
            const float *xc = x + (size_t)c * n; float *ec = e + (size_t)c * n;
            for (int t = 0; t < n; t++) ec[t] = q[1][c];
            for (int k = 0; k < 7; k++) {
                float wk = q[0][c * 7 + k];
                int lo = 3 - k > 0 ? 3 - k : 0, hi = n + 3 - k < n ? n + 3 - k : n;
                for (int t = lo; t < hi; t++) ec[t] += wk * xc[t + k - 3];
            }
        }
        TICK(3);
        layernorm(e, 62, n, q[2], q[3], d, tmp);
        TICK(2);
        conv(d, 62, n, q[4], q[5], 186, 1, hid);
        TICK(4);
        gelu(hid, (size_t)186 * n);
        TICK(5);
        conv(hid, 186, n, q[6], q[7], 62, 1, e);
        TICK(6);
        for (int c = 0; c < 62; c++) for (int t = 0; t < n; t++) x[(size_t)c * n + t] += q[8][c] * e[(size_t)c * n + t];
    }
    layernorm(x, 62, n, w[57], w[58], e, tmp);
    TICK(2);
    conv_any(e, 62, n, w[59], w[60], 1026, 1, sp, 1026);   /* (n, 1026) rows */
    TICK(7);
    for (int t = j->a; t < j->b; t++)                 /* keep only this job's frames, as (T, 1026) rows */
        if (!j->cplx) memcpy(j->spec + (size_t)t * 1026, sp + (size_t)(t - s0) * 1026, sizeof(float) * 1026);
        else {   /* complex spectrum, exactly as audio.cpp's host iSTFT builds it; bins 0 and 512 stay 0 */
            const float *row = sp + (size_t)(t - s0) * 1026;
            float *z = j->spec + (size_t)t * 1026;
            for (int f = 0; f < 513; f++) {
                float mag = (f == 0 || f == 512) ? 0.0f : fminf(expf(row[f]), 100.0f), ph = row[513 + f];
                z[2 * f] = mag * cosf(ph);
                z[2 * f + 1] = mag * sinf(ph);
            }
        }
    TICK(8);
    free(in); free(f); free(h); free(d); free(x); free(e); free(hid); free(tmp); free(sp);
    return NULL;
}

static int cplx_mode = 0;
/* hn_cpu_decode_complex: same, but spec receives the complex spectrum (T x 513 complex = 1026 floats per frame) */
int hn_cpu_decode(const float **w, const float *x, int T, int a, int b, int threads, float *spec);
int hn_cpu_decode_complex(const float **w, const float *x, int T, int threads, float *spec) {
    cplx_mode = 1; int r = hn_cpu_decode(w, x, T, 0, T, threads, spec); cplx_mode = 0; return r;
}
int hn_cpu_decode(const float **w, const float *x, int T, int a, int b, int threads, float *spec) {
    const char *ev = getenv("HNCPU_ERF"); gelu_exact = ev && strcmp(ev, "libm") == 0;
    if (threads < 1) threads = 1;
    if (threads > 8) threads = 8;
    pthread_t th[8]; Job jobs[8];
    for (int i = 0; i < threads; i++) {
        jobs[i] = (Job){ w, x, T, a + (int)((long)(b - a) * i / threads), a + (int)((long)(b - a) * (i + 1) / threads), spec, cplx_mode };
        if (i) pthread_create(&th[i], NULL, piece, &jobs[i]);
    }
    piece(&jobs[0]);
    for (int i = 1; i < threads; i++) pthread_join(th[i], NULL);
    return 0;
}
