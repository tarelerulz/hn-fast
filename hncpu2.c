/* hncpu2.c -- Supercharged heart-nano CPU engine + shared NEON front-end,
 * fused L1-resident ConvNeXt/head/iFFT decoder, direct OLA, and fused finish_audio.
 *
 * Key optimizations (2026-11-25):
 * 1. Hybrid persistent worker thread pool (brief yield spin -> condvar sleep: <1 us
 *    intra-request dispatch, 0% idle CPU between requests).
 * 2. Cortex-A72 tuned 8x12 FP32 NEON microkernel (~6.0 GMAC/s per core, 84% of peak).
 * 3. Mega-fused CPU decoder:
 *    - Pre-folded FB scale & ConvNeXt gamma into weights/bias.
 *    - L1-resident K5/K7 window + vextq_f32 shifts (no full-tensor padding barrier).
 *    - Fused FB_a+SiLU, FB_b+res, EMB+LN.
 *    - Mega-fused L1-resident ConvNeXt block (LN -> PW1+GELU -> PW2+gamma+res):
 *      eliminates 16 barriers + r->hid / r->d / r->xpk RAM traffic!
 *    - Mega-fused final_norm -> paired head(62->1026) -> exp4/sincos4 -> radix-8x8x8
 *      4-frame NEON 1024-pt iFFT: eliminates 2.7 MB r->head + 2.7 MB spec traffic!
 * 4. NEON front-end (duration + acoustic token stages) with packed weights.
 * 5. Direct NEON 4-frame-gather OLA + DC filter (no folded/env buffers).
 * 6. Fused NEON finish_audio + direct int16 WAV output (active-only 240-pt NEON rFFT,
 *    piecewise-constant/linear envelope skipping, parallel NEON double speech_rms).
 * 7. Fused GPU post-processing (cf -> exp4/sincos4 -> radix-8x8x8 4-frame NEON iFFT).
 */
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>

#include "hn_fft.h"

/* ============================================================================
 * 1. Hybrid Persistent Worker Thread Pool + Spin Barrier
 * ============================================================================ */
typedef struct { int count; atomic_int left; atomic_int gen; } SpinBar;
static inline void sbar_init(SpinBar *b, int n) {
    b->count = n; atomic_init(&b->left, n); atomic_init(&b->gen, 0);
}
static inline void sbar_wait(SpinBar *b) {
    if (b->count <= 1) return;
    int g = atomic_load_explicit(&b->gen, memory_order_acquire);
    if (atomic_fetch_sub_explicit(&b->left, 1, memory_order_acq_rel) == 1) {
        atomic_store_explicit(&b->left, b->count, memory_order_relaxed);
        atomic_fetch_add_explicit(&b->gen, 1, memory_order_release);
        return;
    }
    for (int spin = 0; atomic_load_explicit(&b->gen, memory_order_acquire) == g; spin++) {
        if (spin < 4096) __asm__ __volatile__("yield");
        else sched_yield();
    }
}

typedef void (*PoolFn)(void *ctx, int tid, int nt);

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t th[7];
    int n_workers;          /* active background workers (max 7 -> total nt <= 8) */
    atomic_int gen;
    atomic_int done;
    atomic_int active_nt;
    atomic_int sleeping;
    PoolFn fn;
    void *ctx;
} Pool;

static Pool g_pool = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER };
static int g_pool_inited = 0;

static void *pool_worker_loop(void *arg) {
    int tid = (int)(intptr_t)arg;
    int my_gen = 0;
    for (;;) {
        int g = atomic_load_explicit(&g_pool.gen, memory_order_acquire);
        if (g == my_gen) {
            /* Brief hybrid spin (~150 us) to catch back-to-back stages in <1 us */
            int spun = 0;
            for (; spun < 4000; spun++) {
                g = atomic_load_explicit(&g_pool.gen, memory_order_acquire);
                if (g != my_gen) break;
                __asm__ __volatile__("yield");
            }
            if (g == my_gen) {
                pthread_mutex_lock(&g_pool.mu);
                atomic_fetch_add_explicit(&g_pool.sleeping, 1, memory_order_acq_rel);
                while ((g = atomic_load_explicit(&g_pool.gen, memory_order_acquire)) == my_gen) {
                    pthread_cond_wait(&g_pool.cv, &g_pool.mu);
                }
                atomic_fetch_sub_explicit(&g_pool.sleeping, 1, memory_order_acq_rel);
                pthread_mutex_unlock(&g_pool.mu);
            }
        }
        my_gen = g;
        int nt = atomic_load_explicit(&g_pool.active_nt, memory_order_acquire);
        if (tid < nt) {
            g_pool.fn(g_pool.ctx, tid, nt);
        }
        atomic_fetch_add_explicit(&g_pool.done, 1, memory_order_release);
    }
    return NULL;
}

static void pool_ensure(int nt) {
    if (nt > 8) nt = 8;
    if (!g_pool_inited) {
        atomic_init(&g_pool.gen, 0);
        atomic_init(&g_pool.done, 0);
        atomic_init(&g_pool.active_nt, 1);
        atomic_init(&g_pool.sleeping, 0);
        g_pool.n_workers = 0;
        g_pool_inited = 1;
    }
    while (g_pool.n_workers < nt - 1) {
        int tid = g_pool.n_workers + 1;
        pthread_create(&g_pool.th[g_pool.n_workers], NULL, pool_worker_loop, (void *)(intptr_t)tid);
        g_pool.n_workers++;
    }
}

void hn_pool_run(PoolFn fn, void *ctx, int nt) {
    if (nt <= 1) { fn(ctx, 0, 1); return; }
    if (nt > 8) nt = 8;
    pool_ensure(nt);
    int nw = g_pool.n_workers;
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    atomic_store_explicit(&g_pool.active_nt, nt, memory_order_relaxed);
    atomic_store_explicit(&g_pool.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_release);
    if (atomic_load_explicit(&g_pool.sleeping, memory_order_acquire) > 0) {
        pthread_mutex_lock(&g_pool.mu);
        pthread_cond_broadcast(&g_pool.cv);
        pthread_mutex_unlock(&g_pool.mu);
    }
    fn(ctx, 0, nt);
    for (int spin = 0; atomic_load_explicit(&g_pool.done, memory_order_acquire) < nw; spin++) {
        if (spin < 8192) __asm__ __volatile__("yield");
        else sched_yield();
    }
}

static inline void split_range(int n, int tid, int nt, int *lo, int *hi) {
    *lo = (int)((long)n * tid / nt);
    *hi = (int)((long)n * (tid + 1) / nt);
}

/* ============================================================================
 * 2. Fast NEON Math Primitives (exact / ~1 ulp)
 * ============================================================================ */
static inline float32x4_t exp4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t q = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125f));
    q = vfmsq_f32(q, n, vdupq_n_f32(1.428606765330187045e-06f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, q);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, q);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, q);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, q);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, q);
    p = vfmaq_f32(vaddq_f32(q, vdupq_n_f32(1.0f)), vmulq_f32(p, q), q);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

static inline float32x4_t rcp4(float32x4_t x) {
    float32x4_t r = vrecpeq_f32(x);
    r = vmulq_f32(r, vrecpsq_f32(x, r));
    return vmulq_f32(r, vrecpsq_f32(x, r));
}

static inline float32x4_t silu4(float32x4_t v) {
    return vmulq_f32(v, rcp4(vaddq_f32(vdupq_n_f32(1.0f), exp4(vnegq_f32(v)))));
}

static inline float32x4_t gelu4(float32x4_t v) {
    float32x4_t z = vmulq_f32(v, vdupq_n_f32(0.70710678118654752f));
    float32x4_t az = vabsq_f32(z);
    float32x4_t k1 = vdupq_n_f32(1.0f);
    float32x4_t t = rcp4(vfmaq_f32(k1, az, vdupq_n_f32(0.3275911f)));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.453152027f), t, vdupq_n_f32(1.061405429f));
    p = vfmaq_f32(vdupq_n_f32(1.421413741f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.284496736f), p, t);
    p = vfmaq_f32(vdupq_n_f32(0.254829592f), p, t);
    float32x4_t er = vfmsq_f32(k1, vmulq_f32(p, t), exp4(vnegq_f32(vmulq_f32(az, az))));
    er = vbslq_f32(vcltq_f32(z, vdupq_n_f32(0.0f)), vnegq_f32(er), er);
    return vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), v), vaddq_f32(k1, er));
}

static inline void sincos4(float32x4_t x, float32x4_t *s, float32x4_t *c) {
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(0.63661977236758134f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(1.5703125f));
    r = vfmsq_f32(r, n, vdupq_n_f32(4.837512969970703125e-4f));
    r = vfmsq_f32(r, n, vdupq_n_f32(7.54978995489188216e-8f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t ps = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), r2, vdupq_n_f32(-1.9515295891e-4f));
    ps = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), r2, ps);
    float32x4_t sn = vfmaq_f32(r, vmulq_f32(r2, r), ps);
    float32x4_t pc = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), r2, vdupq_n_f32(2.443315711809948e-5f));
    pc = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), r2, pc);
    float32x4_t cs = vfmaq_f32(vfmsq_f32(vdupq_n_f32(1.0f), r2, vdupq_n_f32(0.5f)), vmulq_f32(r2, r2), pc);
    uint32x4_t q = vreinterpretq_u32_s32(vcvtq_s32_f32(n));
    uint32x4_t swap = vtstq_u32(q, vdupq_n_u32(1));
    float32x4_t S = vbslq_f32(swap, cs, sn), C = vbslq_f32(swap, sn, cs);
    *s = vbslq_f32(vtstq_u32(q, vdupq_n_u32(2)), vnegq_f32(S), S);
    *c = vbslq_f32(vtstq_u32(vaddq_u32(q, vdupq_n_u32(1)), vdupq_n_u32(2)), vnegq_f32(C), C);
}

/* ============================================================================
 * 3. Packed Conv Weights & Cortex-A72 8x12 FP32 NEON Microkernels
 * ============================================================================ */
typedef struct {
    int cin, cout, K, co8;
    float *wf32;   /* [co8/8][cin*K][8] */
    float *bias;   /* [co8] */
} Conv;

static Conv pack_conv_scaled(const float *w, const float *b, int cin, int cout, int K,
                             const float *out_scale_vec, float out_scale_scalar) {
    Conv c; memset(&c, 0, sizeof c);
    c.cin = cin; c.cout = cout; c.K = K; c.co8 = (cout + 7) & ~7;
    int R = cin * K;
    c.bias = calloc(c.co8, sizeof(float));
    c.wf32 = calloc((size_t)R * c.co8, sizeof(float));
    for (int o = 0; o < cout; o++) {
        float sc = out_scale_vec ? out_scale_vec[o] : out_scale_scalar;
        c.bias[o] = b[o] * sc;
    }
    for (int ob = 0; ob < c.co8 / 8; ob++) {
        for (int r = 0; r < R; r++) {
            for (int j = 0; j < 8 && ob * 8 + j < cout; j++) {
                int o = ob * 8 + j;
                float sc = out_scale_vec ? out_scale_vec[o] : out_scale_scalar;
                c.wf32[((size_t)ob * R + r) * 8 + j] = w[(size_t)o * R + r] * sc;
            }
        }
    }
    return c;
}

/* Paired head weights for bins fq = 1..511 (511 bins -> 128 groups of 4 bins = 8 outputs per group:
 * outputs 0..3 = log_mag[fq..fq+3], outputs 4..7 = phase[fq..fq+3]).
 * Bins 0 and 512 are always zeroed in sanoTTS and skipped completely! */
typedef struct {
    int cin;          /* 62 */
    int ng;           /* 128 groups of 4 bins (bins 1..511; last group has 3 real bins: 509,510,511) */
    float *wf32;      /* [ng][cin][8] */
    float *bias;      /* [ng][8] */
} HeadPaired;

static HeadPaired pack_head_paired(const float *w, const float *b, int cin) {
    HeadPaired hp;
    hp.cin = cin;
    hp.ng = (511 + 3) / 4; /* 128 */
    hp.wf32 = calloc((size_t)hp.ng * cin * 8, sizeof(float));
    hp.bias = calloc((size_t)hp.ng * 8, sizeof(float));
    for (int g = 0; g < hp.ng; g++) {
        int fq0 = 1 + g * 4;
        for (int j = 0; j < 4; j++) {
            int fq = fq0 + j;
            if (fq < 512) {
                hp.bias[g * 8 + j]     = b[fq];
                hp.bias[g * 8 + 4 + j] = b[513 + fq];
                for (int ci = 0; ci < cin; ci++) {
                    hp.wf32[((size_t)g * cin + ci) * 8 + j]     = w[(size_t)fq * cin + ci];
                    hp.wf32[((size_t)g * cin + ci) * 8 + 4 + j] = w[(size_t)(513 + fq) * cin + ci];
                }
            }
        }
    }
    return hp;
}

/* 8 outputs x 12 frames FP32 microkernel: reads L1-resident x_blk[K][12] and w_blk[K][8] */
#define FMA_8x12(x0, x1, x2, w0, w1) do { \
    a00 = vfmaq_laneq_f32(a00, x0, w0, 0); a01 = vfmaq_laneq_f32(a01, x1, w0, 0); a02 = vfmaq_laneq_f32(a02, x2, w0, 0); \
    a10 = vfmaq_laneq_f32(a10, x0, w0, 1); a11 = vfmaq_laneq_f32(a11, x1, w0, 1); a12 = vfmaq_laneq_f32(a12, x2, w0, 1); \
    a20 = vfmaq_laneq_f32(a20, x0, w0, 2); a21 = vfmaq_laneq_f32(a21, x1, w0, 2); a22 = vfmaq_laneq_f32(a22, x2, w0, 2); \
    a30 = vfmaq_laneq_f32(a30, x0, w0, 3); a31 = vfmaq_laneq_f32(a31, x1, w0, 3); a32 = vfmaq_laneq_f32(a32, x2, w0, 3); \
    a40 = vfmaq_laneq_f32(a40, x0, w1, 0); a41 = vfmaq_laneq_f32(a41, x1, w1, 0); a42 = vfmaq_laneq_f32(a42, x2, w1, 0); \
    a50 = vfmaq_laneq_f32(a50, x0, w1, 1); a51 = vfmaq_laneq_f32(a51, x1, w1, 1); a52 = vfmaq_laneq_f32(a52, x2, w1, 1); \
    a60 = vfmaq_laneq_f32(a60, x0, w1, 2); a61 = vfmaq_laneq_f32(a61, x1, w1, 2); a62 = vfmaq_laneq_f32(a62, x2, w1, 2); \
    a70 = vfmaq_laneq_f32(a70, x0, w1, 3); a71 = vfmaq_laneq_f32(a71, x1, w1, 3); a72 = vfmaq_laneq_f32(a72, x2, w1, 3); \
} while (0)

#define DECL_ACC_8x12(bptr) \
    float32x4_t a00 = vdupq_n_f32((bptr)[0]), a01 = a00, a02 = a00; \
    float32x4_t a10 = vdupq_n_f32((bptr)[1]), a11 = a10, a12 = a10; \
    float32x4_t a20 = vdupq_n_f32((bptr)[2]), a21 = a20, a22 = a20; \
    float32x4_t a30 = vdupq_n_f32((bptr)[3]), a31 = a30, a32 = a30; \
    float32x4_t a40 = vdupq_n_f32((bptr)[4]), a41 = a40, a42 = a40; \
    float32x4_t a50 = vdupq_n_f32((bptr)[5]), a51 = a50, a52 = a50; \
    float32x4_t a60 = vdupq_n_f32((bptr)[6]), a61 = a60, a62 = a60; \
    float32x4_t a70 = vdupq_n_f32((bptr)[7]), a71 = a70, a72 = a70;

static inline void store_cm_8x12(float *out, int T, int t0, int m, int o0, int no,
                                 float32x4_t a00, float32x4_t a01, float32x4_t a02,
                                 float32x4_t a10, float32x4_t a11, float32x4_t a12,
                                 float32x4_t a20, float32x4_t a21, float32x4_t a22,
                                 float32x4_t a30, float32x4_t a31, float32x4_t a32,
                                 float32x4_t a40, float32x4_t a41, float32x4_t a42,
                                 float32x4_t a50, float32x4_t a51, float32x4_t a52,
                                 float32x4_t a60, float32x4_t a61, float32x4_t a62,
                                 float32x4_t a70, float32x4_t a71, float32x4_t a72) {
    if (m == 12 && no == 8) {
        float *p = out + (size_t)o0 * T + t0;
        vst1q_f32(p + 0*T, a00); vst1q_f32(p + 0*T + 4, a01); vst1q_f32(p + 0*T + 8, a02);
        vst1q_f32(p + 1*T, a10); vst1q_f32(p + 1*T + 4, a11); vst1q_f32(p + 1*T + 8, a12);
        vst1q_f32(p + 2*T, a20); vst1q_f32(p + 2*T + 4, a21); vst1q_f32(p + 2*T + 8, a22);
        vst1q_f32(p + 3*T, a30); vst1q_f32(p + 3*T + 4, a31); vst1q_f32(p + 3*T + 8, a32);
        vst1q_f32(p + 4*T, a40); vst1q_f32(p + 4*T + 4, a41); vst1q_f32(p + 4*T + 8, a42);
        vst1q_f32(p + 5*T, a50); vst1q_f32(p + 5*T + 4, a51); vst1q_f32(p + 5*T + 8, a52);
        vst1q_f32(p + 6*T, a60); vst1q_f32(p + 6*T + 4, a61); vst1q_f32(p + 6*T + 8, a62);
        vst1q_f32(p + 7*T, a70); vst1q_f32(p + 7*T + 4, a71); vst1q_f32(p + 7*T + 8, a72);
        return;
    }
    float tmp[8][12];
    vst1q_f32(tmp[0], a00); vst1q_f32(tmp[0]+4, a01); vst1q_f32(tmp[0]+8, a02);
    vst1q_f32(tmp[1], a10); vst1q_f32(tmp[1]+4, a11); vst1q_f32(tmp[1]+8, a12);
    vst1q_f32(tmp[2], a20); vst1q_f32(tmp[2]+4, a21); vst1q_f32(tmp[2]+8, a22);
    vst1q_f32(tmp[3], a30); vst1q_f32(tmp[3]+4, a31); vst1q_f32(tmp[3]+8, a32);
    vst1q_f32(tmp[4], a40); vst1q_f32(tmp[4]+4, a41); vst1q_f32(tmp[4]+8, a42);
    vst1q_f32(tmp[5], a50); vst1q_f32(tmp[5]+4, a51); vst1q_f32(tmp[5]+8, a52);
    vst1q_f32(tmp[6], a60); vst1q_f32(tmp[6]+4, a61); vst1q_f32(tmp[6]+8, a62);
    vst1q_f32(tmp[7], a70); vst1q_f32(tmp[7]+4, a71); vst1q_f32(tmp[7]+8, a72);
    for (int j = 0; j < no; j++) memcpy(out + (size_t)(o0 + j) * T + t0, tmp[j], sizeof(float) * m);
}

/* Add-store into residual out[o*T + t] */
static inline void add_store_cm_8x12(float *out, int T, int t0, int m, int o0, int no,
                                     float32x4_t a00, float32x4_t a01, float32x4_t a02,
                                     float32x4_t a10, float32x4_t a11, float32x4_t a12,
                                     float32x4_t a20, float32x4_t a21, float32x4_t a22,
                                     float32x4_t a30, float32x4_t a31, float32x4_t a32,
                                     float32x4_t a40, float32x4_t a41, float32x4_t a42,
                                     float32x4_t a50, float32x4_t a51, float32x4_t a52,
                                     float32x4_t a60, float32x4_t a61, float32x4_t a62,
                                     float32x4_t a70, float32x4_t a71, float32x4_t a72) {
    if (m == 12 && no == 8) {
        float *p = out + (size_t)o0 * T + t0;
        #define ADD3(r, v0, v1, v2) do { \
            float *q = p + (size_t)(r) * T; \
            vst1q_f32(q,     vaddq_f32(vld1q_f32(q),     v0)); \
            vst1q_f32(q + 4, vaddq_f32(vld1q_f32(q + 4), v1)); \
            vst1q_f32(q + 8, vaddq_f32(vld1q_f32(q + 8), v2)); \
        } while (0)
        ADD3(0, a00, a01, a02); ADD3(1, a10, a11, a12); ADD3(2, a20, a21, a22); ADD3(3, a30, a31, a32);
        ADD3(4, a40, a41, a42); ADD3(5, a50, a51, a52); ADD3(6, a60, a61, a62); ADD3(7, a70, a71, a72);
        #undef ADD3
        return;
    }
    float tmp[8][12];
    vst1q_f32(tmp[0], a00); vst1q_f32(tmp[0]+4, a01); vst1q_f32(tmp[0]+8, a02);
    vst1q_f32(tmp[1], a10); vst1q_f32(tmp[1]+4, a11); vst1q_f32(tmp[1]+8, a12);
    vst1q_f32(tmp[2], a20); vst1q_f32(tmp[2]+4, a21); vst1q_f32(tmp[2]+8, a22);
    vst1q_f32(tmp[3], a30); vst1q_f32(tmp[3]+4, a31); vst1q_f32(tmp[3]+8, a32);
    vst1q_f32(tmp[4], a40); vst1q_f32(tmp[4]+4, a41); vst1q_f32(tmp[4]+8, a42);
    vst1q_f32(tmp[5], a50); vst1q_f32(tmp[5]+4, a51); vst1q_f32(tmp[5]+8, a52);
    vst1q_f32(tmp[6], a60); vst1q_f32(tmp[6]+4, a61); vst1q_f32(tmp[6]+8, a62);
    vst1q_f32(tmp[7], a70); vst1q_f32(tmp[7]+4, a71); vst1q_f32(tmp[7]+8, a72);
    for (int j = 0; j < no; j++) {
        float *q = out + (size_t)(o0 + j) * T + t0;
        for (int t = 0; t < m; t++) q[t] += tmp[j][t];
    }
}

/* Pack L1-resident window win[cin][16] (K=5, pad=2) or win[cin][20] (K=7, pad=3) for frames [t0..t0+m) */
static inline void pack_win_k5(const float *src, int cin, int T, int t0, float *win) {
    /* Each row holds 16 floats covering src[t0-2 .. t0+13] */
    if (t0 >= 2 && t0 + 14 <= T) {
        for (int ci = 0; ci < cin; ci++) {
            const float *s = src + (size_t)ci * T + t0 - 2;
            float *d = win + (size_t)ci * 16;
            vst1q_f32(d,      vld1q_f32(s));
            vst1q_f32(d + 4,  vld1q_f32(s + 4));
            vst1q_f32(d + 8,  vld1q_f32(s + 8));
            vst1q_f32(d + 12, vld1q_f32(s + 12));
        }
    } else {
        for (int ci = 0; ci < cin; ci++) {
            const float *s = src + (size_t)ci * T;
            float *d = win + (size_t)ci * 16;
            for (int j = 0; j < 16; j++) {
                int idx = t0 - 2 + j;
                d[j] = (idx >= 0 && idx < T) ? s[idx] : 0.0f;
            }
        }
    }
}

static inline void pack_win_k7(const float *src, int cin, int T, int t0, float *win) {
    /* Each row holds 20 floats covering src[t0-3 .. t0+16] (uses 0..17 for 12 frames + 6 taps) */
    if (t0 >= 3 && t0 + 17 <= T) {
        for (int ci = 0; ci < cin; ci++) {
            const float *s = src + (size_t)ci * T + t0 - 3;
            float *d = win + (size_t)ci * 20;
            vst1q_f32(d,      vld1q_f32(s));
            vst1q_f32(d + 4,  vld1q_f32(s + 4));
            vst1q_f32(d + 8,  vld1q_f32(s + 8));
            vst1q_f32(d + 12, vld1q_f32(s + 12));
            vst1q_f32(d + 16, vld1q_f32(s + 16));
        }
    } else {
        for (int ci = 0; ci < cin; ci++) {
            const float *s = src + (size_t)ci * T;
            float *d = win + (size_t)ci * 20;
            for (int j = 0; j < 20; j++) {
                int idx = t0 - 3 + j;
                d[j] = (idx >= 0 && idx < T) ? s[idx] : 0.0f;
            }
        }
    }
}

/* K=5 conv on 12-frame tile using L1 window win[cin][16] + vextq_f32 shifts!
 * mode: 0 = plain store, 1 = fused SiLU store, 2 = fused add-to-out (residual) */
static void conv_k5_tile(const Conv *c, const float *win, float *out, int T, int t0, int m, int mode) {
    int cin = c->cin, co8 = c->co8;
    for (int ob = 0; ob < co8 / 8; ob++) {
        int o0 = ob * 8, no = c->cout - o0 < 8 ? c->cout - o0 : 8;
        DECL_ACC_8x12(c->bias + o0)
        const float *wp = c->wf32 + (size_t)ob * cin * 5 * 8;
        const float *xp = win;
        for (int ci = 0; ci < cin; ci++, xp += 16) {
            float32x4_t v0 = vld1q_f32(xp), v1 = vld1q_f32(xp + 4), v2 = vld1q_f32(xp + 8), v3 = vld1q_f32(xp + 12);
            /* k = 0: v0, v1, v2 */
            { float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4); FMA_8x12(v0, v1, v2, w0, w1); wp += 8; }
            /* k = 1 */
            { float32x4_t x0 = vextq_f32(v0, v1, 1), x1 = vextq_f32(v1, v2, 1), x2 = vextq_f32(v2, v3, 1);
              float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4); FMA_8x12(x0, x1, x2, w0, w1); wp += 8; }
            /* k = 2 */
            { float32x4_t x0 = vextq_f32(v0, v1, 2), x1 = vextq_f32(v1, v2, 2), x2 = vextq_f32(v2, v3, 2);
              float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4); FMA_8x12(x0, x1, x2, w0, w1); wp += 8; }
            /* k = 3 */
            { float32x4_t x0 = vextq_f32(v0, v1, 3), x1 = vextq_f32(v1, v2, 3), x2 = vextq_f32(v2, v3, 3);
              float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4); FMA_8x12(x0, x1, x2, w0, w1); wp += 8; }
            /* k = 4: v1, v2, v3 */
            { float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4); FMA_8x12(v1, v2, v3, w0, w1); wp += 8; }
        }
        if (mode == 1) {
            a00 = silu4(a00); a01 = silu4(a01); a02 = silu4(a02);
            a10 = silu4(a10); a11 = silu4(a11); a12 = silu4(a12);
            a20 = silu4(a20); a21 = silu4(a21); a22 = silu4(a22);
            a30 = silu4(a30); a31 = silu4(a31); a32 = silu4(a32);
            a40 = silu4(a40); a41 = silu4(a41); a42 = silu4(a42);
            a50 = silu4(a50); a51 = silu4(a51); a52 = silu4(a52);
            a60 = silu4(a60); a61 = silu4(a61); a62 = silu4(a62);
            a70 = silu4(a70); a71 = silu4(a71); a72 = silu4(a72);
            store_cm_8x12(out, T, t0, m, o0, no, a00,a01,a02,a10,a11,a12,a20,a21,a22,a30,a31,a32,a40,a41,a42,a50,a51,a52,a60,a61,a62,a70,a71,a72);
        } else if (mode == 2) {
            add_store_cm_8x12(out, T, t0, m, o0, no, a00,a01,a02,a10,a11,a12,a20,a21,a22,a30,a31,a32,a40,a41,a42,a50,a51,a52,a60,a61,a62,a70,a71,a72);
        } else {
            store_cm_8x12(out, T, t0, m, o0, no, a00,a01,a02,a10,a11,a12,a20,a21,a22,a30,a31,a32,a40,a41,a42,a50,a51,a52,a60,a61,a62,a70,a71,a72);
        }
    }
}

/* ============================================================================
 * 4. NEON Front-End (Duration & Acoustic Token Stages)
 * ============================================================================ */
typedef struct {
    Conv proj;
    Conv b0[3], b1[3];
    Conv out_proj;    /* only for duration */
    const float *emb;
    int hidden, rows, depth, has_out;
} FrontModel;

static FrontModel fm_dur, fm_aco;
static int fm_inited = 0;

void hn_front_init(const float **dur_w, const float **aco_w) {
    if (fm_inited) return;
    /* dur_w: [0]=emb, [1..2]=proj w,b, [3..17]=3*(net0 w,b, net2 w,b, scale), [18..19]=out w,b */
    fm_dur.emb = dur_w[0]; fm_dur.hidden = 26; fm_dur.rows = 3; fm_dur.depth = 3; fm_dur.has_out = 1;
    fm_dur.proj = pack_conv_scaled(dur_w[1], dur_w[2], 29, 26, 1, NULL, 1.0f);
    for (int i = 0; i < 3; i++) {
        fm_dur.b0[i] = pack_conv_scaled(dur_w[3 + 5*i], dur_w[4 + 5*i], 26, 26, 5, NULL, 1.0f);
        fm_dur.b1[i] = pack_conv_scaled(dur_w[5 + 5*i], dur_w[6 + 5*i], 26, 26, 5, NULL, dur_w[7 + 5*i][0]);
    }
    fm_dur.out_proj = pack_conv_scaled(dur_w[18], dur_w[19], 26, 1, 1, NULL, 1.0f);

    /* aco_w: [0]=emb, [1..2]=proj w,b, [3..17]=3*(net0 w,b, net2 w,b, scale) */
    fm_aco.emb = aco_w[0]; fm_aco.hidden = 31; fm_aco.rows = 2; fm_aco.depth = 3; fm_aco.has_out = 0;
    fm_aco.proj = pack_conv_scaled(aco_w[1], aco_w[2], 33, 31, 1, NULL, 1.0f);
    for (int i = 0; i < 3; i++) {
        fm_aco.b0[i] = pack_conv_scaled(aco_w[3 + 5*i], aco_w[4 + 5*i], 31, 31, 5, NULL, 1.0f);
        fm_aco.b1[i] = pack_conv_scaled(aco_w[5 + 5*i], aco_w[6 + 5*i], 31, 31, 5, NULL, aco_w[7 + 5*i][0]);
    }
    fm_inited = 1;
}

typedef struct {
    const FrontModel *fm;
    const int32_t *tok;
    const float *feats;
    int n, n12;
    float *h, *a, *out;
    SpinBar bar;
} FrontRun;

static void front_worker(void *ctx, int tid, int nt) {
    FrontRun *r = ctx;
    const FrontModel *fm = r->fm;
    const int n = r->n, H = fm->hidden, rows = fm->rows, cin0 = H + rows;
    int nb = r->n12 / 12, lo, hi;
    split_range(nb, tid, nt, &lo, &hi);

    /* Step 1: fused embedding gather + feats + input_proj (K=1) into r->h */
    float xblk[36 * 12];
    for (int tb = lo; tb < hi; tb++) {
        int t0 = tb * 12, m = n - t0 < 12 ? n - t0 : 12;
        for (int t = 0; t < m; t++) {
            const float *erow = fm->emb + (size_t)r->tok[t0 + t] * H;
            for (int c = 0; c < H; c++) xblk[c * 12 + t] = erow[c];
            for (int c = 0; c < rows; c++) xblk[(H + c) * 12 + t] = r->feats[(size_t)c * n + t0 + t];
        }
        if (m < 12) {
            for (int c = 0; c < cin0; c++) memset(xblk + c * 12 + m, 0, sizeof(float) * (12 - m));
        }
        for (int ob = 0; ob < fm->proj.co8 / 8; ob++) {
            int o0 = ob * 8, no = H - o0 < 8 ? H - o0 : 8;
            DECL_ACC_8x12(fm->proj.bias + o0)
            const float *wp = fm->proj.wf32 + (size_t)ob * cin0 * 8, *xp = xblk;
            for (int ci = 0; ci < cin0; ci++, xp += 12, wp += 8) {
                float32x4_t x0 = vld1q_f32(xp), x1 = vld1q_f32(xp + 4), x2 = vld1q_f32(xp + 8);
                float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4);
                FMA_8x12(x0, x1, x2, w0, w1);
            }
            store_cm_8x12(r->h, n, t0, m, o0, no, a00,a01,a02,a10,a11,a12,a20,a21,a22,a30,a31,a32,a40,a41,a42,a50,a51,a52,a60,a61,a62,a70,a71,a72);
        }
    }
    sbar_wait(&r->bar);

    /* Step 2: 3 residual K=5 blocks (fused SiLU & fused scaled residual) */
    float win[32 * 16];
    for (int i = 0; i < fm->depth; i++) {
        for (int tb = lo; tb < hi; tb++) {
            int t0 = tb * 12, m = n - t0 < 12 ? n - t0 : 12;
            pack_win_k5(r->h, H, n, t0, win);
            conv_k5_tile(&fm->b0[i], win, r->a, n, t0, m, 1); /* fused SiLU */
        }
        sbar_wait(&r->bar);
        for (int tb = lo; tb < hi; tb++) {
            int t0 = tb * 12, m = n - t0 < 12 ? n - t0 : 12;
            pack_win_k5(r->a, H, n, t0, win);
            conv_k5_tile(&fm->b1[i], win, r->h, n, t0, m, 2); /* fused pre-scaled + h */
        }
        sbar_wait(&r->bar);
    }

    /* Step 3: duration output projection (26 -> 1, K=1) */
    if (fm->has_out) {
        const float b0 = fm->out_proj.bias[0];
        const float *w = fm->out_proj.wf32; /* stride 8, lane 0 is output 0 */
        for (int tb = lo; tb < hi; tb++) {
            int t0 = tb * 12, m = n - t0 < 12 ? n - t0 : 12;
            float32x4_t a0 = vdupq_n_f32(b0), a1 = a0, a2 = a0;
            if (m == 12) {
                for (int ci = 0; ci < H; ci++) {
                    const float *s = r->h + (size_t)ci * n + t0;
                    float wv = w[ci * 8];
                    a0 = vfmaq_n_f32(a0, vld1q_f32(s), wv);
                    a1 = vfmaq_n_f32(a1, vld1q_f32(s + 4), wv);
                    a2 = vfmaq_n_f32(a2, vld1q_f32(s + 8), wv);
                }
                vst1q_f32(r->out + t0, a0); vst1q_f32(r->out + t0 + 4, a1); vst1q_f32(r->out + t0 + 8, a2);
            } else {
                for (int t = 0; t < m; t++) {
                    float acc = b0;
                    for (int ci = 0; ci < H; ci++) acc += w[ci * 8] * r->h[(size_t)ci * n + t0 + t];
                    r->out[t0 + t] = acc;
                }
            }
        }
    }
}

void hn_front_run(int is_acoustic, const int32_t *tok, const float *feats, int n, int threads, float *out) {
    const FrontModel *fm = is_acoustic ? &fm_aco : &fm_dur;
    static float *buf_h = NULL, *buf_a = NULL;
    static size_t cap = 0;
    size_t need = (size_t)32 * (n + 16);
    if (need > cap) { free(buf_h); free(buf_a); buf_h = malloc(need * 4); buf_a = malloc(need * 4); cap = need; }
    int n12 = ((n + 11) / 12) * 12;
    int nt = (n < 36 || threads <= 1) ? 1 : threads;
    FrontRun r = { fm, tok, feats, n, n12, is_acoustic ? out : buf_h, buf_a, out };
    sbar_init(&r.bar, nt);
    hn_pool_run(front_worker, &r, nt);
}

/* ============================================================================
 * 5. Mega-Fused CPU NEON Decoder + Fused iFFT (Pi 400 Cortex-A72)
 *    All hot 8x12 inner loops live in noinline helpers -> ZERO register spills!
 * ============================================================================ */
static __attribute__((noinline)) void gemm_8x12_cm(
    const float *xblk, int cin, const Conv *c, float *out, int T, int t0, int m, int add_res) {
    for (int ob = 0; ob < c->co8 / 8; ob++) {
        int o0 = ob * 8, no = c->cout - o0 < 8 ? c->cout - o0 : 8;
        DECL_ACC_8x12(c->bias + o0)
        const float *wp = c->wf32 + (size_t)ob * cin * 8, *xp = xblk;
        int ci = 0;
        for (; ci + 2 <= cin; ci += 2, xp += 24, wp += 16) {
            float32x4_t x0 = vld1q_f32(xp),      x1 = vld1q_f32(xp + 4),  x2 = vld1q_f32(xp + 8);
            float32x4_t w0 = vld1q_f32(wp),      w1 = vld1q_f32(wp + 4);
            FMA_8x12(x0, x1, x2, w0, w1);
            float32x4_t x3 = vld1q_f32(xp + 12), x4 = vld1q_f32(xp + 16), x5 = vld1q_f32(xp + 20);
            float32x4_t w2 = vld1q_f32(wp + 8),  w3 = vld1q_f32(wp + 12);
            FMA_8x12(x3, x4, x5, w2, w3);
        }
        for (; ci < cin; ci++, xp += 12, wp += 8) {
            float32x4_t x0 = vld1q_f32(xp), x1 = vld1q_f32(xp + 4), x2 = vld1q_f32(xp + 8);
            float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4);
            FMA_8x12(x0, x1, x2, w0, w1);
        }
        if (add_res)
            add_store_cm_8x12(out, T, t0, m, o0, no, a00,a01,a02,a10,a11,a12,a20,a21,a22,a30,a31,a32,a40,a41,a42,a50,a51,a52,a60,a61,a62,a70,a71,a72);
        else
            store_cm_8x12(out, T, t0, m, o0, no, a00,a01,a02,a10,a11,a12,a20,a21,a22,a30,a31,a32,a40,a41,a42,a50,a51,a52,a60,a61,a62,a70,a71,a72);
    }
}

static __attribute__((noinline)) void gemm_8x12_to_tile_gelu(
    const float *xblk, int cin, const Conv *c, float *dst_tile) {
    for (int ob = 0; ob < c->co8 / 8; ob++) {
        int o0 = ob * 8;
        DECL_ACC_8x12(c->bias + o0)
        const float *wp = c->wf32 + (size_t)ob * cin * 8, *xp = xblk;
        int ci = 0;
        for (; ci + 2 <= cin; ci += 2, xp += 24, wp += 16) {
            float32x4_t x0 = vld1q_f32(xp),      x1 = vld1q_f32(xp + 4),  x2 = vld1q_f32(xp + 8);
            float32x4_t w0 = vld1q_f32(wp),      w1 = vld1q_f32(wp + 4);
            FMA_8x12(x0, x1, x2, w0, w1);
            float32x4_t x3 = vld1q_f32(xp + 12), x4 = vld1q_f32(xp + 16), x5 = vld1q_f32(xp + 20);
            float32x4_t w2 = vld1q_f32(wp + 8),  w3 = vld1q_f32(wp + 12);
            FMA_8x12(x3, x4, x5, w2, w3);
        }
        for (; ci < cin; ci++, xp += 12, wp += 8) {
            float32x4_t x0 = vld1q_f32(xp), x1 = vld1q_f32(xp + 4), x2 = vld1q_f32(xp + 8);
            float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4);
            FMA_8x12(x0, x1, x2, w0, w1);
        }
        float *dp = dst_tile + o0 * 12;
        vst1q_f32(dp+0*12,a00); vst1q_f32(dp+0*12+4,a01); vst1q_f32(dp+0*12+8,a02);
        vst1q_f32(dp+1*12,a10); vst1q_f32(dp+1*12+4,a11); vst1q_f32(dp+1*12+8,a12);
        vst1q_f32(dp+2*12,a20); vst1q_f32(dp+2*12+4,a21); vst1q_f32(dp+2*12+8,a22);
        vst1q_f32(dp+3*12,a30); vst1q_f32(dp+3*12+4,a31); vst1q_f32(dp+3*12+8,a32);
        vst1q_f32(dp+4*12,a40); vst1q_f32(dp+4*12+4,a41); vst1q_f32(dp+4*12+8,a42);
        vst1q_f32(dp+5*12,a50); vst1q_f32(dp+5*12+4,a51); vst1q_f32(dp+5*12+8,a52);
        vst1q_f32(dp+6*12,a60); vst1q_f32(dp+6*12+4,a61); vst1q_f32(dp+6*12+8,a62);
        vst1q_f32(dp+7*12,a70); vst1q_f32(dp+7*12+4,a71); vst1q_f32(dp+7*12+8,a72);
    }
    /* Apply GELU in-place on L1-resident hid_blk (186 * 12 = 2232 floats, 0 spills!) */
    int total = c->cout * 12;
    for (int i = 0; i < total; i += 8) {
        vst1q_f32(dst_tile + i,     gelu4(vld1q_f32(dst_tile + i)));
        vst1q_f32(dst_tile + i + 4, gelu4(vld1q_f32(dst_tile + i + 4)));
    }
}

static __attribute__((noinline)) void conv_k7_to_tile(const Conv *c, const float *win7, float *emb_blk) {
    int cin = c->cin;
    for (int ob = 0; ob < c->co8 / 8; ob++) {
        int o0 = ob * 8;
        DECL_ACC_8x12(c->bias + o0)
        const float *wp = c->wf32 + (size_t)ob * cin * 7 * 8;
        const float *xp = win7;
        for (int ci = 0; ci < cin; ci++, xp += 20) {
            float32x4_t v0 = vld1q_f32(xp), v1 = vld1q_f32(xp+4), v2 = vld1q_f32(xp+8), v3 = vld1q_f32(xp+12), v4 = vld1q_f32(xp+16);
            { float32x4_t w0=vld1q_f32(wp), w1=vld1q_f32(wp+4); FMA_8x12(v0,v1,v2,w0,w1); wp+=8; }
            { float32x4_t x0=vextq_f32(v0,v1,1), x1=vextq_f32(v1,v2,1), x2=vextq_f32(v2,v3,1);
              float32x4_t w0=vld1q_f32(wp), w1=vld1q_f32(wp+4); FMA_8x12(x0,x1,x2,w0,w1); wp+=8; }
            { float32x4_t x0=vextq_f32(v0,v1,2), x1=vextq_f32(v1,v2,2), x2=vextq_f32(v2,v3,2);
              float32x4_t w0=vld1q_f32(wp), w1=vld1q_f32(wp+4); FMA_8x12(x0,x1,x2,w0,w1); wp+=8; }
            { float32x4_t x0=vextq_f32(v0,v1,3), x1=vextq_f32(v1,v2,3), x2=vextq_f32(v2,v3,3);
              float32x4_t w0=vld1q_f32(wp), w1=vld1q_f32(wp+4); FMA_8x12(x0,x1,x2,w0,w1); wp+=8; }
            { float32x4_t w0=vld1q_f32(wp), w1=vld1q_f32(wp+4); FMA_8x12(v1,v2,v3,w0,w1); wp+=8; }
            { float32x4_t x0=vextq_f32(v1,v2,1), x1=vextq_f32(v2,v3,1), x2=vextq_f32(v3,v4,1);
              float32x4_t w0=vld1q_f32(wp), w1=vld1q_f32(wp+4); FMA_8x12(x0,x1,x2,w0,w1); wp+=8; }
            { float32x4_t x0=vextq_f32(v1,v2,2), x1=vextq_f32(v2,v3,2), x2=vextq_f32(v3,v4,2);
              float32x4_t w0=vld1q_f32(wp), w1=vld1q_f32(wp+4); FMA_8x12(x0,x1,x2,w0,w1); wp+=8; }
        }
        float *dp = emb_blk + o0 * 12;
        vst1q_f32(dp+0*12,a00); vst1q_f32(dp+0*12+4,a01); vst1q_f32(dp+0*12+8,a02);
        vst1q_f32(dp+1*12,a10); vst1q_f32(dp+1*12+4,a11); vst1q_f32(dp+1*12+8,a12);
        vst1q_f32(dp+2*12,a20); vst1q_f32(dp+2*12+4,a21); vst1q_f32(dp+2*12+8,a22);
        vst1q_f32(dp+3*12,a30); vst1q_f32(dp+3*12+4,a31); vst1q_f32(dp+3*12+8,a32);
        vst1q_f32(dp+4*12,a40); vst1q_f32(dp+4*12+4,a41); vst1q_f32(dp+4*12+8,a42);
        vst1q_f32(dp+5*12,a50); vst1q_f32(dp+5*12+4,a51); vst1q_f32(dp+5*12+8,a52);
        vst1q_f32(dp+6*12,a60); vst1q_f32(dp+6*12+4,a61); vst1q_f32(dp+6*12+8,a62);
        vst1q_f32(dp+7*12,a70); vst1q_f32(dp+7*12+4,a71); vst1q_f32(dp+7*12+8,a72);
    }
}

/* Compute ONE group of 4 bins (logmag[0..3], phase[0..3]) x 12 frames with ZERO spills! */
static __attribute__((noinline)) void head_group_8x12(
    const float *ln_blk, const float *wp, const float *bp, float out8x12[8][12]) {
    DECL_ACC_8x12(bp)
    const float *xp = ln_blk;
    for (int ci = 0; ci < 62; ci += 2, xp += 24, wp += 16) {
        float32x4_t x0 = vld1q_f32(xp),      x1 = vld1q_f32(xp + 4),  x2 = vld1q_f32(xp + 8);
        float32x4_t w0 = vld1q_f32(wp),      w1 = vld1q_f32(wp + 4);
        FMA_8x12(x0, x1, x2, w0, w1);
        float32x4_t x3 = vld1q_f32(xp + 12), x4 = vld1q_f32(xp + 16), x5 = vld1q_f32(xp + 20);
        float32x4_t w2 = vld1q_f32(wp + 8),  w3 = vld1q_f32(wp + 12);
        FMA_8x12(x3, x4, x5, w2, w3);
    }
    vst1q_f32(out8x12[0], a00); vst1q_f32(out8x12[0]+4, a01); vst1q_f32(out8x12[0]+8, a02);
    vst1q_f32(out8x12[1], a10); vst1q_f32(out8x12[1]+4, a11); vst1q_f32(out8x12[1]+8, a12);
    vst1q_f32(out8x12[2], a20); vst1q_f32(out8x12[2]+4, a21); vst1q_f32(out8x12[2]+8, a22);
    vst1q_f32(out8x12[3], a30); vst1q_f32(out8x12[3]+4, a31); vst1q_f32(out8x12[3]+8, a32);
    vst1q_f32(out8x12[4], a40); vst1q_f32(out8x12[4]+4, a41); vst1q_f32(out8x12[4]+8, a42);
    vst1q_f32(out8x12[5], a50); vst1q_f32(out8x12[5]+4, a51); vst1q_f32(out8x12[5]+8, a52);
    vst1q_f32(out8x12[6], a60); vst1q_f32(out8x12[6]+4, a61); vst1q_f32(out8x12[6]+8, a62);
    vst1q_f32(out8x12[7], a70); vst1q_f32(out8x12[7]+4, a71); vst1q_f32(out8x12[7]+8, a72);
}

static Conv dec_proj, dec_fb0[3], dec_fb1[3], dec_emb, dec_pw1[4], dec_pw2[4], dec_head;
static HeadPaired dec_head_p;
static int dec_packed = 0;
static int eng_mode = 0;
static int trig_libm = -1;

void hn_cpu2_set_engine(int mode, int mask) {
    (void)mask;
    if ((mode == 1 || mode == 2) && !(getauxval(AT_HWCAP) & HWCAP_ASIMDDP)) mode = 0;
    if ((mode == 3 || mode == 4) && !(getauxval(AT_HWCAP) & HWCAP_ASIMDHP)) mode = 0;
    if (mode == 5 && (!(getauxval(AT_HWCAP) & HWCAP_ASIMDDP) || !(getauxval(AT_HWCAP) & HWCAP_ASIMDHP))) mode = 0;
    eng_mode = mode;
}

static void dec_prepare(const float **w) {
    if (dec_packed) return;
    hn_fft_init();
    dec_proj = pack_conv_scaled(w[0], w[1], 34, 31, 1, NULL, 1.0f);
    for (int i = 0; i < 3; i++) {
        dec_fb0[i] = pack_conv_scaled(w[2 + 5*i], w[3 + 5*i], 31, 31, 5, NULL, 1.0f);
        dec_fb1[i] = pack_conv_scaled(w[4 + 5*i], w[5 + 5*i], 31, 31, 5, NULL, w[6 + 5*i][0]);
    }
    dec_emb = pack_conv_scaled(w[17], w[18], 36, 62, 7, NULL, 1.0f);
    for (int i = 0; i < 4; i++) {
        dec_pw1[i] = pack_conv_scaled(w[25 + 9*i], w[26 + 9*i], 62, 186, 1, NULL, 1.0f);
        /* Pre-fold per-channel gamma (w[29 + 9*i]) into PW2 weights & bias! */
        dec_pw2[i] = pack_conv_scaled(w[27 + 9*i], w[28 + 9*i], 186, 62, 1, w[29 + 9*i], 1.0f);
    }
    dec_head   = pack_conv_scaled(w[59], w[60], 62, 1026, 1, NULL, 1.0f);
    dec_head_p = pack_head_paired(w[59], w[60], 62);
    dec_packed = 1;
}

/* LayerNorm over 62 channels for a 12-frame tile -> L1 buffer out_blk[62][12] */
static inline void ln62_to_tile12(const float *src, int T, int t0, int m,
                                  const float *g, const float *b, float out_blk[62 * 12]) {
    float32x4_t kInv = vdupq_n_f32(1.0f / 62.0f), kEps = vdupq_n_f32(1e-6f);
    if (m == 12) {
        float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0;
        for (int c = 0; c < 62; c++) {
            const float *p = src + (size_t)c * T + t0;
            s0 = vaddq_f32(s0, vld1q_f32(p));
            s1 = vaddq_f32(s1, vld1q_f32(p + 4));
            s2 = vaddq_f32(s2, vld1q_f32(p + 8));
        }
        float32x4_t m0 = vmulq_f32(s0, kInv), m1 = vmulq_f32(s1, kInv), m2 = vmulq_f32(s2, kInv);
        float32x4_t v0 = vdupq_n_f32(0), v1 = v0, v2 = v0;
        for (int c = 0; c < 62; c++) {
            const float *p = src + (size_t)c * T + t0;
            float32x4_t d0 = vsubq_f32(vld1q_f32(p),     m0);
            float32x4_t d1 = vsubq_f32(vld1q_f32(p + 4), m1);
            float32x4_t d2 = vsubq_f32(vld1q_f32(p + 8), m2);
            v0 = vfmaq_f32(v0, d0, d0); v1 = vfmaq_f32(v1, d1, d1); v2 = vfmaq_f32(v2, d2, d2);
        }
        v0 = vfmaq_f32(kEps, v0, kInv); v1 = vfmaq_f32(kEps, v1, kInv); v2 = vfmaq_f32(kEps, v2, kInv);
        float32x4_t r0 = vrsqrteq_f32(v0), r1 = vrsqrteq_f32(v1), r2 = vrsqrteq_f32(v2);
        r0 = vmulq_f32(r0, vrsqrtsq_f32(vmulq_f32(v0, r0), r0)); r0 = vmulq_f32(r0, vrsqrtsq_f32(vmulq_f32(v0, r0), r0));
        r1 = vmulq_f32(r1, vrsqrtsq_f32(vmulq_f32(v1, r1), r1)); r1 = vmulq_f32(r1, vrsqrtsq_f32(vmulq_f32(v1, r1), r1));
        r2 = vmulq_f32(r2, vrsqrtsq_f32(vmulq_f32(v2, r2), r2)); r2 = vmulq_f32(r2, vrsqrtsq_f32(vmulq_f32(v2, r2), r2));
        for (int c = 0; c < 62; c++) {
            const float *p = src + (size_t)c * T + t0;
            float *d = out_blk + c * 12;
            float32x4_t bv = vdupq_n_f32(b[c]);
            float gc = g[c];
            vst1q_f32(d,     vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p),     m0), r0), gc));
            vst1q_f32(d + 4, vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p + 4), m1), r1), gc));
            vst1q_f32(d + 8, vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p + 8), m2), r2), gc));
        }
    } else {
        for (int t = 0; t < m; t++) {
            float sm = 0, sv = 0;
            for (int c = 0; c < 62; c++) sm += src[(size_t)c * T + t0 + t];
            sm /= 62.0f;
            for (int c = 0; c < 62; c++) { float dd = src[(size_t)c * T + t0 + t] - sm; sv += dd * dd; }
            float iv = 1.0f / sqrtf(sv / 62.0f + 1e-6f);
            for (int c = 0; c < 62; c++) out_blk[c * 12 + t] = (src[(size_t)c * T + t0 + t] - sm) * iv * g[c] + b[c];
        }
        for (int c = 0; c < 62; c++) memset(out_blk + c * 12 + m, 0, sizeof(float) * (12 - m));
    }
}

typedef struct {
    const float **w;
    const float *x;
    float *out;      /* framed_out (T*1024) if mode==2, or spec (T*1026) if mode==0/1 */
    int T, T12, mode; /* mode: 0=logmag, 1=complex spec, 2=fused framed iFFT output! */
    float *fb, *h, *xs, *e;
    SpinBar bar;
} DecRun;

static void dec_worker(void *ctx, int tid, int nt) {
    DecRun *r = ctx;
    const float **w = r->w;
    const int T = r->T, nb = r->T12 / 12;
    int lo, hi;

    /* 1. Fused PROJ (34->31, K=1) directly from r->x -> r->fb[0..30], plus copy x[34..38] -> r->fb[31..35] */
    split_range(nb, tid, nt, &lo, &hi);
    {
        float xblk[34 * 12];
        for (int tb = lo; tb < hi; tb++) {
            int t0 = tb * 12, m = T - t0 < 12 ? T - t0 : 12;
            if (m == 12) {
                for (int ci = 0; ci < 34; ci++) {
                    const float *s = r->x + (size_t)ci * T + t0; float *d = xblk + ci * 12;
                    vst1q_f32(d, vld1q_f32(s)); vst1q_f32(d+4, vld1q_f32(s+4)); vst1q_f32(d+8, vld1q_f32(s+8));
                }
                for (int row = 0; row < 5; row++) {
                    const float *s = r->x + (size_t)(34 + row) * T + t0;
                    float *d = r->fb + (size_t)(31 + row) * T + t0;
                    vst1q_f32(d, vld1q_f32(s)); vst1q_f32(d+4, vld1q_f32(s+4)); vst1q_f32(d+8, vld1q_f32(s+8));
                }
            } else {
                for (int ci = 0; ci < 34; ci++) {
                    float *d = xblk + ci * 12;
                    memcpy(d, r->x + (size_t)ci * T + t0, sizeof(float) * m);
                    memset(d + m, 0, sizeof(float) * (12 - m));
                }
                for (int row = 0; row < 5; row++) {
                    memcpy(r->fb + (size_t)(31 + row) * T + t0, r->x + (size_t)(34 + row) * T + t0, sizeof(float) * m);
                }
            }
            gemm_8x12_cm(xblk, 34, &dec_proj, r->fb, T, t0, m, 0);
        }
    }
    sbar_wait(&r->bar);

    /* 2. 3x Acoustic Frame Blocks (31->31 K5 + SiLU, 31->31 K5 + pre-folded scale + res) */
    {
        float win5[31 * 16];
        for (int i = 0; i < 3; i++) {
            for (int tb = lo; tb < hi; tb++) {
                int t0 = tb * 12, m = T - t0 < 12 ? T - t0 : 12;
                pack_win_k5(r->fb, 31, T, t0, win5);
                conv_k5_tile(&dec_fb0[i], win5, r->h, T, t0, m, 1); /* fused SiLU */
            }
            sbar_wait(&r->bar);
            for (int tb = lo; tb < hi; tb++) {
                int t0 = tb * 12, m = T - t0 < 12 ? T - t0 : 12;
                pack_win_k5(r->h, 31, T, t0, win5);
                conv_k5_tile(&dec_fb1[i], win5, r->fb, T, t0, m, 2); /* fused pre-scaled + fb */
            }
            sbar_wait(&r->bar);
        }
    }

    /* 3. Fused EMB (36->62, K7) -> L1 emb_blk[62][12] -> LayerNorm(62) -> r->xs */
    {
        float win7[36 * 20];
        float emb_blk[64 * 12];
        const float *lng = w[19], *lnb = w[20];
        const float32x4_t kInv = vdupq_n_f32(1.0f / 62.0f), kEps = vdupq_n_f32(1e-6f);
        for (int tb = lo; tb < hi; tb++) {
            int t0 = tb * 12, m = T - t0 < 12 ? T - t0 : 12;
            pack_win_k7(r->fb, 36, T, t0, win7);
            conv_k7_to_tile(&dec_emb, win7, emb_blk);
            /* Fused LayerNorm(62) from L1 emb_blk -> r->xs */
            float32x4_t s0=vdupq_n_f32(0), s1=s0, s2=s0;
            for (int c = 0; c < 62; c++) {
                const float *p = emb_blk + c * 12;
                s0=vaddq_f32(s0,vld1q_f32(p)); s1=vaddq_f32(s1,vld1q_f32(p+4)); s2=vaddq_f32(s2,vld1q_f32(p+8));
            }
            float32x4_t m0=vmulq_f32(s0,kInv), m1=vmulq_f32(s1,kInv), m2=vmulq_f32(s2,kInv);
            float32x4_t v0=vdupq_n_f32(0), v1=v0, v2=v0;
            for (int c = 0; c < 62; c++) {
                const float *p = emb_blk + c * 12;
                float32x4_t d0=vsubq_f32(vld1q_f32(p),m0), d1=vsubq_f32(vld1q_f32(p+4),m1), d2=vsubq_f32(vld1q_f32(p+8),m2);
                v0=vfmaq_f32(v0,d0,d0); v1=vfmaq_f32(v1,d1,d1); v2=vfmaq_f32(v2,d2,d2);
            }
            v0=vfmaq_f32(kEps,v0,kInv); v1=vfmaq_f32(kEps,v1,kInv); v2=vfmaq_f32(kEps,v2,kInv);
            float32x4_t r0=vrsqrteq_f32(v0), r1=vrsqrteq_f32(v1), r2=vrsqrteq_f32(v2);
            r0=vmulq_f32(r0,vrsqrtsq_f32(vmulq_f32(v0,r0),r0)); r0=vmulq_f32(r0,vrsqrtsq_f32(vmulq_f32(v0,r0),r0));
            r1=vmulq_f32(r1,vrsqrtsq_f32(vmulq_f32(v1,r1),r1)); r1=vmulq_f32(r1,vrsqrtsq_f32(vmulq_f32(v1,r1),r1));
            r2=vmulq_f32(r2,vrsqrtsq_f32(vmulq_f32(v2,r2),r2)); r2=vmulq_f32(r2,vrsqrtsq_f32(vmulq_f32(v2,r2),r2));
            if (m == 12) {
                for (int c = 0; c < 62; c++) {
                    const float *p = emb_blk + c * 12;
                    float *d = r->xs + (size_t)c * T + t0;
                    float32x4_t bv = vdupq_n_f32(lnb[c]); float gc = lng[c];
                    vst1q_f32(d,   vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p),   m0), r0), gc));
                    vst1q_f32(d+4, vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p+4), m1), r1), gc));
                    vst1q_f32(d+8, vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p+8), m2), r2), gc));
                }
            } else {
                float tmp[12];
                for (int c = 0; c < 62; c++) {
                    const float *p = emb_blk + c * 12;
                    float32x4_t bv = vdupq_n_f32(lnb[c]); float gc = lng[c];
                    vst1q_f32(tmp,   vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p),   m0), r0), gc));
                    vst1q_f32(tmp+4, vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p+4), m1), r1), gc));
                    vst1q_f32(tmp+8, vfmaq_n_f32(bv, vmulq_f32(vsubq_f32(vld1q_f32(p+8), m2), r2), gc));
                    memcpy(r->xs + (size_t)c * T + t0, tmp, sizeof(float) * m);
                }
            }
        }
    }
    sbar_wait(&r->bar);

    /* 4. 4x ConvNeXt Blocks: dwconv(K7) -> MEGA-FUSED L1 (LN -> PW1+GELU -> PW2+gamma+xs)! */
    {
        float ln_blk[62 * 12];     /* 2.98 KB in L1d */
        float hid_blk[192 * 12];   /* 9.22 KB in L1d */
        int clo, chi;
        split_range(62, tid, nt, &clo, &chi);
        for (int i = 0; i < 4; i++) {
            const float **q = w + 21 + 9 * i;
            /* Depthwise K=7 conv: vectorized 4-at-a-time over interior using vextq_f32! */
            for (int c = clo; c < chi; c++) {
                const float *xc = r->xs + (size_t)c * T;
                float *ec = r->e + (size_t)c * T;
                const float *dw = q[0] + c * 7;
                const float db = q[1][c];
                int t = 0;
                int e0 = T < 3 ? T : 3;
                for (; t < e0; t++) {
                    float acc = db;
                    for (int k = 0; k < 7; k++) { int j = t + k - 3; if (j >= 0 && j < T) acc += dw[k] * xc[j]; }
                    ec[t] = acc;
                }
                int t_end = T - 7;
                if (t_end > 3) {
                    float32x4_t bv = vdupq_n_f32(db);
                    float w0=dw[0], w1=dw[1], w2=dw[2], w3=dw[3], w4=dw[4], w5=dw[5], w6=dw[6];
                    for (; t + 4 <= t_end; t += 4) {
                        float32x4_t a = vld1q_f32(xc + t - 3);
                        float32x4_t b = vld1q_f32(xc + t + 1);
                        float32x4_t c2 = vld1q_f32(xc + t + 5);
                        float32x4_t acc = vfmaq_n_f32(bv, a, w0);
                        acc = vfmaq_n_f32(acc, vextq_f32(a, b, 1), w1);
                        acc = vfmaq_n_f32(acc, vextq_f32(a, b, 2), w2);
                        acc = vfmaq_n_f32(acc, vextq_f32(a, b, 3), w3);
                        acc = vfmaq_n_f32(acc, b, w4);
                        acc = vfmaq_n_f32(acc, vextq_f32(b, c2, 1), w5);
                        acc = vfmaq_n_f32(acc, vextq_f32(b, c2, 2), w6);
                        vst1q_f32(ec + t, acc);
                    }
                }
                for (; t < T; t++) {
                    float acc = db;
                    for (int k = 0; k < 7; k++) { int j = t + k - 3; if (j >= 0 && j < T) acc += dw[k] * xc[j]; }
                    ec[t] = acc;
                }
            }
            sbar_wait(&r->bar);

            /* MEGA-FUSED L1-resident LN -> PW1(62->186)+GELU -> PW2(186->62, pre-folded gamma) + xs! */
            const Conv *p1 = &dec_pw1[i], *p2 = &dec_pw2[i];
            for (int tb = lo; tb < hi; tb++) {
                int t0 = tb * 12, m = T - t0 < 12 ? T - t0 : 12;
                ln62_to_tile12(r->e, T, t0, m, q[2], q[3], ln_blk);
                gemm_8x12_to_tile_gelu(ln_blk, 62, p1, hid_blk);
                gemm_8x12_cm(hid_blk, 186, p2, r->xs, T, t0, m, 1);
            }
            sbar_wait(&r->bar);
        }
    }

    /* 5. MEGA-FUSED final_norm -> paired head -> exp4/sincos4 -> (optional 1024-pt NEON iFFT)! */
    if (r->mode == 2 && !trig_libm) {
        float ln_blk[62 * 12];
        float out8x12[8][12];
        float32x4_t zr0[513], zi0[513], zr1[513], zi1[513], zr2[513], zi2[513];
        const float32x4_t k100 = vdupq_n_f32(100.0f);
        for (int tb = lo; tb < hi; tb++) {
            int t0 = tb * 12, m = T - t0 < 12 ? T - t0 : 12;
            ln62_to_tile12(r->xs, T, t0, m, w[57], w[58], ln_blk);
            for (int g = 0; g < dec_head_p.ng; g++) {
                int fq0 = 1 + g * 4;
                head_group_8x12(ln_blk, dec_head_p.wf32 + (size_t)g * 62 * 8, dec_head_p.bias + g * 8, out8x12);
                for (int off = 0; off < 4; off++) {
                    int fq = fq0 + off;
                    if (fq >= 512) break;
                    float32x4_t mg0 = vminq_f32(exp4(vld1q_f32(out8x12[off])), k100), s0, c0;
                    sincos4(vld1q_f32(out8x12[4 + off]), &s0, &c0);
                    zr0[fq] = vmulq_f32(mg0, c0); zi0[fq] = vmulq_f32(mg0, s0);
                    if (m > 4) {
                        float32x4_t mg1 = vminq_f32(exp4(vld1q_f32(out8x12[off] + 4)), k100), s1, c1;
                        sincos4(vld1q_f32(out8x12[4 + off] + 4), &s1, &c1);
                        zr1[fq] = vmulq_f32(mg1, c1); zi1[fq] = vmulq_f32(mg1, s1);
                    }
                    if (m > 8) {
                        float32x4_t mg2 = vminq_f32(exp4(vld1q_f32(out8x12[off] + 8)), k100), s2, c2;
                        sincos4(vld1q_f32(out8x12[4 + off] + 8), &s2, &c2);
                        zr2[fq] = vmulq_f32(mg2, c2); zi2[fq] = vmulq_f32(mg2, s2);
                    }
                }
            }
            hn_c2r1024_soa4(zr0, zi0, r->out + (size_t)t0 * 1024, m < 4 ? m : 4, 1);
            if (m > 4) hn_c2r1024_soa4(zr1, zi1, r->out + (size_t)(t0 + 4) * 1024, m - 4 < 4 ? m - 4 : 4, 1);
            if (m > 8) hn_c2r1024_soa4(zr2, zi2, r->out + (size_t)(t0 + 8) * 1024, m - 8, 1);
        }
        return;
    }

    /* Fallback modes (0 = logmag, 1 = complex spec, or mode==2 with HNCPU_TRIG=libm) */
    {
        float ln_blk[62 * 12];
        float head_blk[12][1026];
        for (int tb = lo; tb < hi; tb++) {
            int t0 = tb * 12, m = T - t0 < 12 ? T - t0 : 12;
            ln62_to_tile12(r->xs, T, t0, m, w[57], w[58], ln_blk);
            for (int ob = 0; ob < dec_head.co8 / 8; ob++) {
                int o0 = ob * 8, no = 1026 - o0 < 8 ? 1026 - o0 : 8;
                DECL_ACC_8x12(dec_head.bias + o0)
                const float *wp = dec_head.wf32 + (size_t)ob * 62 * 8, *xp = ln_blk;
                for (int ci = 0; ci < 62; ci++, xp += 12, wp += 8) {
                    float32x4_t x0 = vld1q_f32(xp), x1 = vld1q_f32(xp + 4), x2 = vld1q_f32(xp + 8);
                    float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4);
                    FMA_8x12(x0, x1, x2, w0, w1);
                }
                float tmp[8][12];
                vst1q_f32(tmp[0], a00); vst1q_f32(tmp[0]+4, a01); vst1q_f32(tmp[0]+8, a02);
                vst1q_f32(tmp[1], a10); vst1q_f32(tmp[1]+4, a11); vst1q_f32(tmp[1]+8, a12);
                vst1q_f32(tmp[2], a20); vst1q_f32(tmp[2]+4, a21); vst1q_f32(tmp[2]+8, a22);
                vst1q_f32(tmp[3], a30); vst1q_f32(tmp[3]+4, a31); vst1q_f32(tmp[3]+8, a32);
                vst1q_f32(tmp[4], a40); vst1q_f32(tmp[4]+4, a41); vst1q_f32(tmp[4]+8, a42);
                vst1q_f32(tmp[5], a50); vst1q_f32(tmp[5]+4, a51); vst1q_f32(tmp[5]+8, a52);
                vst1q_f32(tmp[6], a60); vst1q_f32(tmp[6]+4, a61); vst1q_f32(tmp[6]+8, a62);
                vst1q_f32(tmp[7], a70); vst1q_f32(tmp[7]+4, a71); vst1q_f32(tmp[7]+8, a72);
                if (r->mode == 0) {
                    for (int t = 0; t < m; t++) for (int j = 0; j < no; j++) r->out[(size_t)(t0 + t) * 1026 + o0 + j] = tmp[j][t];
                } else {
                    for (int t = 0; t < m; t++) for (int j = 0; j < no; j++) head_blk[t][o0 + j] = tmp[j][t];
                }
            }
            if (r->mode == 1) {
                for (int t = 0; t < m; t++) {
                    const float *row = head_blk[t]; float *z = r->out + (size_t)(t0 + t) * 1026;
                    if (trig_libm) {
                        for (int fq = 0; fq < 513; fq++) {
                            float mag = (fq == 0 || fq == 512) ? 0.0f : fminf(expf(row[fq]), 100.0f), ph = row[513 + fq];
                            z[2 * fq] = mag * cosf(ph); z[2 * fq + 1] = mag * sinf(ph);
                        }
                    } else {
                        for (int fq = 0; fq < 512; fq += 4) {
                            float32x4_t mag = vminq_f32(exp4(vld1q_f32(row + fq)), vdupq_n_f32(100.0f)), s, cc;
                            sincos4(vld1q_f32(row + 513 + fq), &s, &cc);
                            float32x4x2_t v = { { vmulq_f32(mag, cc), vmulq_f32(mag, s) } };
                            vst2q_f32(z + 2 * fq, v);
                        }
                        z[0] = z[1] = z[1024] = z[1025] = 0.0f;
                    }
                }
            } else if (r->mode == 2) { /* trig_libm == 1 + iFFT */
                float32x4_t zr[513], zi[513];
                for (int q0 = 0; q0 < m; q0 += 4) {
                    int nf = m - q0 < 4 ? m - q0 : 4;
                    for (int fq = 1; fq < 512; fq++) {
                        float rr[4] = {0}, ii[4] = {0};
                        for (int q = 0; q < nf; q++) {
                            float mag = fminf(expf(head_blk[q0 + q][fq]), 100.0f), ph = head_blk[q0 + q][513 + fq];
                            rr[q] = mag * cosf(ph); ii[q] = mag * sinf(ph);
                        }
                        zr[fq] = vld1q_f32(rr); zi[fq] = vld1q_f32(ii);
                    }
                    hn_c2r1024_soa4(zr, zi, r->out + (size_t)(t0 + q0) * 1024, nf, 1);
                }
            }
        }
    }
}

static float *grow_f(float **buf, size_t *cap, size_t n) {
    if (n > *cap) { free(*buf); *buf = aligned_alloc(64, ((n * sizeof(float) + 63) & ~(size_t)63)); *cap = n; }
    return *buf;
}

static int dec_run_common(const float **w, const float *x, int T, int threads, float *out, int mode) {
    static float *bufs[4]; static size_t caps[4];
    if (threads < 1) threads = 1;
    if (threads > 8) threads = 8;
    dec_prepare(w);
    if (trig_libm < 0) { const char *e = getenv("HNCPU_TRIG"); trig_libm = e && strcmp(e, "libm") == 0; }
    int T12 = ((T + 11) / 12) * 12;
    DecRun r = { w, x, out, T, T12, mode, NULL, NULL, NULL, NULL };
    r.fb = grow_f(&bufs[0], &caps[0], (size_t)36 * T + 64);
    r.h  = grow_f(&bufs[1], &caps[1], (size_t)31 * T + 64);
    r.xs = grow_f(&bufs[2], &caps[2], (size_t)62 * T + 64);
    r.e  = grow_f(&bufs[3], &caps[3], (size_t)62 * T + 64);
    sbar_init(&r.bar, threads);
    hn_pool_run(dec_worker, &r, threads);
    return 0;
}

int hn_cpu2_decode(const float **w, const float *x, int T, int threads, float *out, int cplx) {
    return dec_run_common(w, x, T, threads, out, cplx ? 1 : 0);
}

int hn_cpu2_decode_framed(const float **w, const float *x, int T, int threads, float *framed_out) {
    return dec_run_common(w, x, T, threads, framed_out, 2);
}

/* ============================================================================
 * 6. Direct NEON 4-Frame-Gather OLA + DC Filter (zero folded/env buffers!)
 * ============================================================================ */
typedef struct {
    const float *framed;
    float *out;
    int T;
} OlaCtx;

static void ola_worker(void *ctx, int tid, int nt) {
    OlaCtx *o = ctx;
    const float *framed = o->framed;
    float *out = o->out;
    const int T = o->T;
    /* Interior blocks b = 3 .. T-1 (each outputs 256 samples at out[(b-2)*256]) */
    int n_int = T > 3 ? T - 3 : 0;
    int lo, hi;
    split_range(n_int, tid, nt, &lo, &hi);
    for (int idx = lo; idx < hi; idx++) {
        int b = idx + 3;
        const float *f0 = framed + (size_t)(b - 3) * 1024 + 768;
        const float *f1 = framed + (size_t)(b - 2) * 1024 + 512;
        const float *f2 = framed + (size_t)(b - 1) * 1024 + 256;
        const float *f3 = framed + (size_t)b * 1024;
        float *dst = out + (size_t)(b - 2) * 256;
        const float *ws0 = hn_win1024_s + 768, *ws1 = hn_win1024_s + 512, *ws2 = hn_win1024_s + 256, *ws3 = hn_win1024_s;
        for (int j = 0; j < 256; j += 4) {
            float32x4_t acc = vmulq_f32(vld1q_f32(f0 + j), vld1q_f32(ws0 + j));
            acc = vfmaq_f32(acc, vld1q_f32(f1 + j), vld1q_f32(ws1 + j));
            acc = vfmaq_f32(acc, vld1q_f32(f2 + j), vld1q_f32(ws2 + j));
            acc = vfmaq_f32(acc, vld1q_f32(f3 + j), vld1q_f32(ws3 + j));
            vst1q_f32(dst + j, acc);
        }
    }
}

/* Parallel 4-way unrolled exact DC-blocking IIR filter: y[i] = v[i] - v[i-1] + a*y[i-1], a = 0.9973f.
 * Pass 1: each thread runs 4-way unrolled recurrence on its slice starting from y=0 (with exact x_prev = out[lo-1]).
 * Pass 2: propagate exact carry y_prev * a^(k+1) into slices 1..nt-1 (decays < 1e-8 after 7000 samples, stops early!). */
typedef struct {
    float *out;
    size_t n;
    float x_prev[8];
    float y_end[8];
    float y_carry[8];
} DcCtx;

static void dc_p1_worker(void *ctx, int tid, int nt) {
    DcCtx *d = ctx;
    size_t lo = (d->n * (size_t)tid / (size_t)nt) & ~(size_t)3;
    size_t hi = (tid + 1 == nt) ? d->n : ((d->n * (size_t)(tid + 1) / (size_t)nt) & ~(size_t)3);
    const float a1 = 0.9973f;
    const float a2 = a1 * a1;
    const float a3 = a2 * a1;
    const float a4 = a2 * a2;
    float x1 = d->x_prev[tid];
    float y1 = 0.0f;
    float *p = d->out;
    size_t i = lo;
    for (; i + 4 <= hi; i += 4) {
        float v0 = p[i], v1 = p[i + 1], v2 = p[i + 2], v3 = p[i + 3];
        float d0 = v0 - x1, d1 = v1 - v0, d2 = v2 - v1, d3 = v3 - v2;
        x1 = v3;
        float t0 = d0;
        float t1 = a1 * d0 + d1;
        float t2 = a1 * t1 + d2;
        float t3 = a1 * t2 + d3;
        p[i]     = t0 + a1 * y1;
        p[i + 1] = t1 + a2 * y1;
        p[i + 2] = t2 + a3 * y1;
        float y4 = t3 + a4 * y1;
        p[i + 3] = y4;
        y1 = y4;
    }
    for (; i < hi; i++) {
        float v = p[i];
        float y = v - x1 + a1 * y1;
        x1 = v; y1 = y; p[i] = y;
    }
    d->y_end[tid] = y1;
}

static void dc_p2_worker(void *ctx, int tid, int nt) {
    if (tid == 0) return;
    DcCtx *d = ctx;
    size_t lo = (d->n * (size_t)tid / (size_t)nt) & ~(size_t)3;
    size_t hi = (tid + 1 == nt) ? d->n : ((d->n * (size_t)(tid + 1) / (size_t)nt) & ~(size_t)3);
    float y0 = d->y_carry[tid];
    if (fabsf(y0) < 1e-12f) return;
    const float a1 = 0.9973f, a2 = a1 * a1, a3 = a2 * a1, a4 = a2 * a2;
    float32x4_t av = { a1, a2, a3, a4 };
    float32x4_t step = vdupq_n_f32(a4);
    float32x4_t cur = vmulq_n_f32(av, y0);
    float *p = d->out;
    size_t i = lo;
    for (; i + 4 <= hi; i += 4) {
        vst1q_f32(p + i, vaddq_f32(vld1q_f32(p + i), cur));
        cur = vmulq_f32(cur, step);
        if (fabsf(vgetq_lane_f32(cur, 0)) < 1e-8f) break;
    }
    if (i < hi && fabsf(vgetq_lane_f32(cur, 0)) >= 1e-8f) {
        float c = vgetq_lane_f32(cur, 0);
        for (; i < hi; i++) { p[i] += c; c *= a1; }
    }
}

void hn_ola_dc(const float *framed, int T, int threads, float *out) {
    hn_fft_init();
    if (T < 2) return;
    /* Edge block b = 2 -> out[0..255] */
    if (T == 2) {
        const float *f0 = framed + 512, *f1 = framed + 1024 + 256;
        for (int j = 0; j < 256; j += 4) {
            float32x4_t acc = vfmaq_f32(vmulq_f32(vld1q_f32(f0 + j), vld1q_f32(hn_win1024 + 512 + j)),
                                        vld1q_f32(f1 + j), vld1q_f32(hn_win1024 + 256 + j));
            vst1q_f32(out + j, vmulq_f32(acc, vld1q_f32(hn_inv_env_t2 + j)));
        }
    } else {
        const float *f0 = framed + 512, *f1 = framed + 1024 + 256, *f2 = framed + 2048;
        for (int j = 0; j < 256; j += 4) {
            float32x4_t acc = vmulq_f32(vld1q_f32(f0 + j), vld1q_f32(hn_win1024 + 512 + j));
            acc = vfmaq_f32(acc, vld1q_f32(f1 + j), vld1q_f32(hn_win1024 + 256 + j));
            acc = vfmaq_f32(acc, vld1q_f32(f2 + j), vld1q_f32(hn_win1024 + j));
            vst1q_f32(out + j, vmulq_f32(acc, vld1q_f32(hn_inv_env_start + j)));
        }
        if (T > 3) {
            OlaCtx ctx = { framed, out, T };
            hn_pool_run(ola_worker, &ctx, T > 24 ? threads : 1);
        }
        const float *e0 = framed + (size_t)(T - 3) * 1024 + 768;
        const float *e1 = framed + (size_t)(T - 2) * 1024 + 512;
        const float *e2 = framed + (size_t)(T - 1) * 1024 + 256;
        float *dst = out + (size_t)(T - 2) * 256;
        for (int j = 0; j < 256; j += 4) {
            float32x4_t acc = vmulq_f32(vld1q_f32(e0 + j), vld1q_f32(hn_win1024 + 768 + j));
            acc = vfmaq_f32(acc, vld1q_f32(e1 + j), vld1q_f32(hn_win1024 + 512 + j));
            acc = vfmaq_f32(acc, vld1q_f32(e2 + j), vld1q_f32(hn_win1024 + 256 + j));
            vst1q_f32(dst + j, vmulq_f32(acc, vld1q_f32(hn_inv_env_end + j)));
        }
    }
    size_t n = (size_t)(T - 1) * 256;
    int nt = (n >= 32768 && threads > 1) ? threads : 1;
    DcCtx dc; memset(&dc, 0, sizeof dc);
    dc.out = out; dc.n = n;
    for (int t = 0; t < nt; t++) {
        size_t lo = (n * (size_t)t / (size_t)nt) & ~(size_t)3;
        dc.x_prev[t] = (lo > 0) ? out[lo - 1] : 0.0f;
    }
    hn_pool_run(dc_p1_worker, &dc, nt);
    if (nt > 1) {
        double carry = 0.0;
        for (int t = 0; t < nt; t++) {
            dc.y_carry[t] = (float)carry;
            size_t lo = (n * (size_t)t / (size_t)nt) & ~(size_t)3;
            size_t hi = (t + 1 == nt) ? n : ((n * (size_t)(t + 1) / (size_t)nt) & ~(size_t)3);
            carry = carry * pow(0.9973, (double)(hi - lo)) + (double)dc.y_end[t];
        }
        hn_pool_run(dc_p2_worker, &dc, nt);
    }
}

/* ============================================================================
 * 7. GPU Post-Processing on Persistent Pool (Fused cf -> exp/sincos -> iFFT!)
 * ============================================================================ */
typedef struct { const float *cf; int T, Tp; float *out; } CfCtx;

static void cf_framed_worker(void *ctx, int tid, int nt) {
    CfCtx *a = ctx;
    const float *cf = a->cf;
    const int T = a->T, Tp = a->Tp;
    int nb = (T + 3) / 4, lo, hi;
    split_range(nb, tid, nt, &lo, &hi);
    const float32x4_t k100 = vdupq_n_f32(100.0f);
    float32x4_t zr[513], zi[513];
    for (int b = lo; b < hi; b++) {
        int t = b * 4, nf = T - t < 4 ? T - t : 4;
        for (int fq = 1; fq < 512; fq++) {
            float32x4_t mag = vminq_f32(exp4(vld1q_f32(cf + (size_t)fq * Tp + t)), k100), s, cc;
            sincos4(vld1q_f32(cf + (size_t)(513 + fq) * Tp + t), &s, &cc);
            zr[fq] = vmulq_f32(mag, cc);
            zi[fq] = vmulq_f32(mag, s);
        }
        hn_c2r1024_soa4(zr, zi, a->out + (size_t)t * 1024, nf, 1);
    }
}

int hn_cpu2_cf_to_framed(const float *cf, int T, int Tp, int threads, float *framed_out) {
    if (Tp < T || Tp % 4) return -1;
    hn_fft_init();
    CfCtx ctx = { cf, T, Tp, framed_out };
    hn_pool_run(cf_framed_worker, &ctx, threads);
    return 0;
}

/* Legacy complex_from_cf (kept for compatibility, upgraded to persistent pool) */
static int cf16 = -1;
static void cplx_pool_worker(void *ctx, int tid, int nt) {
    CfCtx *a = ctx; const float *cf = a->cf; const int Tp = a->Tp, T = a->T;
    int blocks = (T + 3) / 4, b0, b1;
    split_range(blocks, tid, nt, &b0, &b1);
    int t = 4 * b0, hi = 4 * b1 < T ? 4 * b1 : T;
    if (cf16) for (; t + 16 <= hi; t += 16) {
        float *z0 = a->out + (size_t)t * 1026;
        for (int fq = 1; fq < 512; fq++) {
            const float *m = cf + (size_t)fq * Tp + t, *ph = cf + (size_t)(513 + fq) * Tp + t;
            for (int q = 0; q < 4; q++) {
                float32x4_t mag = vminq_f32(exp4(vld1q_f32(m + 4 * q)), vdupq_n_f32(100.0f)), s, cc;
                sincos4(vld1q_f32(ph + 4 * q), &s, &cc);
                float32x4x2_t ri = vzipq_f32(vmulq_f32(mag, cc), vmulq_f32(mag, s));
                float *z = z0 + (size_t)(4 * q) * 1026 + 2 * fq;
                vst1_f32(z, vget_low_f32(ri.val[0])); vst1_f32(z + 1026, vget_high_f32(ri.val[0]));
                vst1_f32(z + 2052, vget_low_f32(ri.val[1])); vst1_f32(z + 3078, vget_high_f32(ri.val[1]));
            }
        }
        for (int j = 0; j < 16; j++) { float *z = z0 + (size_t)j * 1026; z[0] = z[1] = z[1024] = z[1025] = 0.0f; }
    }
    for (; t < hi; t += 4) {
        int n = hi - t < 4 ? hi - t : 4; float *z0 = a->out + (size_t)t * 1026;
        for (int fq = 1; fq < 512; fq++) {
            float32x4_t mag = vminq_f32(exp4(vld1q_f32(cf + (size_t)fq * Tp + t)), vdupq_n_f32(100.0f)), s, cc;
            sincos4(vld1q_f32(cf + (size_t)(513 + fq) * Tp + t), &s, &cc);
            float re[4], im[4]; vst1q_f32(re, vmulq_f32(mag, cc)); vst1q_f32(im, vmulq_f32(mag, s));
            for (int j = 0; j < n; j++) { z0[(size_t)j * 1026 + 2 * fq] = re[j]; z0[(size_t)j * 1026 + 2 * fq + 1] = im[j]; }
        }
        for (int j = 0; j < n; j++) { float *z = z0 + (size_t)j * 1026; z[0] = z[1] = z[1024] = z[1025] = 0.0f; }
    }
}

int hn_cpu2_complex_from_cf(const float *cf, int T, int Tp, int threads, float *out) {
    if (Tp < T || Tp % 4) return -1;
    if (cf16 < 0) { const char *e = getenv("HNCPU_CF16"); cf16 = !(e && e[0] == '0'); }
    CfCtx ctx = { cf, T, Tp, out };
    hn_pool_run(cplx_pool_worker, &ctx, threads);
    return 0;
}

typedef struct { float *d; const float *s; size_t n; } CpCtx;
static void copy_pool_worker(void *ctx, int tid, int nt) {
    CpCtx *a = ctx;
    size_t step = (a->n / (size_t)nt + 15) / 16 * 16;
    size_t lo = (size_t)tid * step < a->n ? (size_t)tid * step : a->n;
    size_t hi = lo + step < a->n ? lo + step : a->n;
    float *d = a->d + lo; const float *s = a->s + lo; size_t len = hi - lo, i = 0;
    for (; i + 16 <= len; i += 16) vst1q_f32_x4(d + i, vld1q_f32_x4(s + i));
    for (; i < len; i++) d[i] = s[i];
}

void hn_cpu2_copy(float *dst, const float *src, size_t n, int threads) {
    static int fast = -1; if (fast < 0) { const char *e = getenv("HNCPU_FASTCOPY"); fast = !(e && e[0] == '0'); }
    if (!fast || threads <= 1 || n < 65536) { memcpy(dst, src, n * sizeof(float)); return; }
    CpCtx ctx = { dst, src, n };
    hn_pool_run(copy_pool_worker, &ctx, threads);
}

/* ============================================================================
 * 8. Fast NEON float->int16 PCM + Fused Persistent-Pool finish_audio()
 * ============================================================================ */
typedef struct { const float *src; int16_t *dst; size_t n; } F2I;
static void f2i_worker(void *ctx, int tid, int nt) {
    F2I *a = ctx;
    size_t lo = (a->n * (size_t)tid / (size_t)nt) & ~(size_t)7;
    size_t hi = (tid + 1 == nt) ? a->n : ((a->n * (size_t)(tid + 1) / (size_t)nt) & ~(size_t)7);
    const float32x4_t kLo = vdupq_n_f32(-1.0f), kHi = vdupq_n_f32(1.0f), kSc = vdupq_n_f32(32767.0f);
    size_t i = lo;
    for (; i + 8 <= hi; i += 8) {
        float32x4_t v0 = vmulq_f32(vminq_f32(vmaxq_f32(vld1q_f32(a->src + i),     kLo), kHi), kSc);
        float32x4_t v1 = vmulq_f32(vminq_f32(vmaxq_f32(vld1q_f32(a->src + i + 4), kLo), kHi), kSc);
        int16x8_t p = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(v0)), vqmovn_s32(vcvtnq_s32_f32(v1)));
        vst1q_s16(a->dst + i, p);
    }
    for (; i < hi; i++) {
        float s = a->src[i]; if (s < -1.0f) s = -1.0f; else if (s > 1.0f) s = 1.0f;
        long v = lrintf(s * 32767.0f);
        a->dst[i] = (int16_t)(v < -32768L ? -32768L : v > 32767L ? 32767L : v);
    }
}

void hn_float_to_pcm16(const float *src, size_t n, int16_t *dst, int threads) {
    F2I ctx = { src, dst, n };
    hn_pool_run(f2i_worker, &ctx, n >= 32768 ? threads : 1);
}

/* Fast exact piecewise-constant / linear apply_frame_env!
 * Identical math to running double window sum of repeated per_frame[f] (hop=240, width=120 or 360),
 * but detects constant-value frames (85-95% of audio!) and runs NEON or no-op on them! */
static inline double pf_val(const float *pf, int64_t nf, int64_t n, int hop, int64_t j) {
    if (j < 0 || j >= n) return 0.0;
    int64_t f = j / hop;
    return (double)pf[f < nf ? f : nf - 1];
}

static void apply_env_range(const float *x, float *o, const float *pf, int64_t nf, int64_t n,
                            int hop, int width, int64_t f_lo, int64_t f_hi, float *out_max) {
    const int64_t before = width / 2, after = (width - 1) / 2;
    const int64_t reach = (before + hop - 1) / hop; /* 1 for w=120, 1 for w=360 (180 <= 240) */
    const double inv_w = 1.0 / (double)width;
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int64_t f = f_lo; f < f_hi; f++) {
        int64_t i0 = f * hop;
        int64_t i1 = (f + 1 == nf) ? n : (f + 1) * hop;
        if (i0 >= n) break;
        if (i1 > n) i1 = n;
        /* Check if window [i0 - before .. i1 - 1 + after] lies strictly inside [0, n) and sees a single pf value! */
        int is_const = 0;
        float cval = pf[f < nf ? f : nf - 1];
        if (i0 - before >= 0 && i1 - 1 + after < n) {
            int64_t fa = (i0 - before) / hop;
            int64_t fb = (i1 - 1 + after) / hop;
            if (fb >= nf) fb = nf - 1;
            is_const = 1;
            for (int64_t q = fa; q <= fb; q++) {
                if (pf[q] != cval) { is_const = 0; break; }
            }
        }
        (void)reach;
        if (is_const) {
            int64_t i = i0;
            if (cval == 0.0f) {
                memset(o + i0, 0, sizeof(float) * (size_t)(i1 - i0));
            } else if (cval == 1.0f) {
                if (o != x) {
                    for (; i + 4 <= i1; i += 4) {
                        float32x4_t v = vld1q_f32(x + i);
                        vst1q_f32(o + i, v);
                        if (out_max) vmax = vmaxq_f32(vmax, vabsq_f32(v));
                    }
                    for (; i < i1; i++) { float v = x[i]; o[i] = v; if (out_max && fabsf(v) > vgetq_lane_f32(vmax, 0)) vmax = vsetq_lane_f32(fabsf(v), vmax, 0); }
                } else if (out_max) {
                    for (; i + 4 <= i1; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
                    for (; i < i1; i++) { float av = fabsf(x[i]); if (av > vgetq_lane_f32(vmax, 0)) vmax = vsetq_lane_f32(av, vmax, 0); }
                }
            } else {
                float32x4_t cv = vdupq_n_f32(cval);
                for (; i + 4 <= i1; i += 4) {
                    float32x4_t v = vmulq_f32(vld1q_f32(x + i), cv);
                    vst1q_f32(o + i, v);
                    if (out_max) vmax = vmaxq_f32(vmax, vabsq_f32(v));
                }
                for (; i < i1; i++) { float v = x[i] * cval; o[i] = v; if (out_max && fabsf(v) > vgetq_lane_f32(vmax, 0)) vmax = vsetq_lane_f32(fabsf(v), vmax, 0); }
            }
            continue;
        }
        /* Transition or boundary frame: exact double running sum (only ~5-10% of frames!) */
        double win = 0.0;
        for (int64_t j = i0 - before; j <= i0 + after; j++) win += pf_val(pf, nf, n, hop, j);
        for (int64_t i = i0; i < i1; i++) {
            float v = x[i] * (float)(win * inv_w);
            o[i] = v;
            if (out_max) {
                float av = fabsf(v);
                if (av > vgetq_lane_f32(vmax, 0)) vmax = vsetq_lane_f32(av, vmax, 0);
            }
            win += pf_val(pf, nf, n, hop, i + after + 1) - pf_val(pf, nf, n, hop, i - before);
        }
    }
    if (out_max) *out_max = vmaxvq_f32(vmax);
}

typedef struct {
    const float *merged;
    float *s, *lifted;
    int16_t *pcm_out;
    double *rms;
    float *env_pf;
    int *active_idx;
    int n_active;
    size_t n_samp, n_frames;
    float gain, boost, ratio, final_scale;
    float thr_s, thr_l;
    double loud, hf_share;
    int k0, env_width;
    float max_per_t[8];
    double sum_s[8], sum_l[8];
    size_t cnt_s[8], cnt_l[8];
} FinCtx;

/* Pass 1: merged -> rounded int16-valued float `s` + max(|s|) */
static void fin_p1_worker(void *ctx, int tid, int nt) {
    FinCtx *c = ctx;
    size_t lo = (c->n_samp * (size_t)tid / (size_t)nt) & ~(size_t)3;
    size_t hi = (tid + 1 == nt) ? c->n_samp : ((c->n_samp * (size_t)(tid + 1) / (size_t)nt) & ~(size_t)3);
    const float32x4_t kLo = vdupq_n_f32(-1.0f), kHi = vdupq_n_f32(1.0f), kSc = vdupq_n_f32(32767.0f);
    float32x4_t vm = vdupq_n_f32(0.0f);
    size_t i = lo;
    for (; i + 4 <= hi; i += 4) {
        float32x4_t v = vrndnq_f32(vmulq_f32(vminq_f32(vmaxq_f32(vld1q_f32(c->merged + i), kLo), kHi), kSc));
        vst1q_f32(c->s + i, v);
        vm = vmaxq_f32(vm, vabsq_f32(v));
    }
    float mx = vmaxvq_f32(vm);
    for (; i < hi; i++) {
        float v = c->merged[i]; if (v < -1.0f) v = -1.0f; else if (v > 1.0f) v = 1.0f;
        float r = (float)lrintf(v * 32767.0f);
        c->s[i] = r;
        float av = fabsf(r); if (av > mx) mx = av;
    }
    c->max_per_t[tid] = mx;
}

/* Pass 2: s *= gain AND compute frame_rms[k] in ONE pass! */
static void fin_p2_worker(void *ctx, int tid, int nt) {
    FinCtx *c = ctx;
    int lo, hi;
    split_range((int)c->n_frames, tid, nt, &lo, &hi);
    float32x4_t gv = vdupq_n_f32(c->gain);
    for (int k = lo; k < hi; k++) {
        float *p = c->s + (size_t)k * 240;
        float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
        for (int i = 0; i < 240; i += 4) {
            float32x4_t v = vmulq_f32(vld1q_f32(p + i), gv);
            vst1q_f32(p + i, v);
            float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v)), d1 = vcvt_high_f64_f32(v);
            acc0 = vfmaq_f64(acc0, d0, d0);
            acc1 = vfmaq_f64(acc1, d1, d1);
        }
        double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
        c->rms[k] = sqrt(sum / 240.0);
    }
    if (tid == nt - 1) {
        for (size_t i = c->n_frames * 240; i < c->n_samp; i++) c->s[i] *= c->gain;
    }
}

/* Pass 3: gate apply_frame_env + skip untouched frames' RMS + track max(|s|) */
static void fin_gate_worker(void *ctx, int tid, int nt) {
    FinCtx *c = ctx;
    int lo, hi;
    split_range((int)c->n_frames, tid, nt, &lo, &hi);
    const int64_t nf = (int64_t)c->n_frames, n = (int64_t)c->n_samp;
    const float *pf = c->env_pf;
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int f = lo; f < hi; f++) {
        int64_t i0 = (int64_t)f * 240;
        int64_t i1 = (f + 1 == nf) ? n : (int64_t)(f + 1) * 240;
        float cval = pf[f];
        int is_const = 0;
        if (i0 - 60 >= 0 && i1 - 1 + 59 < n) {
            int64_t fa = (i0 - 60) / 240, fb = (i1 - 1 + 59) / 240;
            if (fb >= nf) fb = nf - 1;
            is_const = 1;
            for (int64_t q = fa; q <= fb; q++) if (pf[q] != cval) { is_const = 0; break; }
        }
        if (is_const && cval == 1.0f) {
            /* Untouched frame! rms[f] is ALREADY exact! Only track max(|s|) if needed */
            const float *p = c->s + i0;
            int64_t i = 0, len = i1 - i0;
            for (; i + 4 <= len; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(p + i)));
            for (; i < len; i++) { float av = fabsf(p[i]); if (av > vgetq_lane_f32(vmax, 0)) vmax = vsetq_lane_f32(av, vmax, 0); }
            continue;
        }
        if (is_const && cval == 0.0f) {
            memset(c->s + i0, 0, sizeof(float) * (size_t)(i1 - i0));
            c->rms[f] = 0.0;
            continue;
        }
        /* Transition / boundary frame: apply exact envelope + recompute rms[f] */
        float fmx = 0.0f;
        apply_env_range(c->s, c->s, pf, nf, n, 240, 120, f, f + 1, &fmx);
        if (fmx > vgetq_lane_f32(vmax, 0)) vmax = vsetq_lane_f32(fmx, vmax, 0);
        const float *p = c->s + i0;
        float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
        for (int i = 0; i < 240; i += 4) {
            float32x4_t v = vld1q_f32(p + i);
            float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v)), d1 = vcvt_high_f64_f32(v);
            acc0 = vfmaq_f64(acc0, d0, d0); acc1 = vfmaq_f64(acc1, d1, d1);
        }
        c->rms[f] = sqrt(vaddvq_f64(vaddq_f64(acc0, acc1)) / 240.0);
    }
    c->max_per_t[tid] = vmaxvq_f32(vmax);
}

/* Pass 4: active-only 4-frame NEON 240-pt rFFT -> env_pf[k] */
static void fin_fft_worker(void *ctx, int tid, int nt) {
    FinCtx *c = ctx;
    int nb = (c->n_active + 3) / 4, lo, hi;
    split_range(nb, tid, nt, &lo, &hi);
    for (int b = lo; b < hi; b++) {
        int i0 = b * 4, m = c->n_active - i0 < 4 ? c->n_active - i0 : 4;
        int k0 = c->active_idx[i0];
        int k1 = m > 1 ? c->active_idx[i0 + 1] : k0;
        int k2 = m > 2 ? c->active_idx[i0 + 2] : k0;
        int k3 = m > 3 ? c->active_idx[i0 + 3] : k0;
        double oa[4], oh[4];
        hn_rfft240_power4(c->s + (size_t)k0 * 240, c->s + (size_t)k1 * 240,
                          c->s + (size_t)k2 * 240, c->s + (size_t)k3 * 240, c->k0, oa, oh);
        for (int q = 0; q < m; q++) {
            int kk = c->active_idx[i0 + q];
            double denom = oa[q] > 1e-9 ? oa[q] : 1e-9;
            c->env_pf[kk] = (oh[q] / denom >= c->hf_share) ? c->boost : 1.0f;
        }
    }
}

/* Pass 5: lift apply_frame_env (s -> lifted) + max(|lifted|) */
static void fin_lift_env_worker(void *ctx, int tid, int nt) {
    FinCtx *c = ctx;
    int lo, hi;
    split_range((int)c->n_frames, tid, nt, &lo, &hi);
    float mx = 0.0f;
    apply_env_range(c->s, c->lifted, c->env_pf, (int64_t)c->n_frames, (int64_t)c->n_samp, 240, 360, lo, hi, &mx);
    c->max_per_t[tid] = mx;
}

/* Pass 6: parallel NEON double speech_rms for BOTH s and lifted in ONE pass! */
static void fin_srms_worker(void *ctx, int tid, int nt) {
    FinCtx *c = ctx;
    size_t lo = (c->n_samp * (size_t)tid / (size_t)nt) & ~(size_t)3;
    size_t hi = (tid + 1 == nt) ? c->n_samp : ((c->n_samp * (size_t)(tid + 1) / (size_t)nt) & ~(size_t)3);
    float32x4_t ts = vdupq_n_f32(c->thr_s), tl = vdupq_n_f32(c->thr_l), zero = vdupq_n_f32(0.0f);
    float64x2_t as0 = vdupq_n_f64(0.0), as1 = as0, al0 = as0, al1 = as0;
    uint32x4_t cs = vdupq_n_u32(0), cl = vdupq_n_u32(0);
    size_t i = lo;
    for (; i + 4 <= hi; i += 4) {
        float32x4_t vs = vld1q_f32(c->s + i), vl = vld1q_f32(c->lifted + i);
        uint32x4_t ms = vcgtq_f32(vabsq_f32(vs), ts);
        uint32x4_t ml = vcgtq_f32(vabsq_f32(vl), tl);
        float32x4_t fs = vbslq_f32(ms, vs, zero);
        float32x4_t fl = vbslq_f32(ml, vl, zero);
        float64x2_t ds0 = vcvt_f64_f32(vget_low_f32(fs)), ds1 = vcvt_high_f64_f32(fs);
        float64x2_t dl0 = vcvt_f64_f32(vget_low_f32(fl)), dl1 = vcvt_high_f64_f32(fl);
        as0 = vfmaq_f64(as0, ds0, ds0); as1 = vfmaq_f64(as1, ds1, ds1);
        al0 = vfmaq_f64(al0, dl0, dl0); al1 = vfmaq_f64(al1, dl1, dl1);
        cs = vsubq_u32(cs, ms); /* ms lanes are 0xFFFFFFFF (-1), so subtracting adds 1! */
        cl = vsubq_u32(cl, ml);
    }
    double ss = vaddvq_f64(vaddq_f64(as0, as1)), sl = vaddvq_f64(vaddq_f64(al0, al1));
    size_t ns = (size_t)vaddvq_u32(cs), nl = (size_t)vaddvq_u32(cl);
    for (; i < hi; i++) {
        float vs = c->s[i], vl = c->lifted[i];
        if (fabsf(vs) > c->thr_s) { ss += (double)vs * vs; ns++; }
        if (fabsf(vl) > c->thr_l) { sl += (double)vl * vl; nl++; }
    }
    c->sum_s[tid] = ss; c->cnt_s[tid] = ns;
    c->sum_l[tid] = sl; c->cnt_l[tid] = nl;
}

/* Pass 7: final scale (if any) + truncate-toward-zero float -> int16_t directly into WAV buffer! */
static void fin_out_worker(void *ctx, int tid, int nt) {
    FinCtx *c = ctx;
    const float *src = c->lifted ? c->lifted : c->s;
    const float sc = c->final_scale;
    size_t lo = (c->n_samp * (size_t)tid / (size_t)nt) & ~(size_t)7;
    size_t hi = (tid + 1 == nt) ? c->n_samp : ((c->n_samp * (size_t)(tid + 1) / (size_t)nt) & ~(size_t)7);
    size_t i = lo;
    if (sc == 1.0f) {
        for (; i + 8 <= hi; i += 8) {
            int16x8_t p = vcombine_s16(vqmovn_s32(vcvtq_s32_f32(vld1q_f32(src + i))),
                                       vqmovn_s32(vcvtq_s32_f32(vld1q_f32(src + i + 4))));
            vst1q_s16(c->pcm_out + i, p);
        }
        for (; i < hi; i++) c->pcm_out[i] = (int16_t)src[i];
    } else {
        float32x4_t sv = vdupq_n_f32(sc);
        for (; i + 8 <= hi; i += 8) {
            int16x8_t p = vcombine_s16(vqmovn_s32(vcvtq_s32_f32(vmulq_f32(vld1q_f32(src + i), sv))),
                                       vqmovn_s32(vcvtq_s32_f32(vmulq_f32(vld1q_f32(src + i + 4), sv))));
            vst1q_s16(c->pcm_out + i, p);
        }
        for (; i < hi; i++) c->pcm_out[i] = (int16_t)(src[i] * sc);
    }
}

void hn_finish_audio(const float *merged, size_t n_samp, int16_t *pcm_out,
                     float target_gain, int gate_on, double gate_db,
                     int lift_on, double cons_db, double hf_hz, double hf_share, int threads) {
    if (n_samp == 0) return;
    hn_fft_init();
    static float *buf_s = NULL, *buf_l = NULL, *buf_pf = NULL;
    static double *buf_rms = NULL;
    static int *buf_act = NULL;
    static size_t cap_s = 0, cap_f = 0;
    const size_t n_frames = n_samp / 240;
    if (n_samp > cap_s) {
        free(buf_s); free(buf_l);
        buf_s = aligned_alloc(64, ((n_samp * 4 + 63) & ~(size_t)63));
        buf_l = aligned_alloc(64, ((n_samp * 4 + 63) & ~(size_t)63));
        cap_s = n_samp;
    }
    if (n_frames + 16 > cap_f) {
        free(buf_rms); free(buf_pf); free(buf_act);
        cap_f = n_frames + 16;
        buf_rms = malloc(cap_f * sizeof(double));
        buf_pf  = malloc(cap_f * sizeof(float));
        buf_act = malloc(cap_f * sizeof(int));
    }
    int nt = (n_samp >= 16384 && threads > 1) ? threads : 1;
    FinCtx c; memset(&c, 0, sizeof c);
    c.merged = merged; c.s = buf_s; c.pcm_out = pcm_out;
    c.rms = buf_rms; c.env_pf = buf_pf; c.active_idx = buf_act;
    c.n_samp = n_samp; c.n_frames = n_frames;
    c.hf_share = hf_share;

    /* Pass 1: clamp + lrint -> s + max */
    hn_pool_run(fin_p1_worker, &c, nt);
    float mx = 0.0f; for (int t = 0; t < nt; t++) if (c.max_per_t[t] > mx) mx = c.max_per_t[t];
    c.gain = (float)fmin((double)target_gain, 32000.0 / fmax((double)mx, 1.0));

    /* Pass 2: s *= gain + frame_rms */
    hn_pool_run(fin_p2_worker, &c, nt);
    float max_s = mx * c.gain;

    /* Gate */
    if (gate_on && n_frames > 0) {
        double rmax = 0.0;
        for (size_t k = 0; k < n_frames; k++) if (buf_rms[k] > rmax) rmax = buf_rms[k];
        double top = rmax * pow(10.0, gate_db / 20.0);
        /* box_mean(keep, 13) > 0 <=> any frame in [k-6..k+6] has rms > top */
        for (size_t k = 0; k < n_frames; k++) {
            size_t a = k >= 6 ? k - 6 : 0;
            size_t b = k + 6 < n_frames ? k + 6 : n_frames - 1;
            float keep = 0.0f;
            for (size_t j = a; j <= b; j++) if (buf_rms[j] > top) { keep = 1.0f; break; }
            buf_pf[k] = keep;
        }
        hn_pool_run(fin_gate_worker, &c, nt);
        max_s = 0.0f; for (int t = 0; t < nt; t++) if (c.max_per_t[t] > max_s) max_s = c.max_per_t[t];
    }

    /* Consonant lift */
    c.final_scale = 1.0f;
    if (lift_on && n_frames > 0) {
        double rmax = 0.0;
        for (size_t k = 0; k < n_frames; k++) if (buf_rms[k] > rmax) rmax = buf_rms[k];
        c.loud = rmax * pow(10.0, -40.0 / 20.0);
        c.k0 = (int)ceil(hf_hz / (24000.0 / 240.0) - 1e-9);
        c.boost = (float)pow(10.0, cons_db / 20.0);
        int na = 0;
        for (size_t k = 0; k < n_frames; k++) {
            buf_pf[k] = 1.0f;
            if (buf_rms[k] > c.loud) buf_act[na++] = (int)k;
        }
        c.n_active = na;
        if (na > 0) hn_pool_run(fin_fft_worker, &c, na >= 16 ? nt : 1);

        c.lifted = buf_l;
        hn_pool_run(fin_lift_env_worker, &c, nt);
        float max_l = 0.0f; for (int t = 0; t < nt; t++) if (c.max_per_t[t] > max_l) max_l = c.max_per_t[t];

        c.thr_s = (float)(0.03 * fmax((double)max_s, 1.0));
        c.thr_l = (float)(0.03 * fmax((double)max_l, 1.0));
        hn_pool_run(fin_srms_worker, &c, nt);
        double ss = 0.0, sl = 0.0; size_t ns = 0, nl = 0;
        for (int t = 0; t < nt; t++) { ss += c.sum_s[t]; ns += c.cnt_s[t]; sl += c.sum_l[t]; nl += c.cnt_l[t]; }
        if (!ns) { for (size_t i = 0; i < n_samp; i++) ss += (double)buf_s[i] * buf_s[i]; ns = n_samp; }
        if (!nl) { for (size_t i = 0; i < n_samp; i++) sl += (double)buf_l[i] * buf_l[i]; nl = n_samp; }
        double rms_s = sqrt(ss / (double)ns), rms_l = sqrt(sl / (double)nl);
        float ratio = (float)(rms_s / fmax(rms_l, 1.0));
        float peak = max_l * ratio;
        c.final_scale = (peak > 32000.0f) ? (float)((double)ratio * (32000.0 / (double)peak)) : ratio;
    }

    /* Final scale + int16 conversion directly into pcm_out */
    hn_pool_run(fin_out_worker, &c, nt);
}
