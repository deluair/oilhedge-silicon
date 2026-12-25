/*
 * oilhedge_ref.c — Fair scalar (-fno-tree-vectorize) and NEON-SIMD (-DUSE_NEON)
 * C reference implementation for deluair/oilhedge-silicon.
 *
 * Implements identical binary I/O protocol, O_NONBLOCK + S_ISREG non-regular/FIFO
 * guard, TOCTOU-free aliasing guard, private MAP_PRIVATE|MAP_ANON input copy,
 * canonical exit-code ordering (20 -> 21 -> 22 -> 23 -> 30), IEEE-754 0x7FF input
 * & post-compute output finiteness guards, CNTVCT_EL0/CNTFRQ_EL0 timing, strict
 * zero-look-ahead multi-horizon cross-hedging (OLS, ECM, Rolling-252d, RiskMetrics
 * EWMA, Historical & Cornish-Fisher VaR/ES, B=2,000 4-chain circular block bootstrap
 * with umulh Barrett remainder), optional segment-ID gap filtering (flags == 1),
 * and Schwartz-Smith (2000) two-factor Kalman filter profile-likelihood grid +
 * multi-start adaptive-restart Nelder-Mead MLE.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef USE_NEON
#include <arm_neon.h>
#endif

/* Exact exit codes (identical across oilhedge_arm64, oilhedge_c, oilhedge_c_simd) */
enum {
    EXIT_OK            = 0,
    EXIT_BAD_ARGC      = 10,
    EXIT_OPEN_IN       = 11,
    EXIT_STAT_IN       = 12,
    EXIT_OPEN_OUT      = 13,
    EXIT_ALIAS         = 14,
    EXIT_IO_READ       = 15,
    EXIT_IO_WRITE      = 16,
    EXIT_IO_CLOSE      = 17,
    EXIT_BAD_HEADER    = 20,
    EXIT_BAD_DIMS      = 21,
    EXIT_NONFINITE_IN  = 22,
    EXIT_DOMAIN        = 23,
    EXIT_NONFINITE_OUT = 30
};

#define IN_MAGIC      0x484C494Fu /* "OILH" */
#define OUT_MAGIC     0x524C494Fu /* "OILR" */
#define VERSION_1     1u
#define MODE_COMP     1u
#define MODE_PROBE    2u
#define FLAG_SEG_IDS  1u
#define MAX_FILE_BYTES (64ULL * 1024ULL * 1024ULL)

#define CH_REC_DOUBLES 36
#define SS_SUM_DOUBLES 24
#define DT_YEAR (1.0 / 252.0)
#define LOG_2PI 1.83787706640934548356

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t flags;
    uint32_t n_obs;
    uint32_t n_assets;
    uint32_t n_boot;
    uint32_t block_len;
    uint32_t n_ss_obs;
    uint32_t n_maturities;
    uint32_t n_grid;
    uint32_t n_opt_starts;
    double   ewma_lambda;
    uint64_t rng_seed;
} InHeader;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t status;
    uint64_t elapsed_ticks;
    uint64_t cntfrq_hz;
    uint32_t n_obs;
    uint32_t n_assets;
    uint32_t n_ss_obs;
    uint32_t n_grid;
    uint64_t payload_bytes;
    uint64_t reserved;
} OutHeader;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline int is_finite_f64(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return (u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

/* ------------------------------------------------------------------------
 * Subnormal-safe branchless _ln_f64 / _ln_2d and split-k _exp_f64 / _exp_2d
 * Exact same 8-term minimax ln and degree-13 exp coefficients used in
 * BOTH Mode 2 probe and Schwartz-Smith Kalman filter across all 3 binaries.
 * ------------------------------------------------------------------------ */
static inline double ln_scalar(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    int is_sub = (u < 0x0010000000000000ULL);
    double scale = is_sub ? 18014398509481984.0 : 1.0; /* 2^54 */
    double adj   = is_sub ? -54.0 : 0.0;
    double x1 = x * scale;
    uint64_t u1;
    memcpy(&u1, &x1, 8);
    int64_t diff = (int64_t)(u1 - 0x3FE6A09E667F3BCDULL);
    int64_t k = diff >> 52;
    uint64_t m_bits = u1 - ((uint64_t)k << 52);
    double m;
    memcpy(&m, &m_bits, 8);
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double t4 = t2 * t2;
    double t8 = t4 * t4;
    double p01 = 3.33333333333333315e-01 + t2 * 2.00000000000004396e-01;
    double p23 = 1.42857142854005609e-01 + t2 * 1.11111111961110801e-01;
    double p45 = 9.09089779538095333e-02 + t2 * 7.69312108217418272e-02;
    double p67 = 6.63435614466663104e-02 + t2 * 6.54360851578949521e-02;
    double poly = (p01 + t4 * p23) + t8 * (p45 + t4 * p67);
    double kf = (double)k + adj;
    const double LN2_HI = 0.69314718055992954524; /* 0x3fe62e42fefa3800 */
    const double LN2_LO = 1.5764446260080723474e-14; /* 0x3d2ef35793c76730 */
    double t2_p = t2 * poly;
    double two_t = t + t;
    double lo = fma(kf, LN2_LO, two_t * t2_p);
    return fma(kf, LN2_HI, two_t + lo);
}

static inline double exp_scalar(double x) {
    const double INV_LN2 = 1.44269504088896338700; /* 0x3ff71547652b82fe */
    const double LN2_HI  = 0.69314718036912381649; /* 0x3fe62e42fee00000 */
    const double LN2_LO  = 1.9082149292705877000e-10; /* 0x3dea39ef35793c76 */
    double kf = rint(x * INV_LN2);
    double r = fma(-kf, LN2_LO, fma(-kf, LN2_HI, x));
    double r2 = r * r;
    double r4 = r2 * r2;
    double r8 = r4 * r4;
    double p01   = 1.0 + r;
    double p23   = 0.5 + r * (1.0 / 6.0);
    double p45   = (1.0 / 24.0) + r * (1.0 / 120.0);
    double p67   = (1.0 / 720.0) + r * (1.0 / 5040.0);
    double p89   = (1.0 / 40320.0) + r * (1.0 / 362880.0);
    double p1011 = (1.0 / 3628800.0) + r * (1.0 / 39916800.0);
    double p1213 = (1.0 / 479001600.0) + r * (1.0 / 6227020800.0);
    double poly = ((p01 + r2 * p23) + r4 * (p45 + r2 * p67))
                + r8 * ((p89 + r2 * p1011) + r4 * p1213);
    int64_t ki = (int64_t)kf;
    int64_t k1 = ki >> 1;
    int64_t k2 = ki - k1;
    uint64_t s1_u = (uint64_t)(k1 + 1023) << 52;
    uint64_t s2_u = (uint64_t)(k2 + 1023) << 52;
    double s1, s2;
    memcpy(&s1, &s1_u, 8);
    memcpy(&s2, &s2_u, 8);
    return (poly * s1) * s2;
}

#ifdef USE_NEON
static inline float64x2_t ln_2d_neon(float64x2_t x) {
    uint64x2_t u = vreinterpretq_u64_f64(x);
    uint64x2_t is_sub = vcltq_u64(u, vdupq_n_u64(0x0010000000000000ULL));
    float64x2_t scale = vbslq_f64(is_sub, vdupq_n_f64(18014398509481984.0), vdupq_n_f64(1.0));
    float64x2_t adj   = vbslq_f64(is_sub, vdupq_n_f64(-54.0), vdupq_n_f64(0.0));
    float64x2_t x1 = vmulq_f64(x, scale);
    uint64x2_t u1 = vreinterpretq_u64_f64(x1);
    int64x2_t diff = vreinterpretq_s64_u64(vsubq_u64(u1, vdupq_n_u64(0x3FE6A09E667F3BCDULL)));
    int64x2_t k = vshrq_n_s64(diff, 52);
    uint64x2_t m_bits = vsubq_u64(u1, vshlq_n_u64(vreinterpretq_u64_s64(k), 52));
    float64x2_t m = vreinterpretq_f64_u64(m_bits);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t t = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t t2 = vmulq_f64(t, t);
    float64x2_t t4 = vmulq_f64(t2, t2);
    float64x2_t t8 = vmulq_f64(t4, t4);
    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(3.33333333333333315e-01), t2, vdupq_n_f64(2.00000000000004396e-01));
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.42857142854005609e-01), t2, vdupq_n_f64(1.11111111961110801e-01));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(9.09089779538095333e-02), t2, vdupq_n_f64(7.69312108217418272e-02));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(6.63435614466663104e-02), t2, vdupq_n_f64(6.54360851578949521e-02));
    float64x2_t poly = vfmaq_f64(vfmaq_f64(p01, t4, p23), t8, vfmaq_f64(p45, t4, p67));
    float64x2_t kf = vaddq_f64(vcvtq_f64_s64(k), adj);
    float64x2_t two_t = vaddq_f64(t, t);
    float64x2_t lo = vfmaq_f64(vmulq_f64(two_t, vmulq_f64(t2, poly)), kf, vdupq_n_f64(1.5764446260080723474e-14));
    return vfmaq_f64(vaddq_f64(two_t, lo), kf, vdupq_n_f64(0.69314718055992954524));
}

/* Fair 4-point Kalman kernel inlines domain-normal Estrin ln(del) directly with
 * interleaved Group A+B upfront 4-fdiv scheduling inside ss_kalman_ll_4pt_neon. */

static inline float64x2_t exp_2d_neon(float64x2_t x) {
    float64x2_t kf = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(1.44269504088896338700)));
    float64x2_t r = vfmsq_f64(vfmsq_f64(x, kf, vdupq_n_f64(0.69314718036912381649)),
                              kf, vdupq_n_f64(1.9082149292705877000e-10));
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);
    float64x2_t p01   = vaddq_f64(vdupq_n_f64(1.0), r);
    float64x2_t p23   = vfmaq_f64(vdupq_n_f64(0.5), r, vdupq_n_f64(1.0 / 6.0));
    float64x2_t p45   = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, vdupq_n_f64(1.0 / 120.0));
    float64x2_t p67   = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), r, vdupq_n_f64(1.0 / 5040.0));
    float64x2_t p89   = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r, vdupq_n_f64(1.0 / 362880.0));
    float64x2_t p1011 = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), r, vdupq_n_f64(1.0 / 39916800.0));
    float64x2_t p1213 = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r, vdupq_n_f64(1.0 / 6227020800.0));
    float64x2_t lo_p = vfmaq_f64(vfmaq_f64(p01, r2, p23), r4, vfmaq_f64(p45, r2, p67));
    float64x2_t hi_p = vfmaq_f64(vfmaq_f64(p89, r2, p1011), r4, p1213);
    float64x2_t poly = vfmaq_f64(lo_p, r8, hi_p);
    int64x2_t ki = vcvtq_s64_f64(kf);
    int64x2_t k1 = vshrq_n_s64(ki, 1);
    int64x2_t k2 = vsubq_s64(ki, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    return vmulq_f64(vmulq_f64(poly, s1), s2);
}
#endif

/* Deterministic xorshift64* PRNG (identical to ARM64 kernel) */
static inline uint64_t xorshift64star(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* Branchless umulh Barrett remainder (bit-exact r % d, matched with ARM64) */
static inline uint32_t barrett_rem_u64(uint64_t r, uint64_t d, uint64_t q0) {
    uint64_t q = (uint64_t)(((__uint128_t)r * (__uint128_t)q0) >> 64);
    uint64_t rem = r - q * d;
    if (rem >= d) rem -= d;
    if (rem >= d) rem -= d;
    return (uint32_t)rem;
}

/* In-place heapsort (zero libc qsort, O(n log n) worst-case) */
static void heapsort_f64(double *a, uint32_t n) {
    if (n < 2) return;
    for (int64_t start = (int64_t)(n / 2) - 1; start >= 0; --start) {
        uint32_t root = (uint32_t)start;
        for (;;) {
            uint32_t child = 2 * root + 1;
            if (child >= n) break;
            if (child + 1 < n && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double tmp = a[root]; a[root] = a[child]; a[child] = tmp;
                root = child;
            } else break;
        }
    }
    for (uint32_t end = n - 1; end > 0; --end) {
        double tmp = a[end]; a[end] = a[0]; a[0] = tmp;
        uint32_t root = 0;
        for (;;) {
            uint32_t child = 2 * root + 1;
            if (child >= end) break;
            if (child + 1 < end && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double t = a[root]; a[root] = a[child]; a[child] = t;
                root = child;
            } else break;
        }
    }
}

/* Compute Historical 95%/99% VaR & ES + Cornish-Fisher 95%/99% VaR */
static void compute_risk_metrics(const double *r, uint32_t n, double *scratch,
                                 double *var95_h, double *es95_h,
                                 double *var99_h, double *es99_h,
                                 double *var95_cf, double *var99_cf) {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        scratch[i] = r[i];
        sum += r[i];
    }
    double mu = sum / (double)n;
    double cm2 = 0.0, cm3 = 0.0, cm4 = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double d = r[i] - mu;
        double d2 = d * d;
        cm2 += d2;
        cm3 += d2 * d;
        cm4 += d2 * d2;
    }
    double var = cm2 / (double)n;
    double sd = sqrt(var > 1e-30 ? var : 1e-30);
    double inv_sd = 1.0 / sd;
    double skew = (cm3 / (double)n) * inv_sd * inv_sd * inv_sd;
    double exkurt = (cm4 / (double)n) * (inv_sd * inv_sd) * (inv_sd * inv_sd) - 3.0;
    /* Clamp extreme higher moments for finite CF stability */
    if (skew > 10.0) skew = 10.0; else if (skew < -10.0) skew = -10.0;
    if (exkurt > 40.0) exkurt = 40.0; else if (exkurt < -2.0) exkurt = -2.0;

    const double z95 = -1.6448536269514722;
    const double z99 = -2.3263478740408408;
    double z95_2 = z95 * z95, z95_3 = z95_2 * z95;
    double z99_2 = z99 * z99, z99_3 = z99_2 * z99;
    double cf95 = z95 + (1.0/6.0)*(z95_2 - 1.0)*skew
                      + (1.0/24.0)*(z95_3 - 3.0*z95)*exkurt
                      - (1.0/36.0)*(2.0*z95_3 - 5.0*z95)*skew*skew;
    double cf99 = z99 + (1.0/6.0)*(z99_2 - 1.0)*skew
                      + (1.0/24.0)*(z99_3 - 3.0*z99)*exkurt
                      - (1.0/36.0)*(2.0*z99_3 - 5.0*z99)*skew*skew;
    *var95_cf = -(mu + cf95 * sd);
    *var99_cf = -(mu + cf99 * sd);

    heapsort_f64(scratch, n);
    uint32_t k95 = (uint32_t)(0.05 * (double)n);
    if (k95 < 1) k95 = 1;
    uint32_t k99 = (uint32_t)(0.01 * (double)n);
    if (k99 < 1) k99 = 1;
    *var95_h = -scratch[k95];
    *var99_h = -scratch[k99];
    double s95 = 0.0;
    for (uint32_t i = 0; i < k95; ++i) s95 += scratch[i];
    *es95_h = -(s95 / (double)k95);
    double s99 = 0.0;
    for (uint32_t i = 0; i < k99; ++i) s99 += scratch[i];
    *es99_h = -(s99 / (double)k99);
}

/* ------------------------------------------------------------------------
 * Block Bootstrap Core (B replications, circular wrap, block_len L)
 * Fairly matched with ARM64: 4 independent NEON accumulator chains +
 * 2-block pairing for L == 21 in USE_NEON builds.
 * ------------------------------------------------------------------------ */
static void run_block_bootstrap(const double *ds_wrap, const double *df_wrap,
                                uint32_t n_ret, uint32_t n_boot, uint32_t block_len,
                                const uint32_t *starts, uint32_t n_blocks,
                                double *boot_beta, double *boot_he) {
    uint32_t n_eff = n_blocks * block_len;
    double inv_n = 1.0 / (double)n_eff;

    for (uint32_t b = 0; b < n_boot; ++b) {
        const uint32_t *bs = starts + (size_t)b * n_blocks;
#ifdef USE_NEON
        float64x2_t vs0 = vdupq_n_f64(0.0), vs1 = vdupq_n_f64(0.0);
        float64x2_t vs2 = vdupq_n_f64(0.0), vs3 = vdupq_n_f64(0.0);
        float64x2_t vf0 = vdupq_n_f64(0.0), vf1 = vdupq_n_f64(0.0);
        float64x2_t vf2 = vdupq_n_f64(0.0), vf3 = vdupq_n_f64(0.0);
        float64x2_t vss0 = vdupq_n_f64(0.0), vss1 = vdupq_n_f64(0.0);
        float64x2_t vss2 = vdupq_n_f64(0.0), vss3 = vdupq_n_f64(0.0);
        float64x2_t vff0 = vdupq_n_f64(0.0), vff1 = vdupq_n_f64(0.0);
        float64x2_t vff2 = vdupq_n_f64(0.0), vff3 = vdupq_n_f64(0.0);
        float64x2_t vsf0 = vdupq_n_f64(0.0), vsf1 = vdupq_n_f64(0.0);
        float64x2_t vsf2 = vdupq_n_f64(0.0), vsf3 = vdupq_n_f64(0.0);

        if (block_len == 21u) {
            uint32_t k = 0;
            for (; k + 1u < n_blocks; k += 2u) {
                const double *ps0 = ds_wrap + bs[k];
                const double *pf0 = df_wrap + bs[k];
                const double *ps1 = ds_wrap + bs[k + 1u];
                const double *pf1 = df_wrap + bs[k + 1u];

                #define ACC_STEP_A(p_s, p_f, off) do { \
                    float64x2_t a0 = vld1q_f64((p_s) + (off)); \
                    float64x2_t a1 = vld1q_f64((p_s) + (off) + 2); \
                    float64x2_t b0 = vld1q_f64((p_f) + (off)); \
                    float64x2_t b1 = vld1q_f64((p_f) + (off) + 2); \
                    vs0 = vaddq_f64(vs0, a0); vs1 = vaddq_f64(vs1, a1); \
                    vf0 = vaddq_f64(vf0, b0); vf1 = vaddq_f64(vf1, b1); \
                    vss0 = vfmaq_f64(vss0, a0, a0); vss1 = vfmaq_f64(vss1, a1, a1); \
                    vff0 = vfmaq_f64(vff0, b0, b0); vff1 = vfmaq_f64(vff1, b1, b1); \
                    vsf0 = vfmaq_f64(vsf0, a0, b0); vsf1 = vfmaq_f64(vsf1, a1, b1); \
                } while (0)
                #define ACC_STEP_B(p_s, p_f, off) do { \
                    float64x2_t a0 = vld1q_f64((p_s) + (off)); \
                    float64x2_t a1 = vld1q_f64((p_s) + (off) + 2); \
                    float64x2_t b0 = vld1q_f64((p_f) + (off)); \
                    float64x2_t b1 = vld1q_f64((p_f) + (off) + 2); \
                    vs2 = vaddq_f64(vs2, a0); vs3 = vaddq_f64(vs3, a1); \
                    vf2 = vaddq_f64(vf2, b0); vf3 = vaddq_f64(vf3, b1); \
                    vss2 = vfmaq_f64(vss2, a0, a0); vss3 = vfmaq_f64(vss3, a1, a1); \
                    vff2 = vfmaq_f64(vff2, b0, b0); vff3 = vfmaq_f64(vff3, b1, b1); \
                    vsf2 = vfmaq_f64(vsf2, a0, b0); vsf3 = vfmaq_f64(vsf3, a1, b1); \
                } while (0)

                ACC_STEP_A(ps0, pf0, 0);
                ACC_STEP_B(ps0, pf0, 4);
                ACC_STEP_A(ps0, pf0, 8);
                ACC_STEP_B(ps0, pf0, 12);
                ACC_STEP_A(ps0, pf0, 16);

                ACC_STEP_B(ps1, pf1, 0);
                ACC_STEP_A(ps1, pf1, 4);
                ACC_STEP_B(ps1, pf1, 8);
                ACC_STEP_A(ps1, pf1, 12);
                ACC_STEP_B(ps1, pf1, 16);

                float64x2_t s20 = vcombine_f64(vld1_f64(ps0 + 20), vld1_f64(ps1 + 20));
                float64x2_t f20 = vcombine_f64(vld1_f64(pf0 + 20), vld1_f64(pf1 + 20));
                vs2 = vaddq_f64(vs2, s20); vf2 = vaddq_f64(vf2, f20);
                vss2 = vfmaq_f64(vss2, s20, s20);
                vff2 = vfmaq_f64(vff2, f20, f20);
                vsf2 = vfmaq_f64(vsf2, s20, f20);
            }
            if (k < n_blocks) {
                const double *ps0 = ds_wrap + bs[k];
                const double *pf0 = df_wrap + bs[k];
                ACC_STEP_A(ps0, pf0, 0);
                ACC_STEP_B(ps0, pf0, 4);
                ACC_STEP_A(ps0, pf0, 8);
                ACC_STEP_B(ps0, pf0, 12);
                ACC_STEP_A(ps0, pf0, 16);
                float64x2_t s20 = vsetq_lane_f64(ps0[20], vdupq_n_f64(0.0), 0);
                float64x2_t f20 = vsetq_lane_f64(pf0[20], vdupq_n_f64(0.0), 0);
                vs2 = vaddq_f64(vs2, s20); vf2 = vaddq_f64(vf2, f20);
                vss2 = vfmaq_f64(vss2, s20, s20);
                vff2 = vfmaq_f64(vff2, f20, f20);
                vsf2 = vfmaq_f64(vsf2, s20, f20);
            }
            #undef ACC_STEP_A
            #undef ACC_STEP_B
        } else {
            for (uint32_t k = 0; k < n_blocks; ++k) {
                uint32_t st = bs[k];
                const double *ps = ds_wrap + st;
                const double *pf = df_wrap + st;
                uint32_t j = 0;
                for (; j + 4u <= block_len; j += 4u) {
                    float64x2_t a0 = vld1q_f64(ps + j);
                    float64x2_t a1 = vld1q_f64(ps + j + 2);
                    float64x2_t b0 = vld1q_f64(pf + j);
                    float64x2_t b1 = vld1q_f64(pf + j + 2);
                    vs0 = vaddq_f64(vs0, a0); vs1 = vaddq_f64(vs1, a1);
                    vf0 = vaddq_f64(vf0, b0); vf1 = vaddq_f64(vf1, b1);
                    vss0 = vfmaq_f64(vss0, a0, a0); vss1 = vfmaq_f64(vss1, a1, a1);
                    vff0 = vfmaq_f64(vff0, b0, b0); vff1 = vfmaq_f64(vff1, b1, b1);
                    vsf0 = vfmaq_f64(vsf0, a0, b0); vsf1 = vfmaq_f64(vsf1, a1, b1);
                }
                for (; j < block_len; ++j) {
                    float64x2_t a0 = vsetq_lane_f64(ps[j], vdupq_n_f64(0.0), 0);
                    float64x2_t b0 = vsetq_lane_f64(pf[j], vdupq_n_f64(0.0), 0);
                    vs2 = vaddq_f64(vs2, a0); vf2 = vaddq_f64(vf2, b0);
                    vss2 = vfmaq_f64(vss2, a0, a0);
                    vff2 = vfmaq_f64(vff2, b0, b0);
                    vsf2 = vfmaq_f64(vsf2, a0, b0);
                }
            }
        }
        double sum_s  = vaddvq_f64(vaddq_f64(vaddq_f64(vs0, vs1), vaddq_f64(vs2, vs3)));
        double sum_f  = vaddvq_f64(vaddq_f64(vaddq_f64(vf0, vf1), vaddq_f64(vf2, vf3)));
        double sum_ss = vaddvq_f64(vaddq_f64(vaddq_f64(vss0, vss1), vaddq_f64(vss2, vss3)));
        double sum_ff = vaddvq_f64(vaddq_f64(vaddq_f64(vff0, vff1), vaddq_f64(vff2, vff3)));
        double sum_sf = vaddvq_f64(vaddq_f64(vaddq_f64(vsf0, vsf1), vaddq_f64(vsf2, vsf3)));
#else
        double sum_s = 0.0, sum_f = 0.0, sum_ss = 0.0, sum_ff = 0.0, sum_sf = 0.0;
        for (uint32_t k = 0; k < n_blocks; ++k) {
            uint32_t st = bs[k];
            const double *ps = ds_wrap + st;
            const double *pf = df_wrap + st;
            for (uint32_t j = 0; j < block_len; ++j) {
                double a = ps[j], c = pf[j];
                sum_s += a; sum_f += c;
                sum_ss += a * a; sum_ff += c * c; sum_sf += a * c;
            }
        }
#endif
        double ms = sum_s * inv_n;
        double mf = sum_f * inv_n;
        double vss = sum_ss * inv_n - ms * ms;
        double vff = sum_ff * inv_n - mf * mf;
        double vsf = sum_sf * inv_n - ms * mf;
        double beta = (vff > 1e-30) ? (vsf / vff) : 0.0;
        double he   = (vss > 1e-30 && vff > 1e-30) ? ((vsf * vsf) / (vss * vff)) : 0.0;
        if (he > 1.0) he = 1.0; else if (he < 0.0) he = 0.0;
        boot_beta[b] = beta;
        boot_he[b] = he;
    }
    (void)n_ret;
}

/* ------------------------------------------------------------------------
 * Schwartz-Smith (2000) Exact 2x2 Woodbury Kalman Filter
 * ------------------------------------------------------------------------ */
static double ss_kalman_ll_scalar(const double *y_mat, uint32_t T,
                                  const double *mats, const double *th,
                                  double *chi_out, double *xi_out,
                                  double *rmse_log_m, double *rmse_usd_m,
                                  const double *fut_raw) {
    double kappa = th[0], sig_c = th[1], lam_c = th[2], mu_x = th[3];
    double sig_x = th[4], rho   = th[5], mu_xs = th[6], sig_m = th[7];

    double g1 = exp_scalar(-kappa * DT_YEAR);
    double g1_2 = g1 * g1;
    double w11 = (sig_c * sig_c) / (2.0 * kappa) * (1.0 - g1_2);
    double w12 = (rho * sig_c * sig_x) / kappa * (1.0 - g1);
    double w22 = sig_x * sig_x * DT_YEAR;
    double mu_dt = mu_x * DT_YEAR;

    double z[4], d[4];
    double g11 = 0.0, g12 = 0.0;
    for (int m = 0; m < 4; ++m) {
        double Tm = mats[m];
        double em = exp_scalar(-kappa * Tm);
        double em2 = em * em;
        z[m] = em;
        g11 += em2;
        g12 += em;
        double var_m = (sig_c * sig_c) / (2.0 * kappa) * (1.0 - em2)
                     + sig_x * sig_x * Tm
                     + 2.0 * (rho * sig_c * sig_x) / kappa * (1.0 - em);
        d[m] = mu_xs * Tm - (1.0 - em) * (lam_c / kappa) + 0.5 * var_m;
    }
    double s2 = sig_m * sig_m;
    double tau = 1.0 / s2;
    double b11 = tau * g11, b12 = tau * g12, b22 = tau * 4.0;
    double detB = b11 * b22 - b12 * b12;
    double log_s2_4 = 4.0 * ln_scalar(s2);

    /* Initial state: chi_0 = 0, xi_0 = y_{0,3} - d[3], weakly diffuse P_0 */
    double chi = 0.0;
    double xi  = y_mat[3] - d[3];
    double p11 = 0.25, p12 = 0.0, p22 = 1.0;

    double ll = 0.0;
    double se_log[4] = {0, 0, 0, 0};
    double se_usd[4] = {0, 0, 0, 0};

    for (uint32_t t = 0; t < T; ++t) {
        double cp = g1 * chi;
        double xp = xi + mu_dt;
        double q11 = g1_2 * p11 + w11;
        double q12 = g1 * p12 + w12;
        double q22 = p22 + w22;

        const double *yt = y_mat + (size_t)t * 4;
        double v0 = yt[0] - d[0] - z[0] * cp - xp;
        double v1 = yt[1] - d[1] - z[1] * cp - xp;
        double v2 = yt[2] - d[2] - z[2] * cp - xp;
        double v3 = yt[3] - d[3] - z[3] * cp - xp;

        double vv = v0*v0 + v1*v1 + v2*v2 + v3*v3;
        double u1 = tau * (z[0]*v0 + z[1]*v1 + z[2]*v2 + z[3]*v3);
        double u2 = tau * (v0 + v1 + v2 + v3);

        double detQ = q11 * q22 - q12 * q12;
        double delta = 1.0 + b11*q11 + 2.0*b12*q12 + b22*q22 + detB * detQ;
        if (delta <= 1e-30) return -1e30;
        double inv_delta = 1.0 / delta;

        p11 = (q11 + b22 * detQ) * inv_delta;
        p12 = (q12 - b12 * detQ) * inv_delta;
        p22 = (q22 + b11 * detQ) * inv_delta;

        double dc = p11 * u1 + p12 * u2;
        double dx = p12 * u1 + p22 * u2;
        chi = cp + dc;
        xi  = xp + dx;

        double quad = tau * vv - (u1 * dc + u2 * dx);
        ll += -0.5 * (4.0 * LOG_2PI + log_s2_4 + ln_scalar(delta) + quad);

        if (chi_out) {
            chi_out[t] = chi;
            xi_out[t]  = xi;
            for (int m = 0; m < 4; ++m) {
                double yhat = d[m] + z[m] * chi + xi;
                double err = yt[m] - yhat;
                se_log[m] += err * err;
                double fhat = exp_scalar(yhat);
                double eusd = fut_raw[(size_t)t * 4 + m] - fhat;
                se_usd[m] += eusd * eusd;
            }
        }
    }
    if (rmse_log_m && rmse_usd_m) {
        for (int m = 0; m < 4; ++m) {
            rmse_log_m[m] = sqrt(se_log[m] / (double)T);
            rmse_usd_m[m] = sqrt(se_usd[m] / (double)T);
        }
    }
    return ll;
}

#ifdef USE_NEON
/* 4-point (2 x float64x2_t) simultaneous NEON Woodbury Kalman Filter.
 * Algorithm-matched with scripts/build_asm.py (_ss4_t_loop): interleaves Group A & B,
 * computes P numerators early, issues all four vdivq_f64 (1/delA, 1/delB, tA, tB) and
 * folds kf*LN2 BEFORE the maturity-by-maturity innovation block so divide latency
 * overlaps FMAs with low register pressure. */
static void ss_kalman_ll_4pt_neon(const double * restrict y_mat, uint32_t T,
                                  const double * restrict mats,
                                  const double * restrict th4,
                                  double * restrict ll_out) {
    double g1_a[4], g12_a[4], w11_a[4], w12_a[4], w22_a[4], mudt_a[4];
    double b11_a[4], b12_a[4], b22_a[4], detB_a[4], tau_a[4], c0_a[4];
    double z_a[4][4], d_a[4][4], xi0_a[4];

    for (int k = 0; k < 4; ++k) {
        const double *th = th4 + k * 8;
        double kappa = th[0], sig_c = th[1], lam_c = th[2], mu_x = th[3];
        double sig_x = th[4], rho   = th[5], mu_xs = th[6], sig_m = th[7];
        double g1 = exp_scalar(-kappa * DT_YEAR);
        double g12 = g1 * g1;
        g1_a[k] = g1; g12_a[k] = g12;
        w11_a[k] = (sig_c * sig_c) / (2.0 * kappa) * (1.0 - g12);
        w12_a[k] = (rho * sig_c * sig_x) / kappa * (1.0 - g1);
        w22_a[k] = sig_x * sig_x * DT_YEAR;
        mudt_a[k] = mu_x * DT_YEAR;
        double g11 = 0.0, g12_s = 0.0;
        for (int m = 0; m < 4; ++m) {
            double Tm = mats[m];
            double em = exp_scalar(-kappa * Tm);
            double em2 = em * em;
            z_a[m][k] = em;
            g11 += em2; g12_s += em;
            double var_m = (sig_c * sig_c) / (2.0 * kappa) * (1.0 - em2)
                         + sig_x * sig_x * Tm
                         + 2.0 * (rho * sig_c * sig_x) / kappa * (1.0 - em);
            d_a[m][k] = mu_xs * Tm - (1.0 - em) * (lam_c / kappa) + 0.5 * var_m;
        }
        double s2 = sig_m * sig_m;
        double tau = 1.0 / s2;
        tau_a[k] = tau;
        b11_a[k] = tau * g11;
        b12_a[k] = tau * g12_s;
        b22_a[k] = tau * 4.0;
        detB_a[k] = b11_a[k] * b22_a[k] - b12_a[k] * b12_a[k];
        c0_a[k] = 4.0 * LOG_2PI + 4.0 * ln_scalar(s2);
        xi0_a[k] = y_mat[3] - d_a[3][k];
    }

    float64x2_t g1A = vld1q_f64(g1_a),   g1B = vld1q_f64(g1_a + 2);
    float64x2_t g12A = vld1q_f64(g12_a), g12B = vld1q_f64(g12_a + 2);
    float64x2_t w11A = vld1q_f64(w11_a), w11B = vld1q_f64(w11_a + 2);
    float64x2_t w12A = vld1q_f64(w12_a), w12B = vld1q_f64(w12_a + 2);
    float64x2_t w22A = vld1q_f64(w22_a), w22B = vld1q_f64(w22_a + 2);
    float64x2_t muA  = vld1q_f64(mudt_a), muB = vld1q_f64(mudt_a + 2);
    float64x2_t b11A = vld1q_f64(b11_a), b11B = vld1q_f64(b11_a + 2);
    float64x2_t b12A = vld1q_f64(b12_a), b12B = vld1q_f64(b12_a + 2);
    float64x2_t b22A = vld1q_f64(b22_a), b22B = vld1q_f64(b22_a + 2);
    float64x2_t dBA  = vld1q_f64(detB_a), dBB = vld1q_f64(detB_a + 2);
    float64x2_t tauA = vld1q_f64(tau_a), tauB = vld1q_f64(tau_a + 2);
    float64x2_t c0A  = vld1q_f64(c0_a),  c0B  = vld1q_f64(c0_a + 2);

    float64x2_t z0A = vld1q_f64(z_a[0]), z0B = vld1q_f64(z_a[0] + 2);
    float64x2_t z1A = vld1q_f64(z_a[1]), z1B = vld1q_f64(z_a[1] + 2);
    float64x2_t z2A = vld1q_f64(z_a[2]), z2B = vld1q_f64(z_a[2] + 2);
    float64x2_t z3A = vld1q_f64(z_a[3]), z3B = vld1q_f64(z_a[3] + 2);
    float64x2_t d0A = vld1q_f64(d_a[0]), d0B = vld1q_f64(d_a[0] + 2);
    float64x2_t d1A = vld1q_f64(d_a[1]), d1B = vld1q_f64(d_a[1] + 2);
    float64x2_t d2A = vld1q_f64(d_a[2]), d2B = vld1q_f64(d_a[2] + 2);
    float64x2_t d3A = vld1q_f64(d_a[3]), d3B = vld1q_f64(d_a[3] + 2);

    float64x2_t chiA = vdupq_n_f64(0.0), chiB = vdupq_n_f64(0.0);
    float64x2_t xiA  = vld1q_f64(xi0_a), xiB  = vld1q_f64(xi0_a + 2);
    float64x2_t p11A = vdupq_n_f64(0.25), p11B = vdupq_n_f64(0.25);
    float64x2_t p12A = vdupq_n_f64(0.0),  p12B = vdupq_n_f64(0.0);
    float64x2_t p22A = vdupq_n_f64(1.0),  p22B = vdupq_n_f64(1.0);
    float64x2_t accA = vdupq_n_f64(0.0),  accB = vdupq_n_f64(0.0);

    const float64x2_t one    = vdupq_n_f64(1.0);
    const float64x2_t b12A2  = vaddq_f64(b12A, b12A);
    const float64x2_t b12B2  = vaddq_f64(b12B, b12B);
    const uint64x2_t  sqrt_h = vdupq_n_u64(0x3FE6A09E667F3BCDULL);
    const float64x2_t ln2_hi = vdupq_n_f64(0.69314718055992954524);
    const float64x2_t ln2_lo = vdupq_n_f64(1.5764446260080723474e-14);

    for (uint32_t t = 0; t < T; ++t) {
        /* 1. Interleaved Group A & B predict, detQ, del, P numerators */
        float64x2_t cpA  = vmulq_f64(g1A, chiA),        cpB  = vmulq_f64(g1B, chiB);
        float64x2_t xpA  = vaddq_f64(xiA, muA),         xpB  = vaddq_f64(xiB, muB);
        float64x2_t q11A = vfmaq_f64(w11A, g12A, p11A), q11B = vfmaq_f64(w11B, g12B, p11B);
        float64x2_t q12A = vfmaq_f64(w12A, g1A, p12A),  q12B = vfmaq_f64(w12B, g1B, p12B);
        float64x2_t q22A = vaddq_f64(p22A, w22A),       q22B = vaddq_f64(p22B, w22B);

        float64x2_t detQA = vfmsq_f64(vmulq_f64(q11A, q22A), q12A, q12A);
        float64x2_t detQB = vfmsq_f64(vmulq_f64(q11B, q22B), q12B, q12B);

        float64x2_t delA = vfmaq_f64(
            vfmaq_f64(vfmaq_f64(vfmaq_f64(one, b11A, q11A), b12A2, q12A), b22A, q22A),
            dBA, detQA);
        float64x2_t delB = vfmaq_f64(
            vfmaq_f64(vfmaq_f64(vfmaq_f64(one, b11B, q11B), b12B2, q12B), b22B, q22B),
            dBB, detQB);

        float64x2_t np11A = vfmaq_f64(q11A, b22A, detQA), np11B = vfmaq_f64(q11B, b22B, detQB);
        float64x2_t np12A = vfmsq_f64(q12A, b12A, detQA), np12B = vfmsq_f64(q12B, b12B, detQB);
        float64x2_t np22A = vfmaq_f64(q22A, b11A, detQA), np22B = vfmaq_f64(q22B, b11B, detQB);

        /* Issue ALL FOUR vdivq_f64 (idA, idB, tA, tB) + fold kf*LN2 BEFORE innovations */
        float64x2_t idA = vdivq_f64(one, delA), idB = vdivq_f64(one, delB);

        uint64x2_t  uA  = vreinterpretq_u64_f64(delA), uB = vreinterpretq_u64_f64(delB);
        int64x2_t   kA  = vshrq_n_s64(vreinterpretq_s64_u64(vsubq_u64(uA, sqrt_h)), 52);
        int64x2_t   kB  = vshrq_n_s64(vreinterpretq_s64_u64(vsubq_u64(uB, sqrt_h)), 52);
        float64x2_t mA  = vreinterpretq_f64_u64(vsubq_u64(uA, vshlq_n_u64(vreinterpretq_u64_s64(kA), 52)));
        float64x2_t mB  = vreinterpretq_f64_u64(vsubq_u64(uB, vshlq_n_u64(vreinterpretq_u64_s64(kB), 52)));
        float64x2_t kfA = vcvtq_f64_s64(kA), kfB = vcvtq_f64_s64(kB);
        float64x2_t tA  = vdivq_f64(vsubq_f64(mA, one), vaddq_f64(mA, one));
        float64x2_t tB  = vdivq_f64(vsubq_f64(mB, one), vaddq_f64(mB, one));

        accA = vfmaq_f64(vfmaq_f64(accA, kfA, ln2_hi), kfA, ln2_lo);
        accB = vfmaq_f64(vfmaq_f64(accB, kfB, ln2_hi), kfB, ln2_lo);

        /* 2. Maturity-by-maturity accumulation (only 2 temp regs vA/vB) while 4 fdivs run */
        const double *yt = y_mat + (size_t)t * 4;
        float64x2_t y01 = vld1q_f64(yt), y23 = vld1q_f64(yt + 2);

        float64x2_t ym  = vdupq_laneq_f64(y01, 0);
        float64x2_t vA  = vfmsq_f64(vsubq_f64(vsubq_f64(ym, d0A), xpA), z0A, cpA);
        float64x2_t vB  = vfmsq_f64(vsubq_f64(vsubq_f64(ym, d0B), xpB), z0B, cpB);
        float64x2_t vvA = vmulq_f64(vA, vA),  vvB = vmulq_f64(vB, vB);
        float64x2_t szA = vmulq_f64(z0A, vA), szB = vmulq_f64(z0B, vB);
        float64x2_t svA = vA,                 svB = vB;

        ym  = vdupq_laneq_f64(y01, 1);
        vA  = vfmsq_f64(vsubq_f64(vsubq_f64(ym, d1A), xpA), z1A, cpA);
        vB  = vfmsq_f64(vsubq_f64(vsubq_f64(ym, d1B), xpB), z1B, cpB);
        vvA = vfmaq_f64(vvA, vA, vA);         vvB = vfmaq_f64(vvB, vB, vB);
        szA = vfmaq_f64(szA, z1A, vA);        szB = vfmaq_f64(szB, z1B, vB);
        svA = vaddq_f64(svA, vA);             svB = vaddq_f64(svB, vB);

        ym  = vdupq_laneq_f64(y23, 0);
        vA  = vfmsq_f64(vsubq_f64(vsubq_f64(ym, d2A), xpA), z2A, cpA);
        vB  = vfmsq_f64(vsubq_f64(vsubq_f64(ym, d2B), xpB), z2B, cpB);
        vvA = vfmaq_f64(vvA, vA, vA);         vvB = vfmaq_f64(vvB, vB, vB);
        szA = vfmaq_f64(szA, z2A, vA);        szB = vfmaq_f64(szB, z2B, vB);
        svA = vaddq_f64(svA, vA);             svB = vaddq_f64(svB, vB);

        ym  = vdupq_laneq_f64(y23, 1);
        vA  = vfmsq_f64(vsubq_f64(vsubq_f64(ym, d3A), xpA), z3A, cpA);
        vB  = vfmsq_f64(vsubq_f64(vsubq_f64(ym, d3B), xpB), z3B, cpB);
        vvA = vfmaq_f64(vvA, vA, vA);         vvB = vfmaq_f64(vvB, vB, vB);
        szA = vfmaq_f64(szA, z3A, vA);        szB = vfmaq_f64(szB, z3B, vB);
        svA = vaddq_f64(svA, vA);             svB = vaddq_f64(svB, vB);

        /* 3. Finalize P, state update, quad, and 8-term Estrin ln(m) */
        p11A = vmulq_f64(np11A, idA);         p11B = vmulq_f64(np11B, idB);
        p12A = vmulq_f64(np12A, idA);         p12B = vmulq_f64(np12B, idB);
        p22A = vmulq_f64(np22A, idA);         p22B = vmulq_f64(np22B, idB);

        float64x2_t u1A  = vmulq_f64(tauA, szA), u1B  = vmulq_f64(tauB, szB);
        float64x2_t u2A  = vmulq_f64(tauA, svA), u2B  = vmulq_f64(tauB, svB);
        float64x2_t tvvA = vmulq_f64(tauA, vvA), tvvB = vmulq_f64(tauB, vvB);

        float64x2_t dcA = vfmaq_f64(vmulq_f64(p11A, u1A), p12A, u2A);
        float64x2_t dcB = vfmaq_f64(vmulq_f64(p11B, u1B), p12B, u2B);
        float64x2_t dxA = vfmaq_f64(vmulq_f64(p12A, u1A), p22A, u2A);
        float64x2_t dxB = vfmaq_f64(vmulq_f64(p12B, u1B), p22B, u2B);

        chiA = vaddq_f64(cpA, dcA);           chiB = vaddq_f64(cpB, dcB);
        xiA  = vaddq_f64(xpA, dxA);           xiB  = vaddq_f64(xpB, dxB);

        float64x2_t quadA = vfmsq_f64(vfmsq_f64(tvvA, u1A, dcA), u2A, dxA);
        float64x2_t quadB = vfmsq_f64(vfmsq_f64(tvvB, u1B, dcB), u2B, dxB);

        float64x2_t t2A    = vmulq_f64(tA, tA),   t2B    = vmulq_f64(tB, tB);
        float64x2_t t4A    = vmulq_f64(t2A, t2A), t4B    = vmulq_f64(t2B, t2B);
        float64x2_t t8A    = vmulq_f64(t4A, t4A), t8B    = vmulq_f64(t4B, t4B);
        float64x2_t two_tA = vaddq_f64(tA, tA),   two_tB = vaddq_f64(tB, tB);

        float64x2_t p01A = vfmaq_f64(vdupq_n_f64(3.33333333333333315e-01), t2A, vdupq_n_f64(2.00000000000004396e-01));
        float64x2_t p01B = vfmaq_f64(vdupq_n_f64(3.33333333333333315e-01), t2B, vdupq_n_f64(2.00000000000004396e-01));
        float64x2_t p23A = vfmaq_f64(vdupq_n_f64(1.42857142854005609e-01), t2A, vdupq_n_f64(1.11111111961110801e-01));
        float64x2_t p23B = vfmaq_f64(vdupq_n_f64(1.42857142854005609e-01), t2B, vdupq_n_f64(1.11111111961110801e-01));
        float64x2_t p45A = vfmaq_f64(vdupq_n_f64(9.09089779538095333e-02), t2A, vdupq_n_f64(7.69312108217418272e-02));
        float64x2_t p45B = vfmaq_f64(vdupq_n_f64(9.09089779538095333e-02), t2B, vdupq_n_f64(7.69312108217418272e-02));
        float64x2_t p67A = vfmaq_f64(vdupq_n_f64(6.63435614466663104e-02), t2A, vdupq_n_f64(6.54360851578949521e-02));
        float64x2_t p67B = vfmaq_f64(vdupq_n_f64(6.63435614466663104e-02), t2B, vdupq_n_f64(6.54360851578949521e-02));
        float64x2_t polyA = vfmaq_f64(vfmaq_f64(p01A, t4A, p23A), t8A, vfmaq_f64(p45A, t4A, p67A));
        float64x2_t polyB = vfmaq_f64(vfmaq_f64(p01B, t4B, p23B), t8B, vfmaq_f64(p45B, t4B, p67B));

        accA = vfmaq_f64(vaddq_f64(vaddq_f64(accA, quadA), two_tA), vmulq_f64(two_tA, t2A), polyA);
        accB = vfmaq_f64(vaddq_f64(vaddq_f64(accB, quadB), two_tB), vmulq_f64(two_tB, t2B), polyB);
    }
    float64x2_t vT = vdupq_n_f64((double)T);
    float64x2_t nhalf = vdupq_n_f64(-0.5);
    float64x2_t llA = vmulq_f64(nhalf, vfmaq_f64(accA, vT, c0A));
    float64x2_t llB = vmulq_f64(nhalf, vfmaq_f64(accB, vT, c0B));
    vst1q_f64(ll_out, llA);
    vst1q_f64(ll_out + 2, llB);
}
#endif

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static void u_to_theta(const double *u, double *th) {
    th[0] = exp_scalar(clamp_d(u[0], -5.0, 4.0));
    th[1] = exp_scalar(clamp_d(u[1], -6.0, 1.5));
    th[2] = clamp_d(u[2], -5.0, 5.0);
    th[3] = clamp_d(u[3], -2.0, 2.0);
    th[4] = exp_scalar(clamp_d(u[4], -6.0, 1.5));
    double e2 = exp_scalar(2.0 * clamp_d(u[5], -3.0, 3.0));
    th[5] = (e2 - 1.0) / (e2 + 1.0);
    th[6] = clamp_d(u[6], -2.0, 2.0);
    th[7] = exp_scalar(clamp_d(u[7], -9.0, 0.0));
}

static void theta_to_u(const double *th, double *u) {
    u[0] = ln_scalar(th[0]);
    u[1] = ln_scalar(th[1]);
    u[2] = th[2];
    u[3] = th[3];
    u[4] = ln_scalar(th[4]);
    double r = clamp_d(th[5], -0.995, 0.995);
    u[5] = 0.5 * ln_scalar((1.0 + r) / (1.0 - r));
    u[6] = th[6];
    u[7] = ln_scalar(th[7]);
}

/* Nelder-Mead maximization of exact Kalman log-likelihood (8 parameters)
 * Includes both function-spread AND simplex L-inf diameter convergence checks
 * and batched 4-point NEON initial simplex evaluation (matched with ARM64). */
static double nelder_mead_ss(const double *y_mat, uint32_t T, const double *mats,
                             const double *th_init, double *th_best,
                             int max_iters, double step_scale) {
    const int D = 8;
    const int NV = 9;
    double simp[9][8];
    double fval[9];
    double u0[8];
    theta_to_u(th_init, u0);

    const double step[8] = {0.20, 0.15, 0.15, 0.05, 0.15, 0.15, 0.05, 0.20};
    for (int j = 0; j < D; ++j) simp[0][j] = u0[j];
    for (int i = 1; i < NV; ++i) {
        for (int j = 0; j < D; ++j) simp[i][j] = u0[j];
        simp[i][i - 1] += step[i - 1] * step_scale;
    }
#ifdef USE_NEON
    {
        double th4[32], ll4[4];
        for (int batch = 0; batch < 3; ++batch) {
            int bstart = batch * 4;
            int cnt = (bstart + 4 <= NV) ? 4 : (NV - bstart);
            for (int k = 0; k < 4; ++k) {
                int idx = bstart + (k < cnt ? k : 0);
                u_to_theta(simp[idx], th4 + k * 8);
            }
            ss_kalman_ll_4pt_neon(y_mat, T, mats, th4, ll4);
            for (int k = 0; k < cnt; ++k) fval[bstart + k] = ll4[k];
        }
    }
#else
    for (int i = 0; i < NV; ++i) {
        double th[8];
        u_to_theta(simp[i], th);
        fval[i] = ss_kalman_ll_scalar(y_mat, T, mats, th, NULL, NULL, NULL, NULL, NULL);
    }
#endif

    for (int iter = 0; iter < max_iters; ++iter) {
        /* Sort indices descending by fval (maximizing log-likelihood) */
        int ord[9] = {0,1,2,3,4,5,6,7,8};
        for (int i = 0; i < NV; ++i) {
            for (int j = i + 1; j < NV; ++j) {
                if (fval[ord[j]] > fval[ord[i]]) {
                    int t = ord[i]; ord[i] = ord[j]; ord[j] = t;
                }
            }
        }
        int best = ord[0], sec_worst = ord[NV - 2], worst = ord[NV - 1];
        double f_spread = fval[best] - fval[worst];
        double u_diam = 0.0;
        for (int i = 1; i < NV; ++i) {
            int idx = ord[i];
            for (int j = 0; j < D; ++j) {
                double diff = fabs(simp[idx][j] - simp[best][j]);
                if (diff > u_diam) u_diam = diff;
            }
        }
        if (f_spread < 1e-8 && u_diam < 1e-5) break;

        double cen[8] = {0};
        for (int i = 0; i < NV - 1; ++i) {
            for (int j = 0; j < D; ++j) cen[j] += simp[ord[i]][j];
        }
        for (int j = 0; j < D; ++j) cen[j] /= (double)D;

        double xr[8], xe[8], xoc[8], xic[8];
        for (int j = 0; j < D; ++j) {
            double diff = cen[j] - simp[worst][j];
            xr[j]  = cen[j] + 1.0 * diff;
            xe[j]  = cen[j] + 2.0 * diff;
            xoc[j] = cen[j] + 0.5 * diff;
            xic[j] = cen[j] - 0.5 * diff;
        }
#ifdef USE_NEON
        double th4[32], ll4[4];
        u_to_theta(xr,  th4 + 0);
        u_to_theta(xe,  th4 + 8);
        u_to_theta(xoc, th4 + 16);
        u_to_theta(xic, th4 + 24);
        ss_kalman_ll_4pt_neon(y_mat, T, mats, th4, ll4);
        double fr = ll4[0], fe = ll4[1], foc = ll4[2], fic = ll4[3];
        if (fr > fval[best]) {
            if (fe > fr) {
                memcpy(simp[worst], xe, sizeof(xe)); fval[worst] = fe;
            } else {
                memcpy(simp[worst], xr, sizeof(xr)); fval[worst] = fr;
            }
        } else if (fr >= fval[sec_worst]) {
            memcpy(simp[worst], xr, sizeof(xr)); fval[worst] = fr;
        } else {
            int shrunk = 0;
            if (fr > fval[worst]) {
                if (foc >= fr) {
                    memcpy(simp[worst], xoc, sizeof(xoc)); fval[worst] = foc;
                } else shrunk = 1;
            } else {
                if (fic > fval[worst]) {
                    memcpy(simp[worst], xic, sizeof(xic)); fval[worst] = fic;
                } else shrunk = 1;
            }
            if (shrunk) {
                double sth[32], sll[4];
                for (int b = 0; b < 2; ++b) {
                    for (int k = 0; k < 4; ++k) {
                        int idx = ord[1 + b * 4 + k];
                        for (int j = 0; j < D; ++j)
                            simp[idx][j] = simp[best][j] + 0.5 * (simp[idx][j] - simp[best][j]);
                        u_to_theta(simp[idx], sth + k * 8);
                    }
                    ss_kalman_ll_4pt_neon(y_mat, T, mats, sth, sll);
                    for (int k = 0; k < 4; ++k) fval[ord[1 + b * 4 + k]] = sll[k];
                }
            }
        }
#else
        double th_tmp[8];
        u_to_theta(xr, th_tmp);
        double fr = ss_kalman_ll_scalar(y_mat, T, mats, th_tmp, NULL, NULL, NULL, NULL, NULL);
        if (fr > fval[best]) {
            u_to_theta(xe, th_tmp);
            double fe = ss_kalman_ll_scalar(y_mat, T, mats, th_tmp, NULL, NULL, NULL, NULL, NULL);
            if (fe > fr) {
                memcpy(simp[worst], xe, sizeof(xe)); fval[worst] = fe;
            } else {
                memcpy(simp[worst], xr, sizeof(xr)); fval[worst] = fr;
            }
        } else if (fr >= fval[sec_worst]) {
            memcpy(simp[worst], xr, sizeof(xr)); fval[worst] = fr;
        } else {
            int shrunk = 0;
            if (fr > fval[worst]) {
                u_to_theta(xoc, th_tmp);
                double foc = ss_kalman_ll_scalar(y_mat, T, mats, th_tmp, NULL, NULL, NULL, NULL, NULL);
                if (foc >= fr) {
                    memcpy(simp[worst], xoc, sizeof(xoc)); fval[worst] = foc;
                } else shrunk = 1;
            } else {
                u_to_theta(xic, th_tmp);
                double fic = ss_kalman_ll_scalar(y_mat, T, mats, th_tmp, NULL, NULL, NULL, NULL, NULL);
                if (fic > fval[worst]) {
                    memcpy(simp[worst], xic, sizeof(xic)); fval[worst] = fic;
                } else shrunk = 1;
            }
            if (shrunk) {
                for (int i = 1; i < NV; ++i) {
                    int idx = ord[i];
                    for (int j = 0; j < D; ++j)
                        simp[idx][j] = simp[best][j] + 0.5 * (simp[idx][j] - simp[best][j]);
                    u_to_theta(simp[idx], th_tmp);
                    fval[idx] = ss_kalman_ll_scalar(y_mat, T, mats, th_tmp, NULL, NULL, NULL, NULL, NULL);
                }
            }
        }
#endif
    }
    int best = 0;
    for (int i = 1; i < NV; ++i) if (fval[i] > fval[best]) best = i;
    u_to_theta(simp[best], th_best);
    return fval[best];
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

/* Touch one word per 4KB page (symmetrically matched with ARM64) */
static void pretouch_pages(uint8_t *buf, size_t map_sz) {
    volatile uint64_t *p = (volatile uint64_t *)buf;
    for (size_t off = 0; off < map_sz; off += 4096u) {
        p[off >> 3] = 0ULL;
    }
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_BAD_ARGC;

    /* 1. Open input with O_NONBLOCK (so FIFOs never hang), fstat64, validate regular file & size */
    int in_fd = open(argv[1], O_RDONLY | O_NONBLOCK);
    if (in_fd < 0) return EXIT_OPEN_IN;

    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) { close(in_fd); return EXIT_STAT_IN; }
    if (!S_ISREG(st_in.st_mode) || st_in.st_size < (off_t)sizeof(InHeader) ||
        (uint64_t)st_in.st_size > MAX_FILE_BYTES) {
        close(in_fd);
        return EXIT_STAT_IN;
    }
    size_t in_size = (size_t)st_in.st_size;

    /* 2. TOCTOU-free output aliasing guard: open WITHOUT O_TRUNC (and O_NONBLOCK), fstat, compare dev+ino */
    int out_fd = open(argv[2], O_WRONLY | O_CREAT | O_NONBLOCK, 0644);
    if (out_fd < 0) { close(in_fd); return EXIT_OPEN_OUT; }

    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        close(out_fd); close(in_fd); return EXIT_OPEN_OUT;
    }
    if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(out_fd); close(in_fd); return EXIT_ALIAS;
    }

    /* 3. Private MAP_PRIVATE|MAP_ANON input copy via read() loop */
    size_t map_in_sz = (in_size + 4095u) & ~4095u;
    uint8_t *in_buf = (uint8_t *)mmap(NULL, map_in_sz, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) { close(out_fd); close(in_fd); return EXIT_IO_READ; }

    size_t got = 0;
    while (got < in_size) {
        ssize_t r = read(in_fd, in_buf + got, in_size - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            munmap(in_buf, map_in_sz); close(out_fd); close(in_fd); return EXIT_IO_READ;
        }
        if (r == 0) {
            munmap(in_buf, map_in_sz); close(out_fd); close(in_fd); return EXIT_IO_READ;
        }
        got += (size_t)r;
    }
    /* Ensure file did not grow concurrently */
    uint8_t extra_b;
    if (read(in_fd, &extra_b, 1) != 0) {
        munmap(in_buf, map_in_sz); close(out_fd); close(in_fd); return EXIT_IO_READ;
    }
    close(in_fd);

    /* 4. Canonical Header & Dimension Validation (strict order: 20 -> 21 -> 22 -> 23) */
    InHeader hdr;
    memcpy(&hdr, in_buf, sizeof(InHeader));
    if (hdr.magic != IN_MAGIC || hdr.version != VERSION_1) {
        munmap(in_buf, map_in_sz); close(out_fd); return EXIT_BAD_HEADER;
    }
    if (hdr.mode == MODE_PROBE) {
        if (hdr.flags != 0u) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_BAD_HEADER;
        }
        /* Dims & exact file size -> 21 */
        if (hdr.n_obs < 1 || hdr.n_obs > 65536 || hdr.n_assets != 0 || hdr.n_boot != 0 ||
            hdr.block_len != 0 || hdr.n_ss_obs != 0 || hdr.n_maturities != 0 ||
            hdr.n_grid != 0 || hdr.n_opt_starts != 0 || hdr.rng_seed != 0) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_BAD_DIMS;
        }
        size_t exp_sz = sizeof(InHeader) + (size_t)hdr.n_obs * 16u;
        if (in_size != exp_sz) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_BAD_DIMS;
        }
        /* Finiteness sweep FIRST (offset 48 + all 2*n_obs doubles) -> 22 */
        uint64_t u48;
        memcpy(&u48, &hdr.ewma_lambda, 8);
        if ((u48 & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_NONFINITE_IN;
        }
        const double *ln_in  = (const double *)(in_buf + sizeof(InHeader));
        const double *exp_in = ln_in + hdr.n_obs;
        for (uint32_t i = 0; i < 2u * hdr.n_obs; ++i) {
            if (!is_finite_f64(ln_in[i])) {
                munmap(in_buf, map_in_sz); close(out_fd); return EXIT_NONFINITE_IN;
            }
        }
        /* Domain checks AFTER finiteness -> 23 */
        if (u48 != 0ULL) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_DOMAIN;
        }
        for (uint32_t i = 0; i < hdr.n_obs; ++i) {
            if (!(ln_in[i] > 0.0) || exp_in[i] < -745.1332191019412 || exp_in[i] > 709.782712893384) {
                munmap(in_buf, map_in_sz); close(out_fd); return EXIT_DOMAIN;
            }
        }

        size_t out_payload = (size_t)hdr.n_obs * 16u;
        size_t out_total = sizeof(OutHeader) + out_payload;
        size_t map_out_sz = (out_total + 4095u) & ~4095u;
        uint8_t *out_buf = (uint8_t *)mmap(NULL, map_out_sz, PROT_READ | PROT_WRITE,
                                           MAP_PRIVATE | MAP_ANON, -1, 0);
        if (out_buf == MAP_FAILED) { munmap(in_buf, map_in_sz); close(out_fd); return EXIT_IO_WRITE; }
        pretouch_pages(out_buf, map_out_sz);
        double *ln_out  = (double *)(out_buf + sizeof(OutHeader));
        double *exp_out = ln_out + hdr.n_obs;

        uint64_t t0 = read_cntvct();
        uint32_t i = 0;
#ifdef USE_NEON
        for (; i + 2 <= hdr.n_obs; i += 2) {
            vst1q_f64(ln_out + i,  ln_2d_neon(vld1q_f64(ln_in + i)));
            vst1q_f64(exp_out + i, exp_2d_neon(vld1q_f64(exp_in + i)));
        }
#endif
        for (; i < hdr.n_obs; ++i) {
            ln_out[i]  = ln_scalar(ln_in[i]);
            exp_out[i] = exp_scalar(exp_in[i]);
        }
        uint64_t t1 = read_cntvct();

        /* Post-compute output finiteness guard */
        for (uint32_t k = 0; k < 2u * hdr.n_obs; ++k) {
            if (!is_finite_f64(ln_out[k])) {
                munmap(out_buf, map_out_sz); munmap(in_buf, map_in_sz); close(out_fd);
                return EXIT_NONFINITE_OUT;
            }
        }
        OutHeader oh;
        memset(&oh, 0, sizeof(oh));
        oh.magic = OUT_MAGIC; oh.version = VERSION_1; oh.mode = MODE_PROBE;
        oh.status = 0; oh.elapsed_ticks = t1 - t0; oh.cntfrq_hz = read_cntfrq();
        oh.n_obs = hdr.n_obs; oh.payload_bytes = out_payload;
        memcpy(out_buf, &oh, sizeof(oh));

        if (ftruncate(out_fd, 0) != 0 || write_all(out_fd, out_buf, out_total) != 0) {
            munmap(out_buf, map_out_sz); munmap(in_buf, map_in_sz); close(out_fd);
            return EXIT_IO_WRITE;
        }
        munmap(out_buf, map_out_sz);
        munmap(in_buf, map_in_sz);
        if (close(out_fd) != 0) return EXIT_IO_CLOSE;
        return EXIT_OK;
    }

    if (hdr.mode != MODE_COMP || (hdr.flags != 0u && hdr.flags != FLAG_SEG_IDS)) {
        munmap(in_buf, map_in_sz); close(out_fd); return EXIT_BAD_HEADER;
    }

    /* MODE_COMP: 1) Dims & exact file size -> 21 */
    if (hdr.n_obs < 300 || hdr.n_obs > 16384 ||
        hdr.n_assets < 1 || hdr.n_assets > 8 ||
        hdr.n_boot < 16 || hdr.n_boot > 8192 || (hdr.n_boot & 7u) != 0 ||
        hdr.block_len < 1 || hdr.block_len > 64 ||
        hdr.n_ss_obs < 64 || hdr.n_ss_obs > 16384 ||
        hdr.n_maturities != 4 ||
        hdr.n_grid < 8 || hdr.n_grid > 16384 || (hdr.n_grid & 7u) != 0 ||
        hdr.n_opt_starts < 1 || hdr.n_opt_starts > 16 || hdr.n_opt_starts > hdr.n_grid) {
        munmap(in_buf, map_in_sz); close(out_fd); return EXIT_BAD_DIMS;
    }

    size_t n_seg_d = (hdr.flags == FLAG_SEG_IDS) ? (size_t)hdr.n_obs : 0u;
    size_t n_in_doubles = (size_t)hdr.n_obs * (1u + hdr.n_assets) + 4u
                        + (size_t)hdr.n_ss_obs * 4u + (size_t)hdr.n_grid * 8u
                        + n_seg_d;
    size_t exp_in_sz = sizeof(InHeader) + n_in_doubles * 8u;
    if (in_size != exp_in_sz) {
        munmap(in_buf, map_in_sz); close(out_fd); return EXIT_BAD_DIMS;
    }

    /* MODE_COMP: 2) Finiteness sweep (ewma_lambda + all payload doubles) -> 22 */
    if (!is_finite_f64(hdr.ewma_lambda)) {
        munmap(in_buf, map_in_sz); close(out_fd); return EXIT_NONFINITE_IN;
    }
    const double *in_d = (const double *)(in_buf + sizeof(InHeader));
    for (size_t i = 0; i < n_in_doubles; ++i) {
        if (!is_finite_f64(in_d[i])) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_NONFINITE_IN;
        }
    }

    /* MODE_COMP: 3) Domain checks -> 23 */
    if (!(hdr.ewma_lambda > 0.5 && hdr.ewma_lambda < 0.999) || hdr.rng_seed == 0) {
        munmap(in_buf, map_in_sz); close(out_fd); return EXIT_DOMAIN;
    }

    const double *fut_p   = in_d;
    const double *spot_p  = fut_p + hdr.n_obs;
    const double *ss_mats = spot_p + (size_t)hdr.n_assets * hdr.n_obs;
    const double *ss_fut  = ss_mats + 4;
    const double *ss_grid = ss_fut + (size_t)hdr.n_ss_obs * 4;
    const double *seg_ids = (hdr.flags == FLAG_SEG_IDS) ? (ss_grid + (size_t)hdr.n_grid * 8) : NULL;

    size_t n_prices = (size_t)hdr.n_obs * (1u + hdr.n_assets) + 4u + (size_t)hdr.n_ss_obs * 4u;
    for (size_t i = 0; i < n_prices; ++i) {
        if (!(in_d[i] > 0.0)) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_DOMAIN;
        }
    }
    for (uint32_t g = 0; g < hdr.n_grid; ++g) {
        const double *th = ss_grid + (size_t)g * 8;
        if (!(th[0] > 0.0 && th[1] > 0.0 && th[4] > 0.0 && th[7] > 0.0 &&
              th[5] > -0.999 && th[5] < 0.999)) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_DOMAIN;
        }
    }
    if (seg_ids) {
        for (uint32_t i = 1; i < hdr.n_obs; ++i) {
            if (seg_ids[i] < seg_ids[i - 1]) {
                munmap(in_buf, map_in_sz); close(out_fd); return EXIT_DOMAIN;
            }
        }
        /* Verify enough valid non-gap returns exist at max horizon h=21 for W=252 + OOS */
        uint32_t nv21 = 0;
        for (uint32_t i = 0; i + 21u < hdr.n_obs; ++i) {
            if (seg_ids[i + 21u] == seg_ids[i]) nv21++;
        }
        if (nv21 < 274u) {
            munmap(in_buf, map_in_sz); close(out_fd); return EXIT_DOMAIN;
        }
    }

    /* Output allocation + symmetric page pre-touch */
    size_t n_ch_out   = (size_t)hdr.n_assets * 3u * CH_REC_DOUBLES;
    size_t n_ss_sum   = SS_SUM_DOUBLES;
    size_t n_ss_gll   = (size_t)hdr.n_grid;
    size_t n_ss_state = (size_t)hdr.n_ss_obs * 2u;
    size_t n_ewma_p   = (size_t)hdr.n_assets * hdr.n_obs;
    size_t n_out_d    = n_ch_out + n_ss_sum + n_ss_gll + n_ss_state + n_ewma_p;
    size_t out_payload = n_out_d * 8u;
    size_t out_total  = sizeof(OutHeader) + out_payload;
    size_t map_out_sz = (out_total + 4095u) & ~4095u;

    uint8_t *out_buf = (uint8_t *)mmap(NULL, map_out_sz, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) { munmap(in_buf, map_in_sz); close(out_fd); return EXIT_IO_WRITE; }
    pretouch_pages(out_buf, map_out_sz);

    /* Exact scratch workspace allocation (fixes Astra C#3 overrun for large B, small N!) */
    size_t sort_len   = hdr.n_obs > hdr.n_boot ? (size_t)hdr.n_obs : (size_t)hdr.n_boot;
    uint32_t max_blocks = (hdr.n_obs + hdr.block_len - 1u) / hdr.block_len;
    size_t work_doubles = (size_t)hdr.n_obs * 5u                 /* log_f, log_s, r_unh, r_ols, r_ewma */
                        + (size_t)(hdr.n_obs + 128u) * 2u        /* ds_wrap, df_wrap */
                        + sort_len                               /* sort_sc */
                        + (size_t)hdr.n_boot * 2u                /* boot_b, boot_h */
                        + (size_t)hdr.n_ss_obs * 4u;             /* y_mat */
    size_t work_bytes = work_doubles * 8u
                      + (size_t)hdr.n_obs * 8u                   /* orig_i (u64[n_obs]) */
                      + (size_t)hdr.n_boot * (size_t)max_blocks * 4u /* b_starts */
                      + 4096u;
    size_t map_work_sz = (work_bytes + 4095u) & ~4095u;
    uint8_t *work = (uint8_t *)mmap(NULL, map_work_sz, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANON, -1, 0);
    if (work == MAP_FAILED) {
        munmap(out_buf, map_out_sz); munmap(in_buf, map_in_sz); close(out_fd); return EXIT_IO_WRITE;
    }
    pretouch_pages(work, map_work_sz);

    /* Partition work pointers */
    double *wp = (double *)work;
    double *log_f   = wp; wp += hdr.n_obs;
    double *log_s   = wp; wp += hdr.n_obs;
    double *ds_wrap = wp; wp += (hdr.n_obs + 128u);
    double *df_wrap = wp; wp += (hdr.n_obs + 128u);
    double *r_unh   = wp; wp += hdr.n_obs;
    double *r_ols   = wp; wp += hdr.n_obs;
    double *r_ewma  = wp; wp += hdr.n_obs;
    double *sort_sc = wp; wp += sort_len;
    double *boot_b  = wp; wp += hdr.n_boot;
    double *boot_h  = wp; wp += hdr.n_boot;
    double *y_mat   = wp; wp += (size_t)hdr.n_ss_obs * 4u;
    uint64_t *orig_i = (uint64_t *)wp; wp += hdr.n_obs;
    uint32_t *b_starts = (uint32_t *)wp;

    double *ch_out    = (double *)(out_buf + sizeof(OutHeader));
    double *ss_sum    = ch_out + n_ch_out;
    double *ss_gll    = ss_sum + n_ss_sum;
    double *chi_filt  = ss_gll + n_ss_gll;
    double *xi_filt   = chi_filt + hdr.n_ss_obs;
    double *ewma_path = xi_filt + hdr.n_ss_obs;

    /* ==================== TIMED COMPUTE REGION ==================== */
    uint64_t t0 = read_cntvct();

    /* Step A: Log futures prices */
    uint32_t ti = 0;
#ifdef USE_NEON
    for (; ti + 2 <= hdr.n_obs; ti += 2)
        vst1q_f64(log_f + ti, ln_2d_neon(vld1q_f64(fut_p + ti)));
#endif
    for (; ti < hdr.n_obs; ++ti) log_f[ti] = ln_scalar(fut_p[ti]);

    const uint32_t horizons[3] = {1u, 5u, 21u};
    uint64_t rng_state = hdr.rng_seed;

    /* Step B: Cross-hedging across assets and horizons */
    for (uint32_t a = 0; a < hdr.n_assets; ++a) {
        const double *sp = spot_p + (size_t)a * hdr.n_obs;
        uint32_t j = 0;
#ifdef USE_NEON
        for (; j + 2 <= hdr.n_obs; j += 2)
            vst1q_f64(log_s + j, ln_2d_neon(vld1q_f64(sp + j)));
#endif
        for (; j < hdr.n_obs; ++j) log_s[j] = ln_scalar(sp[j]);

        /* Full-sample cointegrating level regression s_t = alpha + gamma * f_t */
        double lf_s = 0, ls_s = 0, lff_s = 0, lfs_s = 0;
        for (uint32_t i = 0; i < hdr.n_obs; ++i) {
            double f = log_f[i], s = log_s[i];
            lf_s += f; ls_s += s; lff_s += f*f; lfs_s += f*s;
        }
        double mf_all = lf_s / hdr.n_obs, ms_all = ls_s / hdr.n_obs;
        double ecm_gamma = (lfs_s - hdr.n_obs * mf_all * ms_all) / (lff_s - hdr.n_obs * mf_all * mf_all);
        double ecm_alpha = ms_all - ecm_gamma * mf_all;

        for (uint32_t hi = 0; hi < 3; ++hi) {
            uint32_t h = horizons[hi];
            uint32_t n_raw = hdr.n_obs - h;
            uint32_t n_ret = 0;
            for (uint32_t i = 0; i < n_raw; ++i) {
                if (seg_ids && seg_ids[i + h] != seg_ids[i]) continue;
                ds_wrap[n_ret] = log_s[i + h] - log_s[i];
                df_wrap[n_ret] = log_f[i + h] - log_f[i];
                orig_i[n_ret]  = (uint64_t)i;
                n_ret++;
            }
            for (uint32_t i = 0; i < hdr.block_len; ++i) {
                ds_wrap[n_ret + i] = ds_wrap[i % n_ret];
                df_wrap[n_ret + i] = df_wrap[i % n_ret];
            }

            /* Strict causal warm-up & non-overlapping train/OOS split */
            const uint32_t W = 252u;
            uint32_t warm_idx = W;
            uint64_t min_init_day = orig_i[W - 1u] + (uint64_t)h;
            while (warm_idx < n_ret && orig_i[warm_idx] < min_init_day) {
                warm_idx++;
            }
            uint32_t split = (n_ret * 6u) / 10u;
            uint32_t oos_start = split > warm_idx ? split : warm_idx;
            uint32_t n_oos = n_ret - oos_start;
            uint64_t oos_init_day = orig_i[oos_start];

            /* Training returns strictly satisfy orig_i[j] + h <= oos_init_day (ZERO overlap!) */
            uint32_t n_train = 0;
            while (n_train < oos_start && orig_i[n_train] + (uint64_t)h <= oos_init_day) {
                n_train++;
            }

            /* Training cointegrating level regression strictly on t < oos_init_day */
            uint32_t split_lvl = (uint32_t)oos_init_day;
            double lf_t = 0, ls_t = 0, lff_t = 0, lfs_t = 0;
            for (uint32_t i = 0; i < split_lvl; ++i) {
                double f = log_f[i], s = log_s[i];
                lf_t += f; ls_t += s; lff_t += f*f; lfs_t += f*s;
            }
            double mf_tr = lf_t / split_lvl, ms_tr = ls_t / split_lvl;
            double gam_tr = (lfs_t - split_lvl * mf_tr * ms_tr) / (lff_t - split_lvl * mf_tr * mf_tr);
            double alp_tr = ms_tr - gam_tr * mf_tr;

            /* 1. OLS full & non-overlapping train */
            double sum_s = 0, sum_f = 0, sum_ss = 0, sum_ff = 0, sum_sf = 0;
            double tr_s = 0, tr_f = 0, tr_ff = 0, tr_sf = 0;
            for (uint32_t i = 0; i < n_ret; ++i) {
                double ds = ds_wrap[i], df = df_wrap[i];
                sum_s += ds; sum_f += df; sum_ss += ds*ds; sum_ff += df*df; sum_sf += ds*df;
                if (i < n_train) { tr_s += ds; tr_f += df; tr_ff += df*df; tr_sf += ds*df; }
            }
            double ms = sum_s / n_ret, mf = sum_f / n_ret;
            double vss = sum_ss / n_ret - ms*ms;
            double vff = sum_ff / n_ret - mf*mf;
            double vsf = sum_sf / n_ret - ms*mf;
            double beta_ols = vsf / vff;
            double he_ols_is = (vsf * vsf) / (vss * vff);

            double mtr_s = tr_s / n_train, mtr_f = tr_f / n_train;
            double beta_ols_tr = (tr_sf / n_train - mtr_s * mtr_f) / (tr_ff / n_train - mtr_f * mtr_f);

            /* 2. ECM (full & non-overlapping train): ds_t = c + beta_ecm*df_t + delta*z_{orig_i[t]} */
            double mz = 0, s_ff = 0, s_zz = 0, s_fz = 0, s_fs = 0, s_zs = 0;
            double mz_t = 0, t_ff = 0, t_zz = 0, t_fz = 0, t_fs = 0, t_zs = 0;
            for (uint32_t i = 0; i < n_ret; ++i) {
                uint64_t oi_t = orig_i[i];
                double z = log_s[oi_t] - ecm_alpha - ecm_gamma * log_f[oi_t];
                mz += z;
                if (i < n_train) {
                    double zt = log_s[oi_t] - alp_tr - gam_tr * log_f[oi_t];
                    mz_t += zt;
                }
            }
            mz /= n_ret; mz_t /= n_train;
            for (uint32_t i = 0; i < n_ret; ++i) {
                uint64_t oi_t = orig_i[i];
                double dfc = df_wrap[i] - mf;
                double dsc = ds_wrap[i] - ms;
                double zc  = (log_s[oi_t] - ecm_alpha - ecm_gamma * log_f[oi_t]) - mz;
                s_ff += dfc*dfc; s_zz += zc*zc; s_fz += dfc*zc;
                s_fs += dfc*dsc; s_zs += zc*dsc;
                if (i < n_train) {
                    double dft = df_wrap[i] - mtr_f;
                    double dst = ds_wrap[i] - mtr_s;
                    double zct = (log_s[oi_t] - alp_tr - gam_tr * log_f[oi_t]) - mz_t;
                    t_ff += dft*dft; t_zz += zct*zct; t_fz += dft*zct;
                    t_fs += dft*dst; t_zs += zct*dst;
                }
            }
            double det_e = s_ff * s_zz - s_fz * s_fz;
            double beta_ecm = (s_zz * s_fs - s_fz * s_zs) / det_e;
            double ecm_delta = (s_ff * s_zs - s_fz * s_fs) / det_e;
            double sse_ecm = 0.0;
            for (uint32_t i = 0; i < n_ret; ++i) {
                uint64_t oi_t = orig_i[i];
                double zc = (log_s[oi_t] - ecm_alpha - ecm_gamma * log_f[oi_t]) - mz;
                double res = (ds_wrap[i] - ms) - beta_ecm * (df_wrap[i] - mf) - ecm_delta * zc;
                sse_ecm += res * res;
            }
            double he_ecm_is = 1.0 - (sse_ecm / n_ret) / vss;

            double det_et = t_ff * t_zz - t_fz * t_fz;
            double beta_ecm_tr = (t_zz * t_fs - t_fz * t_zs) / det_et;

            /* 3. Causal OOS evaluation: Unhedged, OLS, ECM, Rolling-252d, RiskMetrics EWMA
             * Strictly zero look-ahead: at initiation day orig_i[v], ONLY returns u with
             * orig_i[u] + h <= orig_i[v] have been observed (h-1 step lag on contiguous data). */
            double w_s = 0, w_f = 0, w_ff = 0, w_sf = 0;
            for (uint32_t i = 0; i < W; ++i) {
                double ds = ds_wrap[i], df = df_wrap[i];
                w_s += ds; w_f += df; w_ff += df*df; w_sf += ds*df;
            }
            double sig_ff = w_ff / W - (w_f / W) * (w_f / W);
            double sig_sf = w_sf / W - (w_s / W) * (w_f / W);
            if (sig_ff < 1e-12) sig_ff = 1e-12;
            double lam = hdr.ewma_lambda;
            double oml = 1.0 - lam;

            double sum_u = 0, sum_u2 = 0;
            double sum_o = 0, sum_o2 = 0;
            double sum_ec = 0, sum_ec2 = 0;
            double sum_rl = 0, sum_rl2 = 0;
            double sum_ew = 0, sum_ew2 = 0;
            double br_sum = 0, br_sum2 = 0;
            double be_sum = 0, be_sum2 = 0, be_last = 0;

            if (hi == 0) {
                double b0 = sig_sf / sig_ff;
                for (uint32_t i = 0; i < hdr.n_obs; ++i)
                    ewma_path[(size_t)a * hdr.n_obs + i] = b0;
            }

            uint32_t upd = W;
            for (uint32_t v = warm_idx; v < n_ret; ++v) {
                uint64_t cur_day = orig_i[v];
                /* Incorporate only returns that completed on or before initiation day cur_day */
                while (upd < v && orig_i[upd] + (uint64_t)h <= cur_day) {
                    double ds_new = ds_wrap[upd], df_new = df_wrap[upd];
                    double ds_old = ds_wrap[upd - W], df_old = df_wrap[upd - W];
                    w_s  += ds_new - ds_old;
                    w_f  += df_new - df_old;
                    w_ff += df_new * df_new - df_old * df_old;
                    w_sf += ds_new * df_new - ds_old * df_old;
                    sig_ff = lam * sig_ff + oml * (df_new * df_new);
                    sig_sf = lam * sig_sf + oml * (ds_new * df_new);
                    if (sig_ff < 1e-12) sig_ff = 1e-12;
                    upd++;
                }

                double b_roll = (w_sf / W - (w_s / W) * (w_f / W)) / (w_ff / W - (w_f / W) * (w_f / W));
                double b_ewma = sig_sf / sig_ff;
                if (hi == 0) ewma_path[(size_t)a * hdr.n_obs + cur_day] = b_ewma;

                if (v >= oos_start) {
                    uint32_t oi = v - oos_start;
                    double ds = ds_wrap[v], df = df_wrap[v];
                    double ro  = ds - beta_ols_tr * df;
                    double rec = ds - beta_ecm_tr * df;
                    double rrl = ds - b_roll * df;
                    double rew = ds - b_ewma * df;
                    r_unh[oi]  = ds;
                    r_ols[oi]  = ro;
                    r_ewma[oi] = rew;
                    sum_u  += ds;  sum_u2  += ds*ds;
                    sum_o  += ro;  sum_o2  += ro*ro;
                    sum_ec += rec; sum_ec2 += rec*rec;
                    sum_rl += rrl; sum_rl2 += rrl*rrl;
                    sum_ew += rew; sum_ew2 += rew*rew;
                    br_sum += b_roll; br_sum2 += b_roll * b_roll;
                    be_sum += b_ewma; be_sum2 += b_ewma * b_ewma;
                    be_last = b_ewma;
                }
            }
            if (hi == 0) {
                ewma_path[(size_t)a * hdr.n_obs + (hdr.n_obs - 1u)] = be_last;
            }

            double var_u  = sum_u2 / n_oos  - (sum_u / n_oos) * (sum_u / n_oos);
            double var_o  = sum_o2 / n_oos  - (sum_o / n_oos) * (sum_o / n_oos);
            double var_ec = sum_ec2 / n_oos - (sum_ec / n_oos) * (sum_ec / n_oos);
            double var_rl = sum_rl2 / n_oos - (sum_rl / n_oos) * (sum_rl / n_oos);
            double var_ew = sum_ew2 / n_oos - (sum_ew / n_oos) * (sum_ew / n_oos);

            double he_ols_oos  = 1.0 - var_o / var_u;
            double he_ecm_oos  = 1.0 - var_ec / var_u;
            double he_roll_oos = 1.0 - var_rl / var_u;
            double he_ewma_oos = 1.0 - var_ew / var_u;

            double br_mean = br_sum / n_oos;
            double br_var  = br_sum2 / n_oos - br_mean * br_mean;
            double br_std  = sqrt(br_var > 0.0 ? br_var : 0.0);
            double be_mean = be_sum / n_oos;
            double be_var  = be_sum2 / n_oos - be_mean * be_mean;
            double be_std  = sqrt(be_var > 0.0 ? be_var : 0.0);

            /* 4. VaR & ES (Historical + Cornish-Fisher) on populated OOS returns only */
            double vu95, eu95, vu99, eu99, vucf95, vucf99;
            double vh95, eh95, vh99, eh99, vhcf95, vhcf99;
            double vo95, eo95, vo99_d, eo99_d, vocf95_d, vocf99_d;
            compute_risk_metrics(r_unh, n_oos, sort_sc, &vu95, &eu95, &vu99, &eu99, &vucf95, &vucf99);
            compute_risk_metrics(r_ewma, n_oos, sort_sc, &vh95, &eh95, &vh99, &eh99, &vhcf95, &vhcf99);
            compute_risk_metrics(r_ols, n_oos, sort_sc, &vo95, &eo95, &vo99_d, &eo99_d, &vocf95_d, &vocf99_d);

            /* 5. Circular Block Bootstrap (B replications, branchless umulh Barrett remainder) */
            uint32_t n_blocks = (n_ret + hdr.block_len - 1u) / hdr.block_len;
            uint64_t q0 = (~0ULL) / (uint64_t)n_ret;
            size_t total_starts = (size_t)hdr.n_boot * (size_t)n_blocks;
            for (size_t s_idx = 0; s_idx < total_starts; ++s_idx) {
                b_starts[s_idx] = barrett_rem_u64(xorshift64star(&rng_state), (uint64_t)n_ret, q0);
            }
            run_block_bootstrap(ds_wrap, df_wrap, n_ret, hdr.n_boot, hdr.block_len,
                                b_starts, n_blocks, boot_b, boot_h);

            double bb_sum = 0, bb_sum2 = 0;
            for (uint32_t b = 0; b < hdr.n_boot; ++b) {
                bb_sum += boot_b[b]; bb_sum2 += boot_b[b] * boot_b[b];
            }
            double bb_m = bb_sum / hdr.n_boot;
            double bb_v = bb_sum2 / hdr.n_boot - bb_m * bb_m;
            double boot_beta_se = sqrt(bb_v > 0.0 ? bb_v : 0.0);

            heapsort_f64(boot_b, hdr.n_boot);
            heapsort_f64(boot_h, hdr.n_boot);
            uint32_t ilo = (uint32_t)(0.025 * hdr.n_boot);
            uint32_t ihi = (uint32_t)(0.975 * hdr.n_boot);
            if (ihi >= hdr.n_boot) ihi = hdr.n_boot - 1u;

            double *rec = ch_out + ((size_t)a * 3u + hi) * CH_REC_DOUBLES;
            rec[0]  = beta_ols;     rec[1]  = he_ols_is;
            rec[2]  = beta_ols_tr;  rec[3]  = he_ols_oos;
            rec[4]  = ecm_alpha;    rec[5]  = ecm_gamma;
            rec[6]  = beta_ecm;     rec[7]  = ecm_delta;
            rec[8]  = he_ecm_is;    rec[9]  = he_ecm_oos;
            rec[10] = he_roll_oos;  rec[11] = br_mean;     rec[12] = br_std;
            rec[13] = he_ewma_oos;  rec[14] = be_mean;     rec[15] = be_std; rec[16] = be_last;
            rec[17] = vu95; rec[18] = eu95; rec[19] = vu99; rec[20] = eu99;
            rec[21] = vh95; rec[22] = eh95; rec[23] = vh99; rec[24] = eh99;
            rec[25] = vucf95; rec[26] = vhcf95; rec[27] = vucf99; rec[28] = vhcf99;
            rec[29] = boot_b[ilo]; rec[30] = boot_b[ihi];
            rec[31] = boot_h[ilo]; rec[32] = boot_h[ihi];
            rec[33] = boot_beta_se;
            rec[34] = vo95; rec[35] = eo95;
        }
    }

    /* Step C: Schwartz-Smith (2000) log futures matrix */
    uint32_t n_ssf = hdr.n_ss_obs * 4u;
    uint32_t si = 0;
#ifdef USE_NEON
    for (; si + 2 <= n_ssf; si += 2)
        vst1q_f64(y_mat + si, ln_2d_neon(vld1q_f64(ss_fut + si)));
#endif
    for (; si < n_ssf; ++si) y_mat[si] = ln_scalar(ss_fut[si]);

    /* Step D: Profile-likelihood grid sweep (n_grid points, 4-pt NEON in SIMD) */
#ifdef USE_NEON
    for (uint32_t g = 0; g < hdr.n_grid; g += 4) {
        ss_kalman_ll_4pt_neon(y_mat, hdr.n_ss_obs, ss_mats,
                              ss_grid + (size_t)g * 8u, ss_gll + g);
    }
#else
    for (uint32_t g = 0; g < hdr.n_grid; ++g) {
        ss_gll[g] = ss_kalman_ll_scalar(y_mat, hdr.n_ss_obs, ss_mats,
                                        ss_grid + (size_t)g * 8u,
                                        NULL, NULL, NULL, NULL, NULL);
    }
#endif

    /* Select top n_opt_starts distinct grid indices */
    uint32_t top_idx[16];
    for (uint32_t s = 0; s < hdr.n_opt_starts; ++s) {
        uint32_t best_g = 0;
        double best_ll = -1e300;
        for (uint32_t g = 0; g < hdr.n_grid; ++g) {
            int used = 0;
            for (uint32_t p = 0; p < s; ++p) if (top_idx[p] == g) { used = 1; break; }
            if (!used && ss_gll[g] > best_ll) { best_ll = ss_gll[g]; best_g = g; }
        }
        top_idx[s] = best_g;
    }
    double ll_grid_best = ss_gll[top_idx[0]];

    /* Step E: Multi-start Nelder-Mead MLE + Adaptive Multi-Restart Polishing */
    double best_mle_ll = -1e300;
    double best_th[8];
    memcpy(best_th, ss_grid + (size_t)top_idx[0] * 8u, 64);

    for (uint32_t s = 0; s < hdr.n_opt_starts; ++s) {
        double cand_th[8];
        double cand_ll = nelder_mead_ss(y_mat, hdr.n_ss_obs, ss_mats,
                                        ss_grid + (size_t)top_idx[s] * 8u,
                                        cand_th, 160, 1.0);
        if (cand_ll > best_mle_ll) {
            best_mle_ll = cand_ll;
            memcpy(best_th, cand_th, 64);
        }
    }
    /* Iterative multi-restart convergence polishing on the winning trajectory */
    {
        double scale = 0.8;
        for (int r = 0; r < 10; ++r) {
            double prev_ll = best_mle_ll;
            double cand_th[8];
            double cand_ll = nelder_mead_ss(y_mat, hdr.n_ss_obs, ss_mats,
                                            best_th, cand_th, 200, scale);
            if (cand_ll > best_mle_ll) {
                best_mle_ll = cand_ll;
                memcpy(best_th, cand_th, 64);
            }
            double gain = best_mle_ll - prev_ll;
            if (gain < 1e-6 && scale <= 0.1) break;
            if (gain < 0.05) scale *= 0.5;
        }
    }

    /* Step F: Final filtered state path & curve RMSE at MLE */
    double rmse_log[4], rmse_usd[4];
    double ll_final = ss_kalman_ll_scalar(y_mat, hdr.n_ss_obs, ss_mats, best_th,
                                          chi_filt, xi_filt, rmse_log, rmse_usd, ss_fut);

    for (int j = 0; j < 8; ++j) ss_sum[j] = best_th[j];
    ss_sum[8]  = ll_final;
    ss_sum[9]  = ll_grid_best;
    ss_sum[10] = 0.69314718055994530942 / best_th[0];
    ss_sum[11] = 252.0 * ss_sum[10];
    ss_sum[12] = best_th[1] / sqrt(2.0 * best_th[0]);
    ss_sum[13] = -2.0 * ll_final + 16.0;
    ss_sum[14] = -2.0 * ll_final + 8.0 * ln_scalar((double)(hdr.n_ss_obs * 4u));
    double mse_all = 0.0;
    for (int m = 0; m < 4; ++m) {
        ss_sum[15 + m] = rmse_log[m];
        ss_sum[19 + m] = rmse_usd[m];
        mse_all += rmse_log[m] * rmse_log[m];
    }
    ss_sum[23] = sqrt(0.25 * mse_all);

    uint64_t t1 = read_cntvct();
    /* ==================== END TIMED REGION ==================== */

    /* Post-compute output finiteness guard on EVERY output scalar/array element */
    const double *out_all = (const double *)(out_buf + sizeof(OutHeader));
    for (size_t i = 0; i < n_out_d; ++i) {
        if (!is_finite_f64(out_all[i])) {
            munmap(work, map_work_sz); munmap(out_buf, map_out_sz);
            munmap(in_buf, map_in_sz); close(out_fd);
            return EXIT_NONFINITE_OUT;
        }
    }

    OutHeader oh;
    memset(&oh, 0, sizeof(oh));
    oh.magic = OUT_MAGIC;
    oh.version = VERSION_1;
    oh.mode = MODE_COMP;
    oh.status = 0;
    oh.elapsed_ticks = t1 - t0;
    oh.cntfrq_hz = read_cntfrq();
    oh.n_obs = hdr.n_obs;
    oh.n_assets = hdr.n_assets;
    oh.n_ss_obs = hdr.n_ss_obs;
    oh.n_grid = hdr.n_grid;
    oh.payload_bytes = out_payload;
    memcpy(out_buf, &oh, sizeof(oh));

    if (ftruncate(out_fd, 0) != 0 || write_all(out_fd, out_buf, out_total) != 0) {
        munmap(work, map_work_sz); munmap(out_buf, map_out_sz);
        munmap(in_buf, map_in_sz); close(out_fd);
        return EXIT_IO_WRITE;
    }

    munmap(work, map_work_sz);
    munmap(out_buf, map_out_sz);
    munmap(in_buf, map_in_sz);
    if (close(out_fd) != 0) return EXIT_IO_CLOSE;
    return EXIT_OK;
}
