#include "tv_internal.h"

#if defined(__x86_64__) || defined(_M_X64)
  #if defined(__AVX2__)
    #include <immintrin.h>
    #define TV_USE_AVX2 1
  #endif
#elif defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define TV_USE_NEON 1
  #if defined(__ARM_FEATURE_DOTPROD)
    #define TV_USE_DOTPROD 1
  #endif
#elif defined(__wasm_simd128__)
  #include <wasm_simd128.h>
  #define TV_USE_WASM_SIMD 1
#endif

const char *tinyvoice_backend_name(void) {
#if defined(TV_USE_DOTPROD)
    return "arm64-neon-dotprod";
#elif defined(TV_USE_NEON)
    return "arm64-neon";
#elif defined(TV_USE_AVX2)
  #if defined(__AVXVNNI__)
    return "x86_64-avx2-vnni";
  #else
    return "x86_64-avx2-fma";
  #endif
#elif defined(TV_USE_WASM_SIMD)
    return "wasm-simd128";
#else
    return "scalar-c11";
#endif
}

void tv_linear_free(tv_linear *l) {
    if (!l) return;
    free(l->q);
    free(l->s);
    free(l->s16);
    free(l->f32);
    free(l->bias);
    memset(l, 0, sizeof(*l));
}

/* ---------- Fast SIMD exp / softplus / swoosh ---------- */
#if defined(TV_USE_AVX2)
static inline __m256 tv_exp_avx2(__m256 x) {
    /* Cody-Waite range reduction + degree-5 minimax polynomial for 2^f */
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 c0 = _mm256_set1_ps(1.0f);
    const __m256 c1 = _mm256_set1_ps(1.0f);
    const __m256 c2 = _mm256_set1_ps(0.5f);
    const __m256 c3 = _mm256_set1_ps(0.16666667f);
    const __m256 c4 = _mm256_set1_ps(0.041666668f);
    const __m256 c5 = _mm256_set1_ps(0.008333334f);
    x = _mm256_max_ps(_mm256_set1_ps(-87.3f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));
    __m256 p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c0);
    __m256i n = _mm256_cvtps_epi32(fx);
    n = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(n));
}

/* Fast log(1 + t) for t in [0, 1]: degree-5 minimax polynomial (< 2e-5 err) */
static inline __m256 tv_log1p_01_avx2(__m256 t) {
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.11600f), t, _mm256_set1_ps(-0.27380f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.35470f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.50320f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.00010f));
    return _mm256_mul_ps(p, t);
}
#elif defined(TV_USE_NEON)
static inline float32x4_t tv_exp_neon(float32x4_t x) {
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    x = vmaxq_f32(vdupq_n_f32(-87.3f), vminq_f32(vdupq_n_f32(88.0f), x));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.041666668f), vdupq_n_f32(0.008333334f), r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(n));
}

static inline float32x4_t tv_log1p_01_neon(float32x4_t t) {
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-0.27380f), vdupq_n_f32(0.11600f), t);
    p = vfmaq_f32(vdupq_n_f32(0.35470f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.50320f), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.00010f), p, t);
    return vmulq_f32(p, t);
}
#endif

/* ---------- Activation quantization per group=64 ---------- */
static void quant_act_group64(const float *x, int cols, int k_pad,
                              int8_t *xq, float *xs, int32_t *xsum) {
    int ng = k_pad / 64;
    for (int g = 0; g < ng; g++) {
        int off = g * 64;
        int end = off + 64 <= cols ? off + 64 : cols;
        float mx = 0.0f;
#if defined(TV_USE_AVX2)
        if (end - off == 64) {
            __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            __m256 vm0 = _mm256_and_ps(_mm256_loadu_ps(x + off + 0), abs_mask);
            __m256 vm1 = _mm256_and_ps(_mm256_loadu_ps(x + off + 8), abs_mask);
            __m256 vm2 = _mm256_and_ps(_mm256_loadu_ps(x + off + 16), abs_mask);
            __m256 vm3 = _mm256_and_ps(_mm256_loadu_ps(x + off + 24), abs_mask);
            vm0 = _mm256_max_ps(vm0, _mm256_and_ps(_mm256_loadu_ps(x + off + 32), abs_mask));
            vm1 = _mm256_max_ps(vm1, _mm256_and_ps(_mm256_loadu_ps(x + off + 40), abs_mask));
            vm2 = _mm256_max_ps(vm2, _mm256_and_ps(_mm256_loadu_ps(x + off + 48), abs_mask));
            vm3 = _mm256_max_ps(vm3, _mm256_and_ps(_mm256_loadu_ps(x + off + 56), abs_mask));
            __m256 vm = _mm256_max_ps(_mm256_max_ps(vm0, vm1), _mm256_max_ps(vm2, vm3));
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
            m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(2, 3, 0, 1)));
            m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(1, 0, 3, 2)));
            mx = _mm_cvtss_f32(m4);
        } else
#endif
        {
            for (int j = off; j < end; j++) {
                float a = fabsf(x[j]);
                if (a > mx) mx = a;
            }
        }
        float sc = mx > 1e-12f ? mx * (1.0f / 127.0f) : 0.0f;
        float inv = mx > 1e-12f ? 127.0f / mx : 0.0f;
        xs[g] = sc;
        int32_t sum = 0;
#if defined(TV_USE_AVX2)
        if (end - off == 64 && inv > 0.0f) {
            __m256 vinv = _mm256_set1_ps(inv);
            __m256i vsum = _mm256_setzero_si256();
            for (int j = 0; j < 64; j += 32) {
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + j + 0), vinv));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + j + 8), vinv));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + j + 16), vinv));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + j + 24), vinv));
                vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
                __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
                _mm256_storeu_si256((__m256i *)(xq + off + j), packed);
            }
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            sum = _mm_cvtsi128_si32(s4);
        } else
#endif
        {
            for (int j = off; j < end; j++) {
                int v = (int)lrintf(x[j] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                xq[j] = (int8_t)v;
                sum += v;
            }
            for (int j = end; j < off + 64; j++) xq[j] = 0;
        }
        xsum[g] = sum;
    }
}

/* ---------- INT4 (group=64) dot product kernels ---------- */
#if defined(TV_USE_AVX2)
static inline int32_t dot_i4g64_avx2(const uint8_t *wp, const int8_t *xq, int32_t xsum) {
    __m256i mask = _mm256_set1_epi8(0x0f);
    __m256i ones = _mm256_set1_epi16(1);
    __m256i raw = _mm256_loadu_si256((const __m256i *)wp);
    __m256i lo = _mm256_and_si256(raw, mask);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
    __m256i el = _mm256_unpacklo_epi8(lo, hi);
    __m256i eh = _mm256_unpackhi_epi8(lo, hi);
    __m256i w0 = _mm256_permute2x128_si256(el, eh, 0x20);
    __m256i w1 = _mm256_permute2x128_si256(el, eh, 0x31);
    __m256i p0 = _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)xq));
    __m256i p1 = _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(xq + 32)));
    __m256i s = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(s4) - 8 * xsum;
}
#endif

static inline int32_t dot_i4g_generic(const uint8_t *wp, const int8_t *xq, int group, int32_t xsum) {
#if defined(TV_USE_AVX2)
    if (group == 64) return dot_i4g64_avx2(wp, xq, xsum);
#endif
#if defined(TV_USE_NEON)
    if (group == 64) {
        uint8x16_t mask = vdupq_n_u8(0x0f);
        int32x4_t acc = vdupq_n_s32(0);
        for (int b = 0; b < 32; b += 16) {
            uint8x16_t raw = vld1q_u8(wp + b);
            uint8x16_t lo = vandq_u8(raw, mask);
            uint8x16_t hi = vshrq_n_u8(raw, 4);
            uint8x16x2_t iz = vzipq_u8(lo, hi);
            int8x16_t w0 = vreinterpretq_s8_u8(iz.val[0]);
            int8x16_t w1 = vreinterpretq_s8_u8(iz.val[1]);
            int8x16_t x0 = vld1q_s8(xq + b * 2);
            int8x16_t x1 = vld1q_s8(xq + b * 2 + 16);
  #if defined(TV_USE_DOTPROD)
            acc = vdotq_s32(acc, w0, x0);
            acc = vdotq_s32(acc, w1, x1);
  #else
            int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
            p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
            int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
            p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
            acc = vaddq_s32(acc, vpaddlq_s16(vaddq_s16(p0, p1)));
  #endif
        }
        return vaddvq_s32(acc) - 8 * xsum;
    }
#endif
    (void)xsum;
    int32_t acc = 0;
    for (int j = 0; j < group; j += 2) {
        uint8_t byte = wp[j >> 1];
        int w0 = (int)(byte & 0x0f) - 8;
        int w1 = (int)(byte >> 4) - 8;
        acc += w0 * (int)xq[j] + w1 * (int)xq[j + 1];
    }
    return acc;
}

/* ---------- INT8 dot product kernel ---------- */
static inline float dot_i8_f32(const int8_t *w, const float *x, int cols) {
#if defined(TV_USE_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        __m256i wi0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + j)));
        __m256i wi1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + j + 8)));
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wi0), _mm256_loadu_ps(x + j), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(wi1), _mm256_loadu_ps(x + j + 8), acc1);
    }
    __m256 s = _mm256_add_ps(acc0, acc1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float sum = _mm_cvtss_f32(s4);
    for (; j < cols; j++) sum += (float)w[j] * x[j];
    return sum;
#elif defined(TV_USE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        int16x8_t w16 = vmovl_s8(vld1_s8(w + j));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16))), vld1q_f32(x + j));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16))), vld1q_f32(x + j + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; j < cols; j++) sum += (float)w[j] * x[j];
    return sum;
#else
    float sum = 0.0f;
    for (int j = 0; j < cols; j++) sum += (float)w[j] * x[j];
    return sum;
#endif
}

static inline float dot_f32(const float *w, const float *x, int cols) {
#if defined(TV_USE_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), _mm256_loadu_ps(x + j + 8), acc1);
    }
    __m256 s = _mm256_add_ps(acc0, acc1);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float sum = _mm_cvtss_f32(s4);
    for (; j < cols; j++) sum += w[j] * x[j];
    return sum;
#elif defined(TV_USE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 4 <= cols; j += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(w + j), vld1q_f32(x + j));
    float sum = vaddvq_f32(acc0);
    for (; j < cols; j++) sum += w[j] * x[j];
    return sum;
#else
    float sum = 0.0f;
    for (int j = 0; j < cols; j++) sum += w[j] * x[j];
    return sum;
#endif
}

/* ---------- Parallel linear task ---------- */
typedef struct {
    const tv_linear *l;
    const float *x;
    const int8_t *xq;
    const float *xs;
    const int32_t *xsum;
    float *y;
    int m;
    int n_block;
} lin_task_ctx;

static void linear_rows_task(void *vctx, size_t blk) {
    const lin_task_ctx *c = (const lin_task_ctx *)vctx;
    const tv_linear *l = c->l;
    int n0 = (int)(blk * (size_t)c->n_block);
    int n1 = n0 + c->n_block;
    if (n1 > l->rows) n1 = l->rows;
    int m = c->m;
    int rows = l->rows;
    int cols = l->cols;

    if (l->kind == TV_W_I4) {
        int g = l->group;
        int ng = l->n_groups;
        int k_pad = l->k_pad;
        size_t row_bytes = (size_t)(k_pad >> 1);
#if defined(TV_USE_AVX2)
        if (g == 64 && m >= 4) {
            const __m256i mask = _mm256_set1_epi8(0x0f);
            const __m256i ones = _mm256_set1_epi16(1);
            const __m128i v8 = _mm_set1_epi32(8);
            int i = 0;
            for (; i + 4 <= m; i += 4) {
                const int8_t *q0 = c->xq + (size_t)(i + 0) * k_pad;
                const int8_t *q1 = c->xq + (size_t)(i + 1) * k_pad;
                const int8_t *q2 = c->xq + (size_t)(i + 2) * k_pad;
                const int8_t *q3 = c->xq + (size_t)(i + 3) * k_pad;
                const float *s0 = c->xs + (size_t)(i + 0) * ng;
                const float *s1 = c->xs + (size_t)(i + 1) * ng;
                const float *s2 = c->xs + (size_t)(i + 2) * ng;
                const float *s3 = c->xs + (size_t)(i + 3) * ng;
                const int32_t *z0 = c->xsum + (size_t)(i + 0) * ng;
                const int32_t *z1 = c->xsum + (size_t)(i + 1) * ng;
                const int32_t *z2 = c->xsum + (size_t)(i + 2) * ng;
                const int32_t *z3 = c->xsum + (size_t)(i + 3) * ng;
                float *y0 = c->y + (size_t)(i + 0) * rows;
                float *y1 = c->y + (size_t)(i + 1) * rows;
                float *y2 = c->y + (size_t)(i + 2) * rows;
                float *y3 = c->y + (size_t)(i + 3) * rows;
                for (int r = n0; r < n1; r++) {
                    const uint8_t *wp = l->q + (size_t)r * row_bytes;
                    const float *ws = l->s + (size_t)r * ng;
                    __m128 acc = _mm_set1_ps(l->bias ? l->bias[r] : 0.0f);
                    for (int gg = 0; gg < ng; gg++) {
                        __m256i raw = _mm256_loadu_si256((const __m256i *)(wp + gg * 32));
                        __m256i lo = _mm256_and_si256(raw, mask);
                        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                        __m256i el = _mm256_unpacklo_epi8(lo, hi);
                        __m256i eh = _mm256_unpackhi_epi8(lo, hi);
                        __m256i w0 = _mm256_permute2x128_si256(el, eh, 0x20);
                        __m256i w1 = _mm256_permute2x128_si256(el, eh, 0x31);
                        int off = gg * 64;

                        __m256i r0 = _mm256_madd_epi16(_mm256_add_epi16(
                            _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q0 + off))),
                            _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q0 + off + 32)))), ones);
                        __m256i r1 = _mm256_madd_epi16(_mm256_add_epi16(
                            _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q1 + off))),
                            _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q1 + off + 32)))), ones);
                        __m256i r2 = _mm256_madd_epi16(_mm256_add_epi16(
                            _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q2 + off))),
                            _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q2 + off + 32)))), ones);
                        __m256i r3 = _mm256_madd_epi16(_mm256_add_epi16(
                            _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i *)(q3 + off))),
                            _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i *)(q3 + off + 32)))), ones);

                        __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(r0, r1), _mm256_hadd_epi32(r2, r3));
                        __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                        __m128i zv = _mm_set_epi32(z3[gg], z2[gg], z1[gg], z0[gg]);
                        __m128 df = _mm_cvtepi32_ps(_mm_sub_epi32(d4, _mm_mullo_epi32(zv, v8)));
                        __m128 xs4 = _mm_set_ps(s3[gg], s2[gg], s1[gg], s0[gg]);
                        acc = _mm_fmadd_ps(df, _mm_mul_ps(xs4, _mm_set1_ps(ws[gg])), acc);
                    }
                    float av[4];
                    _mm_storeu_ps(av, acc);
                    y0[r] = av[0]; y1[r] = av[1]; y2[r] = av[2]; y3[r] = av[3];
                }
            }
            for (; i < m; i++) {
                const int8_t *qi = c->xq + (size_t)i * k_pad;
                const float *si = c->xs + (size_t)i * ng;
                const int32_t *zi = c->xsum + (size_t)i * ng;
                float *yi = c->y + (size_t)i * rows;
                for (int r = n0; r < n1; r++) {
                    const uint8_t *wp = l->q + (size_t)r * row_bytes;
                    const float *ws = l->s + (size_t)r * ng;
                    float acc = l->bias ? l->bias[r] : 0.0f;
                    for (int gg = 0; gg < ng; gg++) {
                        acc += (float)dot_i4g64_avx2(wp + gg * 32, qi + gg * 64, zi[gg]) * (ws[gg] * si[gg]);
                    }
                    yi[r] = acc;
                }
            }
            return;
        }
#endif
        for (int r = n0; r < n1; r++) {
            const uint8_t *wp = l->q + (size_t)r * row_bytes;
            const float *ws = l->s + (size_t)r * ng;
            float b = l->bias ? l->bias[r] : 0.0f;
            for (int i = 0; i < m; i++) {
                const int8_t *qi = c->xq + (size_t)i * k_pad;
                const float *si = c->xs + (size_t)i * ng;
                const int32_t *zi = c->xsum + (size_t)i * ng;
                float acc = b;
                for (int gg = 0; gg < ng; gg++) {
                    int32_t d = dot_i4g_generic(wp + (size_t)gg * (g >> 1), qi + gg * g, g, zi[gg]);
                    acc += (float)d * (ws[gg] * si[gg]);
                }
                c->y[(size_t)i * rows + r] = acc;
            }
        }
    } else if (l->kind == TV_W_I8) {
        int k_pad = l->k_pad;
        int ng = l->n_groups;
#if defined(TV_USE_AVX2)
        if (ng == 1 && m >= 4) {
            int i = 0;
            for (; i + 4 <= m; i += 4) {
                const float *x0 = c->x + (size_t)(i + 0) * cols;
                const float *x1 = c->x + (size_t)(i + 1) * cols;
                const float *x2 = c->x + (size_t)(i + 2) * cols;
                const float *x3 = c->x + (size_t)(i + 3) * cols;
                float *y0 = c->y + (size_t)(i + 0) * rows;
                float *y1 = c->y + (size_t)(i + 1) * rows;
                float *y2 = c->y + (size_t)(i + 2) * rows;
                float *y3 = c->y + (size_t)(i + 3) * rows;
                for (int r = n0; r < n1; r++) {
                    const int8_t *wp = (const int8_t *)(l->q + (size_t)r * k_pad);
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    int j = 0;
                    for (; j + 8 <= cols; j += 8) {
                        __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wp + j))));
                        a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + j), a0);
                        a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + j), a1);
                        a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + j), a2);
                        a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + j), a3);
                    }
                    __m256 t01 = _mm256_hadd_ps(a0, a1);
                    __m256 t23 = _mm256_hadd_ps(a2, a3);
                    __m256 t = _mm256_hadd_ps(t01, t23);
                    __m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
                    float s4[4];
                    _mm_storeu_ps(s4, sum4);
                    for (; j < cols; j++) {
                        float wf = (float)wp[j];
                        s4[0] += wf * x0[j]; s4[1] += wf * x1[j];
                        s4[2] += wf * x2[j]; s4[3] += wf * x3[j];
                    }
                    float b = l->bias ? l->bias[r] : 0.0f;
                    float ws = l->s[r];
                    y0[r] = b + s4[0] * ws; y1[r] = b + s4[1] * ws;
                    y2[r] = b + s4[2] * ws; y3[r] = b + s4[3] * ws;
                }
            }
            for (; i < m; i++) {
                const float *xi = c->x + (size_t)i * cols;
                float *yi = c->y + (size_t)i * rows;
                for (int r = n0; r < n1; r++) {
                    const int8_t *wp = (const int8_t *)(l->q + (size_t)r * k_pad);
                    yi[r] = (l->bias ? l->bias[r] : 0.0f) + dot_i8_f32(wp, xi, cols) * l->s[r];
                }
            }
            return;
        }
#endif
        for (int i = 0; i < m; i++) {
            const float *xi = c->x + (size_t)i * cols;
            float *yi = c->y + (size_t)i * rows;
            for (int r = n0; r < n1; r++) {
                const int8_t *wp = (const int8_t *)(l->q + (size_t)r * k_pad);
                const float *ws = l->s + (size_t)r * ng;
                float acc = l->bias ? l->bias[r] : 0.0f;
                if (ng == 1) {
                    acc += dot_i8_f32(wp, xi, cols) * ws[0];
                } else {
                    for (int gg = 0; gg < ng; gg++) {
                        int off = gg * l->group;
                        int len = off + l->group <= cols ? l->group : cols - off;
                        if (len > 0) acc += dot_i8_f32(wp + off, xi + off, len) * ws[gg];
                    }
                }
                yi[r] = acc;
            }
        }
    } else {
        for (int i = 0; i < m; i++) {
            const float *xi = c->x + (size_t)i * cols;
            float *yi = c->y + (size_t)i * rows;
            for (int r = n0; r < n1; r++) {
                yi[r] = (l->bias ? l->bias[r] : 0.0f) + dot_f32(l->f32 + (size_t)r * cols, xi, cols);
            }
        }
    }
}

static void run_linear(const tv_linear *l, const float *x, int m, float *y, tv_pool *pool) {
    if (m <= 0 || l->rows <= 0) return;

    int8_t *xq = NULL;
    float *xs = NULL;
    int32_t *xsum = NULL;
    int8_t xq_stk[16384];
    float xs_stk[256];
    int32_t xsum_stk[256];

    if (l->kind == TV_W_I4) {
        size_t total_q = (size_t)m * (size_t)l->k_pad;
        size_t total_g = (size_t)m * (size_t)l->n_groups;
        if (total_q <= sizeof(xq_stk) && total_g <= 256) {
            xq = xq_stk; xs = xs_stk; xsum = xsum_stk;
        } else {
            xq = (int8_t *)tv_malloc(total_q);
            xs = (float *)tv_malloc(total_g * sizeof(float));
            xsum = (int32_t *)tv_malloc(total_g * sizeof(int32_t));
        }
        if (l->group == 64) {
            for (int i = 0; i < m; i++) {
                quant_act_group64(x + (size_t)i * l->cols, l->cols, l->k_pad,
                                  xq + (size_t)i * l->k_pad,
                                  xs + (size_t)i * l->n_groups,
                                  xsum + (size_t)i * l->n_groups);
            }
        } else {
            for (int i = 0; i < m; i++) {
                const float *xi = x + (size_t)i * l->cols;
                for (int gg = 0; gg < l->n_groups; gg++) {
                    int off = gg * l->group;
                    int end = off + l->group <= l->cols ? off + l->group : l->cols;
                    float mx = 0.0f;
                    for (int j = off; j < end; j++) {
                        float a = fabsf(xi[j]);
                        if (a > mx) mx = a;
                    }
                    float inv = mx > 1e-12f ? 127.0f / mx : 0.0f;
                    xs[(size_t)i * l->n_groups + gg] = mx > 1e-12f ? mx * (1.0f / 127.0f) : 0.0f;
                    int32_t sum = 0;
                    for (int j = off; j < end; j++) {
                        int v = (int)lrintf(xi[j] * inv);
                        if (v > 127) v = 127;
                        if (v < -127) v = -127;
                        xq[(size_t)i * l->k_pad + j] = (int8_t)v;
                        sum += v;
                    }
                    for (int j = end; j < off + l->group; j++) xq[(size_t)i * l->k_pad + j] = 0;
                    xsum[(size_t)i * l->n_groups + gg] = sum;
                }
            }
        }
    }

    int n_block = l->rows >= 256 ? 32 : 16;
    if (l->rows <= 16) n_block = l->rows;
    int n_blocks = (l->rows + n_block - 1) / n_block;
    size_t work = (size_t)m * (size_t)l->rows * (size_t)l->cols;
    lin_task_ctx ctx = { l, x, xq, xs, xsum, y, m, n_block };
    tv_pool_run(pool, (size_t)n_blocks, work, linear_rows_task, &ctx);

    if (xq && xq != xq_stk) {
        free(xq);
        free(xs);
        free(xsum);
    }
}

void tv_linear_apply(const tv_linear *l, const float *x, int m, float *y, tv_pool *pool) {
    run_linear(l, x, m, y, pool);
}

void tv_linear_apply_single_thread(const tv_linear *l, const float *x, int m, float *y) {
    run_linear(l, x, m, y, NULL);
}

/* ---------- Vectorized activations & helpers ---------- */
static void swoosh_inplace(float *x, size_t n, float shift, float c) {
    size_t i = 0;
#if defined(TV_USE_AVX2)
    const __m256 vshift = _mm256_set1_ps(shift);
    const __m256 vc = _mm256_set1_ps(c);
    const __m256 v08 = _mm256_set1_ps(0.08f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 z = _mm256_sub_ps(v, vshift);
        __m256 t = tv_exp_avx2(_mm256_xor_ps(_mm256_and_ps(z, abs_mask), _mm256_set1_ps(-0.0f)));
        __m256 sp = _mm256_add_ps(_mm256_max_ps(z, vzero), tv_log1p_01_avx2(t));
        __m256 out = _mm256_sub_ps(_mm256_fnmadd_ps(v08, v, sp), vc);
        _mm256_storeu_ps(x + i, out);
    }
#elif defined(TV_USE_NEON)
    const float32x4_t vshift = vdupq_n_f32(shift);
    const float32x4_t vc = vdupq_n_f32(c);
    const float32x4_t v08 = vdupq_n_f32(0.08f);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float32x4_t z = vsubq_f32(v, vshift);
        float32x4_t t = tv_exp_neon(vnegq_f32(vabsq_f32(z)));
        float32x4_t sp = vaddq_f32(vmaxq_f32(z, vzero), tv_log1p_01_neon(t));
        float32x4_t out = vsubq_f32(vfmsq_f32(sp, v08, v), vc);
        vst1q_f32(x + i, out);
    }
#endif
    for (; i < n; i++) {
        float v = x[i];
        x[i] = tv_softplus(v - shift) - 0.08f * v - c;
    }
}

void tv_swoosh_l(float *x, size_t n) {
    swoosh_inplace(x, n, 4.0f, 0.035f);
}

void tv_swoosh_r(float *x, size_t n) {
    swoosh_inplace(x, n, 1.0f, 0.3132617f);
}

void tv_gelu(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tv_erf_approx(v * inv_sqrt2));
    }
}

void tv_softmax_inplace(float *x, size_t n) {
    if (n == 0) return;
    float mx = x[0];
    for (size_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    size_t i = 0;
#if defined(TV_USE_AVX2)
    __m256 vmx = _mm256_set1_ps(mx);
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 e = tv_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmx));
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    sum = _mm_cvtss_f32(s4);
#endif
    for (; i < n; i++) {
        float e = tv_fast_exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (size_t j = 0; j < n; j++) x[j] *= inv;
}

float tv_log_sum_exp(const float *x, size_t n, float max_val) {
    float s = 0.0f;
    size_t i = 0;
#if defined(TV_USE_AVX2)
    __m256 vmx = _mm256_set1_ps(max_val);
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        vsum = _mm256_add_ps(vsum, tv_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmx)));
    }
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    s = _mm_cvtss_f32(s4);
#endif
    for (; i < n; i++) s += tv_fast_exp(x[i] - max_val);
    return max_val + logf(s);
}

float tv_sum_diff_sq(const float *x, const float *b, size_t n) {
    float s = 0.0f;
#if defined(TV_USE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(b + i));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    s = _mm_cvtss_f32(s4);
    for (; i < n; i++) { float d = x[i] - b[i]; s += d * d; }
    return s;
#else
    for (size_t i = 0; i < n; i++) {
        float d = x[i] - b[i];
        s += d * d;
    }
    return s;
#endif
}

void tv_dec_conv_g4(const float *w_packed, const float *rows, int d, int c, float *out) {
    int ng = d / 4;
    for (int g = 0; g < ng; g++) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int k = 0; k < c; k++) {
            const float *r = rows + k * d + g * 4;
            const float *w = w_packed + (g * c + k) * 16;
            for (int i = 0; i < 4; i++) {
                float rv = r[i];
                a0 += w[i * 4 + 0] * rv;
                a1 += w[i * 4 + 1] * rv;
                a2 += w[i * 4 + 2] * rv;
                a3 += w[i * 4 + 3] * rv;
            }
        }
        out[g * 4 + 0] = a0 > 0.0f ? a0 : 0.0f;
        out[g * 4 + 1] = a1 > 0.0f ? a1 : 0.0f;
        out[g * 4 + 2] = a2 > 0.0f ? a2 : 0.0f;
        out[g * 4 + 3] = a3 > 0.0f ? a3 : 0.0f;
    }
}

void tv_gemm_attn_qk(const float *qh, int t, const float *k, int tk, int qd, int k_stride, int k_off, float *out) {
    for (int i = 0; i < t; i++) {
        const float *qr = qh + i * qd;
        float *orow = out + i * tk;
        for (int j = 0; j < tk; j++) {
            orow[j] = dot_f32(qr, k + j * k_stride + k_off, qd);
        }
    }
}

void tv_gemm_attn_wv(const float *w, int t, int tk, const float *v, int vd_head, int v_stride, int v_off, float *out) {
    for (int i = 0; i < t; i++) {
        float *orow = out + i * vd_head;
        memset(orow, 0, (size_t)vd_head * sizeof(float));
        const float *wr = w + i * tk;
        for (int j = 0; j < tk; j++) {
            float wt = wr[j];
            const float *vr = v + j * v_stride + v_off;
            for (int c = 0; c < vd_head; c++) orow[c] += wt * vr[c];
        }
    }
}
