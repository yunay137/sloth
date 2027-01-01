#include "tv_internal.h"

#if defined(TV_FORCE_SCALAR)
/* Portable C11 kernels only. */
#elif defined(__x86_64__) || defined(_M_X64)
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
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define TV_USE_I8MM 1
#endif
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define TV_USE_WASM_SIMD 1
#endif

const char *tinyvoice_backend_name(void) {
#if defined(TV_USE_I8MM)
    return "arm64-neon-i8mm";
#elif defined(TV_USE_NEON)
    if (tv_compiled_dotprod_available() && tv_cpu_has_dotprod()) return "arm64-neon-dotprod";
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
    if (!l->q_borrowed) free(l->q);
    free(l->s);
    free(l->s16);
    if (!l->f32_borrowed) free(l->f32);
    free(l->bias);
    memset(l, 0, sizeof(*l));
}

/* ---------- Fast SIMD exp / softplus / swoosh / tanh / sigmoid ---------- */
#if defined(TV_USE_AVX2)
static inline float hsum256_ps(__m256 v) {
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(s4);
}

static inline __m256 tv_exp_avx2(__m256 x) {
    /* Cody-Waite range reduction + degree-5 minimax polynomial for e^r */
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 c0 = _mm256_set1_ps(1.0f);
    const __m256 c1 = _mm256_set1_ps(1.0f);
    const __m256 c2 = _mm256_set1_ps(0.5f);
    const __m256 c3 = _mm256_set1_ps(0.16666667f);
    const __m256 c4 = _mm256_set1_ps(0.041666668f);
    const __m256 c5 = _mm256_set1_ps(0.008333334f);
    __m256 underflow = _mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_LT_OQ);
    x = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));
    __m256 p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c0);
    __m256i n = _mm256_cvtps_epi32(fx);
    n = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
    return _mm256_andnot_ps(underflow, _mm256_mul_ps(p, _mm256_castsi256_ps(n)));
}

/* Fast log(1 + t) for t in [0, 1]: degree-5 minimax polynomial (< 2e-5 err) */
static inline __m256 tv_log1p_01_avx2(__m256 t) {
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.11600f), t, _mm256_set1_ps(-0.27380f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.35470f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.50320f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.00010f));
    return _mm256_mul_ps(p, t);
}

static inline __m256 tv_tanh_avx2(__m256 x) {
    /* Rational Padé approximant x*(27+x^2)/(27+9*x^2) clamped to [-4.97, 4.97]? No, use exact exp form for accuracy. */
    __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    __m256 e = tv_exp_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0f), ax));
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 t = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    return _mm256_or_ps(t, _mm256_and_ps(x, _mm256_set1_ps(-0.0f)));
}
#elif defined(TV_USE_NEON)
static inline float32x4_t tv_exp_neon(float32x4_t x) {
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    uint32x4_t ok = vcgeq_f32(x, vdupq_n_f32(-87.0f));
    x = vmaxq_f32(vdupq_n_f32(-87.0f), vminq_f32(vdupq_n_f32(88.0f), x));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.041666668f), vdupq_n_f32(0.008333334f), r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(n));
    return vreinterpretq_f32_u32(vandq_u32(ok, vreinterpretq_u32_f32(res)));
}

static inline float32x4_t tv_log1p_01_neon(float32x4_t t) {
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-0.27380f), vdupq_n_f32(0.11600f), t);
    p = vfmaq_f32(vdupq_n_f32(0.35470f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.50320f), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.00010f), p, t);
    return vmulq_f32(p, t);
}

static inline float32x4_t tv_tanh_neon(float32x4_t x) {
    float32x4_t ax = vabsq_f32(x);
    float32x4_t e = tv_exp_neon(vmulq_n_f32(ax, -2.0f));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t num = vsubq_f32(one, e);
    float32x4_t den = vaddq_f32(one, e);
    float32x4_t t = vdivq_f32(num, den);
    uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(t), sign));
}
#endif

/* ---------- Activation quantization per group=64 (deinterleaved even/odd!) ----------
 * Packing xq[0..31] = even activations [x0, x2, ..., x62]
 *         xq[32..63] = odd activations [x1, x3, ..., x63]
 * eliminates unpacklo/unpackhi/permute2x128 (x86 AVX2) and vzipq_u8 (ARM64 NEON)
 * from EVERY SINGLE row of the INT4xINT8 inner matmul loop — zero format change!
 */
static void quant_act_group64(const float *x, int cols, int k_pad, int8_t *xq, float *xs, int32_t *xsum) {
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
#elif defined(TV_USE_NEON)
        if (end - off == 64) {
            float32x4_t vm0 = vabsq_f32(vld1q_f32(x + off + 0));
            float32x4_t vm1 = vabsq_f32(vld1q_f32(x + off + 4));
            float32x4_t vm2 = vabsq_f32(vld1q_f32(x + off + 8));
            float32x4_t vm3 = vabsq_f32(vld1q_f32(x + off + 12));
            for (int j = 16; j < 64; j += 16) {
                vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(x + off + j + 0)));
                vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(x + off + j + 4)));
                vm2 = vmaxq_f32(vm2, vabsq_f32(vld1q_f32(x + off + j + 8)));
                vm3 = vmaxq_f32(vm3, vabsq_f32(vld1q_f32(x + off + j + 12)));
            }
            mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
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
            __m256i shuf_eo = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10,
                                               12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 0), vinv));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 8), vinv));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 16), vinv));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 24), vinv));
            __m256i i4 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 32), vinv));
            __m256i i5 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 40), vinv));
            __m256i i6 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 48), vinv));
            __m256i i7 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 56), vinv));

            __m256i s0 = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
            __m256i s1 = _mm256_add_epi32(_mm256_add_epi32(i4, i5), _mm256_add_epi32(i6, i7));
            sum = hsum256_epi32(_mm256_add_epi32(s0, s1));

            __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            __m256i p0 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);

            __m256i p45 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i4, i5), 0xD8);
            __m256i p67 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i6, i7), 0xD8);
            __m256i p1 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p45, p67), 0xD8);

            __m256i p0_eo = _mm256_shuffle_epi8(p0, shuf_eo);
            __m256i p1_eo = _mm256_shuffle_epi8(p1, shuf_eo);
            __m256i ev = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(p0_eo, p1_eo), 0xD8);
            __m256i od = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(p0_eo, p1_eo), 0xD8);
            _mm256_storeu_si256((__m256i *)(xq + off), ev);
            _mm256_storeu_si256((__m256i *)(xq + off + 32), od);
        } else if (end - off == 64) {
            memset(xq + off, 0, 64);
        } else
#elif defined(TV_USE_NEON)
        if (end - off == 64 && inv > 0.0f) {
            float32x4_t vinv = vdupq_n_f32(inv);
            int32x4_t vsum0 = vdupq_n_s32(0), vsum1 = vdupq_n_s32(0);
            int8_t *dst_e = xq + off;
            int8_t *dst_o = xq + off + 32;
            for (int j = 0; j < 64; j += 16) {
                /* Hardware deinterleaving load: val[0]=even, val[1]=odd! */
                float32x4x2_t a = vld2q_f32(x + off + j);
                float32x4x2_t b = vld2q_f32(x + off + j + 8);
                int32x4_t e0 = vcvtnq_s32_f32(vmulq_f32(a.val[0], vinv));
                int32x4_t e1 = vcvtnq_s32_f32(vmulq_f32(b.val[0], vinv));
                int32x4_t o0 = vcvtnq_s32_f32(vmulq_f32(a.val[1], vinv));
                int32x4_t o1 = vcvtnq_s32_f32(vmulq_f32(b.val[1], vinv));
                vsum0 = vaddq_s32(vsum0, vaddq_s32(e0, e1));
                vsum1 = vaddq_s32(vsum1, vaddq_s32(o0, o1));
                int16x8_t e16 = vcombine_s16(vqmovn_s32(e0), vqmovn_s32(e1));
                int16x8_t o16 = vcombine_s16(vqmovn_s32(o0), vqmovn_s32(o1));
                vst1_s8(dst_e + (j >> 1), vqmovn_s16(e16));
                vst1_s8(dst_o + (j >> 1), vqmovn_s16(o16));
            }
            sum = vaddvq_s32(vaddq_s32(vsum0, vsum1));
        } else if (end - off == 64) {
            memset(xq + off, 0, 64);
        } else
#endif
        {
            for (int j = off; j < end; j++) {
                int v = (int)lrintf(x[j] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                int local = j - off;
                int dst = (local & 1) ? (32 + (local >> 1)) : (local >> 1);
                xq[off + dst] = (int8_t)v;
                sum += v;
            }
            for (int j = end; j < off + 64; j++) {
                int local = j - off;
                int dst = (local & 1) ? (32 + (local >> 1)) : (local >> 1);
                xq[off + dst] = 0;
            }
        }
        xsum[g] = sum;
    }
}

/* ---------- INT4 (group=64, deinterleaved even/odd activations) dot kernels ---------- */
#if defined(TV_USE_AVX2)
static inline int32_t dot_i4g64_avx2(const uint8_t *wp, const int8_t *xq, int32_t xsum) {
    const __m256i mask = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i raw = _mm256_loadu_si256((const __m256i *)wp);
    __m256i w_ev = _mm256_and_si256(raw, mask);
    __m256i w_od = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
    __m256i p0 = _mm256_maddubs_epi16(w_ev, _mm256_loadu_si256((const __m256i *)xq));
    __m256i p1 = _mm256_maddubs_epi16(w_od, _mm256_loadu_si256((const __m256i *)(xq + 32)));
    __m256i s = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones);
    return hsum256_epi32(s) - 8 * xsum;
}
#endif

static inline int32_t dot_i4g_generic(const uint8_t *wp, const int8_t *xq, int group, int32_t xsum) {
#if defined(TV_USE_AVX2)
    if (group == 64) return dot_i4g64_avx2(wp, xq, xsum);
#endif
#if defined(TV_USE_NEON)
    if (group == 64) {
        if (tv_compiled_dotprod_available() && tv_cpu_has_dotprod()) {
            return tv_dot_i4g64_neon_dotprod(wp, xq, xsum);
        }
        const uint8x16_t mask = vdupq_n_u8(0x0f);
        int32x4_t acc = vdupq_n_s32(0);
        uint8x16_t raw0 = vld1q_u8(wp);
        uint8x16_t raw1 = vld1q_u8(wp + 16);
        int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask));
        int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
        int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask));
        int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
        int8x16_t xe0 = vld1q_s8(xq + 0);
        int8x16_t xe1 = vld1q_s8(xq + 16);
        int8x16_t xo0 = vld1q_s8(xq + 32);
        int8x16_t xo1 = vld1q_s8(xq + 48);
        int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(we0), vget_low_s8(xe0)), vget_high_s8(we0), vget_high_s8(xe0));
        int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(wo0), vget_low_s8(xo0)), vget_high_s8(wo0), vget_high_s8(xo0));
        int16x8_t p2 = vmlal_s8(vmull_s8(vget_low_s8(we1), vget_low_s8(xe1)), vget_high_s8(we1), vget_high_s8(xe1));
        int16x8_t p3 = vmlal_s8(vmull_s8(vget_low_s8(wo1), vget_low_s8(xo1)), vget_high_s8(wo1), vget_high_s8(xo1));
        acc = vaddq_s32(acc, vpaddlq_s16(vaddq_s16(vaddq_s16(p0, p1), vaddq_s16(p2, p3))));
        return vaddvq_s32(acc) - 8 * xsum;
    }
#endif
    (void)xsum;
    int32_t acc = 0;
    if (group == 64) {
        for (int b = 0; b < 32; b++) {
            uint8_t byte = wp[b];
            int w0 = (int)(byte & 0x0f) - 8;
            int w1 = (int)(byte >> 4) - 8;
            acc += w0 * (int)xq[b] + w1 * (int)xq[32 + b];
        }
        return acc;
    }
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
    float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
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
    float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; j < cols; j++) sum += w[j] * x[j];
    return sum;
#elif defined(TV_USE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + j), vld1q_f32(x + j));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + j + 4), vld1q_f32(x + j + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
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
        if (g == 64) {
            const __m256i mask = _mm256_set1_epi8(0x0f);
            const __m256i ones = _mm256_set1_epi16(1);
            const __m128i v8 = _mm_set1_epi32(8);
            int i = 0;
            /* 4-activation x 1-weight-row kernel with ZERO unpack/permute! */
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
                        __m256i we = _mm256_and_si256(raw, mask);
                        __m256i wo = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
                        int off = gg * 64;

                        __m256i r0 = _mm256_madd_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(we, _mm256_loadu_si256((const __m256i *)(q0 + off))),
                                _mm256_maddubs_epi16(wo, _mm256_loadu_si256((const __m256i *)(q0 + off + 32)))),
                            ones);
                        __m256i r1 = _mm256_madd_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(we, _mm256_loadu_si256((const __m256i *)(q1 + off))),
                                _mm256_maddubs_epi16(wo, _mm256_loadu_si256((const __m256i *)(q1 + off + 32)))),
                            ones);
                        __m256i r2 = _mm256_madd_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(we, _mm256_loadu_si256((const __m256i *)(q2 + off))),
                                _mm256_maddubs_epi16(wo, _mm256_loadu_si256((const __m256i *)(q2 + off + 32)))),
                            ones);
                        __m256i r3 = _mm256_madd_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(we, _mm256_loadu_si256((const __m256i *)(q3 + off))),
                                _mm256_maddubs_epi16(wo, _mm256_loadu_si256((const __m256i *)(q3 + off + 32)))),
                            ones);

                        __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(r0, r1), _mm256_hadd_epi32(r2, r3));
                        __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                        __m128i zv = _mm_set_epi32(z3[gg], z2[gg], z1[gg], z0[gg]);
                        __m128 df = _mm_cvtepi32_ps(_mm_sub_epi32(d4, _mm_mullo_epi32(zv, v8)));
                        __m128 xs4 = _mm_set_ps(s3[gg], s2[gg], s1[gg], s0[gg]);
                        acc = _mm_fmadd_ps(df, _mm_mul_ps(xs4, _mm_set1_ps(ws[gg])), acc);
                    }
                    float av[4];
                    _mm_storeu_ps(av, acc);
                    y0[r] = av[0];
                    y1[r] = av[1];
                    y2[r] = av[2];
                    y3[r] = av[3];
                }
            }
            /* Fast 4-output-row kernel for remaining activations (including M=1 joiner/decoder!) */
            for (; i < m; i++) {
                const int8_t *qi = c->xq + (size_t)i * k_pad;
                const float *si = c->xs + (size_t)i * ng;
                const int32_t *zi = c->xsum + (size_t)i * ng;
                float *yi = c->y + (size_t)i * rows;
                int r = n0;
                for (; r + 4 <= n1; r += 4) {
                    const uint8_t *w0 = l->q + (size_t)(r + 0) * row_bytes;
                    const uint8_t *w1 = l->q + (size_t)(r + 1) * row_bytes;
                    const uint8_t *w2 = l->q + (size_t)(r + 2) * row_bytes;
                    const uint8_t *w3 = l->q + (size_t)(r + 3) * row_bytes;
                    const float *ws0 = l->s + (size_t)(r + 0) * ng;
                    const float *ws1 = l->s + (size_t)(r + 1) * ng;
                    const float *ws2 = l->s + (size_t)(r + 2) * ng;
                    const float *ws3 = l->s + (size_t)(r + 3) * ng;
                    __m128 acc = l->bias ? _mm_loadu_ps(l->bias + r) : _mm_setzero_ps();
                    for (int gg = 0; gg < ng; gg++) {
                        int off = gg * 64;
                        __m256i xe = _mm256_loadu_si256((const __m256i *)(qi + off));
                        __m256i xo = _mm256_loadu_si256((const __m256i *)(qi + off + 32));
                        __m256i raw0 = _mm256_loadu_si256((const __m256i *)(w0 + gg * 32));
                        __m256i raw1 = _mm256_loadu_si256((const __m256i *)(w1 + gg * 32));
                        __m256i raw2 = _mm256_loadu_si256((const __m256i *)(w2 + gg * 32));
                        __m256i raw3 = _mm256_loadu_si256((const __m256i *)(w3 + gg * 32));

                        __m256i d0 = _mm256_madd_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(_mm256_and_si256(raw0, mask), xe),
                                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask), xo)),
                            ones);
                        __m256i d1 = _mm256_madd_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(_mm256_and_si256(raw1, mask), xe),
                                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask), xo)),
                            ones);
                        __m256i d2 = _mm256_madd_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(_mm256_and_si256(raw2, mask), xe),
                                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask), xo)),
                            ones);
                        __m256i d3 = _mm256_madd_epi16(
                            _mm256_add_epi16(
                                _mm256_maddubs_epi16(_mm256_and_si256(raw3, mask), xe),
                                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw3, 4), mask), xo)),
                            ones);

                        __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1), _mm256_hadd_epi32(d2, d3));
                        __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
                        __m128 df = _mm_cvtepi32_ps(_mm_sub_epi32(d4, _mm_set1_epi32(8 * zi[gg])));
                        __m128 wsv = _mm_set_ps(ws3[gg], ws2[gg], ws1[gg], ws0[gg]);
                        acc = _mm_fmadd_ps(df, _mm_mul_ps(wsv, _mm_set1_ps(si[gg])), acc);
                    }
                    _mm_storeu_ps(yi + r, acc);
                }
                for (; r < n1; r++) {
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
#elif defined(TV_USE_NEON)
        if (g == 64) {
            if (tv_compiled_dotprod_available() && tv_cpu_has_dotprod()) {
                tv_linear_i4g64_neon_dotprod(l, c->xq, c->xs, c->xsum, c->y, m, n0, n1);
                return;
            }
            int i = 0;
            /* Baseline ARMv8.0-A NEON path (no dotprod required; zero SIGILL on older 64-bit SoCs). */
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
                    float b = l->bias ? l->bias[r] : 0.0f;
                    float acc0 = b, acc1 = b, acc2 = b, acc3 = b;
                    for (int gg = 0; gg < ng; gg++) {
                        int off = gg * 64;
                        float wsg = ws[gg];
                        acc0 += (float)dot_i4g_generic(wp + gg * 32, q0 + off, 64, z0[gg]) * (wsg * s0[gg]);
                        acc1 += (float)dot_i4g_generic(wp + gg * 32, q1 + off, 64, z1[gg]) * (wsg * s1[gg]);
                        acc2 += (float)dot_i4g_generic(wp + gg * 32, q2 + off, 64, z2[gg]) * (wsg * s2[gg]);
                        acc3 += (float)dot_i4g_generic(wp + gg * 32, q3 + off, 64, z3[gg]) * (wsg * s3[gg]);
                    }
                    y0[r] = acc0;
                    y1[r] = acc1;
                    y2[r] = acc2;
                    y3[r] = acc3;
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
                        acc += (float)dot_i4g_generic(wp + gg * 32, qi + gg * 64, 64, zi[gg]) * (ws[gg] * si[gg]);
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
                        __m256 wf =
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wp + j))));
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
                        s4[0] += wf * x0[j];
                        s4[1] += wf * x1[j];
                        s4[2] += wf * x2[j];
                        s4[3] += wf * x3[j];
                    }
                    float b = l->bias ? l->bias[r] : 0.0f;
                    float ws = l->s[r];
                    y0[r] = b + s4[0] * ws;
                    y1[r] = b + s4[1] * ws;
                    y2[r] = b + s4[2] * ws;
                    y3[r] = b + s4[3] * ws;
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
#elif defined(TV_USE_NEON)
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
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    int j = 0;
                    for (; j + 8 <= cols; j += 8) {
                        int16x8_t w16 = vmovl_s8(vld1_s8(wp + j));
                        float32x4_t wlo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
                        float32x4_t whi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));
                        a0 = vfmaq_f32(a0, wlo, vld1q_f32(x0 + j));
                        a0 = vfmaq_f32(a0, whi, vld1q_f32(x0 + j + 4));
                        a1 = vfmaq_f32(a1, wlo, vld1q_f32(x1 + j));
                        a1 = vfmaq_f32(a1, whi, vld1q_f32(x1 + j + 4));
                        a2 = vfmaq_f32(a2, wlo, vld1q_f32(x2 + j));
                        a2 = vfmaq_f32(a2, whi, vld1q_f32(x2 + j + 4));
                        a3 = vfmaq_f32(a3, wlo, vld1q_f32(x3 + j));
                        a3 = vfmaq_f32(a3, whi, vld1q_f32(x3 + j + 4));
                    }
                    float32x4_t s4 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                    float b = l->bias ? l->bias[r] : 0.0f;
                    float ws = l->s[r];
                    float sv0 = vgetq_lane_f32(s4, 0), sv1 = vgetq_lane_f32(s4, 1);
                    float sv2 = vgetq_lane_f32(s4, 2), sv3 = vgetq_lane_f32(s4, 3);
                    for (; j < cols; j++) {
                        float wf = (float)wp[j];
                        sv0 += wf * x0[j];
                        sv1 += wf * x1[j];
                        sv2 += wf * x2[j];
                        sv3 += wf * x3[j];
                    }
                    y0[r] = b + sv0 * ws;
                    y1[r] = b + sv1 * ws;
                    y2[r] = b + sv2 * ws;
                    y3[r] = b + sv3 * ws;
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
#if defined(TV_USE_NEON)
        if (m >= 4) {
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
                int r = n0;
                for (; r + 4 <= n1; r += 4) {
                    const float *w0 = l->f32 + (size_t)(r + 0) * cols;
                    const float *w1 = l->f32 + (size_t)(r + 1) * cols;
                    const float *w2 = l->f32 + (size_t)(r + 2) * cols;
                    const float *w3 = l->f32 + (size_t)(r + 3) * cols;
                    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a02 = vdupq_n_f32(0.0f),
                                a03 = vdupq_n_f32(0.0f);
                    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f), a12 = vdupq_n_f32(0.0f),
                                a13 = vdupq_n_f32(0.0f);
                    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f), a22 = vdupq_n_f32(0.0f),
                                a23 = vdupq_n_f32(0.0f);
                    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f), a32 = vdupq_n_f32(0.0f),
                                a33 = vdupq_n_f32(0.0f);
                    int j = 0;
                    for (; j + 4 <= cols; j += 4) {
                        float32x4_t xv0 = vld1q_f32(x0 + j), xv1 = vld1q_f32(x1 + j);
                        float32x4_t xv2 = vld1q_f32(x2 + j), xv3 = vld1q_f32(x3 + j);
                        float32x4_t wv0 = vld1q_f32(w0 + j), wv1 = vld1q_f32(w1 + j);
                        float32x4_t wv2 = vld1q_f32(w2 + j), wv3 = vld1q_f32(w3 + j);
                        a00 = vfmaq_f32(a00, wv0, xv0);
                        a01 = vfmaq_f32(a01, wv1, xv0);
                        a02 = vfmaq_f32(a02, wv2, xv0);
                        a03 = vfmaq_f32(a03, wv3, xv0);
                        a10 = vfmaq_f32(a10, wv0, xv1);
                        a11 = vfmaq_f32(a11, wv1, xv1);
                        a12 = vfmaq_f32(a12, wv2, xv1);
                        a13 = vfmaq_f32(a13, wv3, xv1);
                        a20 = vfmaq_f32(a20, wv0, xv2);
                        a21 = vfmaq_f32(a21, wv1, xv2);
                        a22 = vfmaq_f32(a22, wv2, xv2);
                        a23 = vfmaq_f32(a23, wv3, xv2);
                        a30 = vfmaq_f32(a30, wv0, xv3);
                        a31 = vfmaq_f32(a31, wv1, xv3);
                        a32 = vfmaq_f32(a32, wv2, xv3);
                        a33 = vfmaq_f32(a33, wv3, xv3);
                    }
                    float32x4_t b4 = l->bias ? vld1q_f32(l->bias + r) : vdupq_n_f32(0.0f);
                    float32x4_t r0 = vaddq_f32(b4, vpaddq_f32(vpaddq_f32(a00, a01), vpaddq_f32(a02, a03)));
                    float32x4_t r1 = vaddq_f32(b4, vpaddq_f32(vpaddq_f32(a10, a11), vpaddq_f32(a12, a13)));
                    float32x4_t r2 = vaddq_f32(b4, vpaddq_f32(vpaddq_f32(a20, a21), vpaddq_f32(a22, a23)));
                    float32x4_t r3 = vaddq_f32(b4, vpaddq_f32(vpaddq_f32(a30, a31), vpaddq_f32(a32, a33)));
                    vst1q_f32(y0 + r, r0);
                    vst1q_f32(y1 + r, r1);
                    vst1q_f32(y2 + r, r2);
                    vst1q_f32(y3 + r, r3);
                    for (; j < cols; j++) {
                        float x0j = x0[j], x1j = x1[j], x2j = x2[j], x3j = x3[j];
                        for (int k = 0; k < 4; k++) {
                            float wf = l->f32[(size_t)(r + k) * cols + j];
                            y0[r + k] += wf * x0j;
                            y1[r + k] += wf * x1j;
                            y2[r + k] += wf * x2j;
                            y3[r + k] += wf * x3j;
                        }
                    }
                }
                for (; r < n1; r++) {
                    const float *wp = l->f32 + (size_t)r * cols;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    int j = 0;
                    for (; j + 4 <= cols; j += 4) {
                        float32x4_t wv = vld1q_f32(wp + j);
                        a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + j));
                        a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + j));
                        a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + j));
                        a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + j));
                    }
                    float32x4_t s4 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                    float b = l->bias ? l->bias[r] : 0.0f;
                    float sv0 = vgetq_lane_f32(s4, 0), sv1 = vgetq_lane_f32(s4, 1);
                    float sv2 = vgetq_lane_f32(s4, 2), sv3 = vgetq_lane_f32(s4, 3);
                    for (; j < cols; j++) {
                        float wf = wp[j];
                        sv0 += wf * x0[j];
                        sv1 += wf * x1[j];
                        sv2 += wf * x2[j];
                        sv3 += wf * x3[j];
                    }
                    y0[r] = b + sv0;
                    y1[r] = b + sv1;
                    y2[r] = b + sv2;
                    y3[r] = b + sv3;
                }
            }
            for (; i < m; i++) {
                const float *xi = c->x + (size_t)i * cols;
                float *yi = c->y + (size_t)i * rows;
                for (int r = n0; r < n1; r++) {
                    yi[r] = (l->bias ? l->bias[r] : 0.0f) + dot_f32(l->f32 + (size_t)r * cols, xi, cols);
                }
            }
            return;
        }
#elif defined(TV_USE_AVX2)
        if (m >= 4) {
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
                int r = n0;
                for (; r + 2 <= n1; r += 2) {
                    const float *w0 = l->f32 + (size_t)(r + 0) * cols;
                    const float *w1 = l->f32 + (size_t)(r + 1) * cols;
                    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                    int j = 0;
                    for (; j + 8 <= cols; j += 8) {
                        __m256 wv0 = _mm256_loadu_ps(w0 + j);
                        __m256 wv1 = _mm256_loadu_ps(w1 + j);
                        __m256 xv0 = _mm256_loadu_ps(x0 + j);
                        __m256 xv1 = _mm256_loadu_ps(x1 + j);
                        __m256 xv2 = _mm256_loadu_ps(x2 + j);
                        __m256 xv3 = _mm256_loadu_ps(x3 + j);
                        a00 = _mm256_fmadd_ps(wv0, xv0, a00);
                        a01 = _mm256_fmadd_ps(wv1, xv0, a01);
                        a10 = _mm256_fmadd_ps(wv0, xv1, a10);
                        a11 = _mm256_fmadd_ps(wv1, xv1, a11);
                        a20 = _mm256_fmadd_ps(wv0, xv2, a20);
                        a21 = _mm256_fmadd_ps(wv1, xv2, a21);
                        a30 = _mm256_fmadd_ps(wv0, xv3, a30);
                        a31 = _mm256_fmadd_ps(wv1, xv3, a31);
                    }
                    __m256 t0 = _mm256_hadd_ps(_mm256_hadd_ps(a00, a10), _mm256_hadd_ps(a20, a30));
                    __m256 t1 = _mm256_hadd_ps(_mm256_hadd_ps(a01, a11), _mm256_hadd_ps(a21, a31));
                    float s0[4], s1[4];
                    _mm_storeu_ps(s0, _mm_add_ps(_mm256_castps256_ps128(t0), _mm256_extractf128_ps(t0, 1)));
                    _mm_storeu_ps(s1, _mm_add_ps(_mm256_castps256_ps128(t1), _mm256_extractf128_ps(t1, 1)));
                    for (; j < cols; j++) {
                        float wf0 = w0[j], wf1 = w1[j];
                        s0[0] += wf0 * x0[j];
                        s1[0] += wf1 * x0[j];
                        s0[1] += wf0 * x1[j];
                        s1[1] += wf1 * x1[j];
                        s0[2] += wf0 * x2[j];
                        s1[2] += wf1 * x2[j];
                        s0[3] += wf0 * x3[j];
                        s1[3] += wf1 * x3[j];
                    }
                    float b0 = l->bias ? l->bias[r] : 0.0f;
                    float b1 = l->bias ? l->bias[r + 1] : 0.0f;
                    y0[r] = b0 + s0[0];
                    y0[r + 1] = b1 + s1[0];
                    y1[r] = b0 + s0[1];
                    y1[r + 1] = b1 + s1[1];
                    y2[r] = b0 + s0[2];
                    y2[r + 1] = b1 + s1[2];
                    y3[r] = b0 + s0[3];
                    y3[r + 1] = b1 + s1[3];
                }
                for (; r < n1; r++) {
                    const float *wp = l->f32 + (size_t)r * cols;
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    int j = 0;
                    for (; j + 8 <= cols; j += 8) {
                        __m256 wv = _mm256_loadu_ps(wp + j);
                        a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + j), a0);
                        a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + j), a1);
                        a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + j), a2);
                        a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + j), a3);
                    }
                    __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
                    float s4[4];
                    _mm_storeu_ps(s4, _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)));
                    for (; j < cols; j++) {
                        float wf = wp[j];
                        s4[0] += wf * x0[j];
                        s4[1] += wf * x1[j];
                        s4[2] += wf * x2[j];
                        s4[3] += wf * x3[j];
                    }
                    float b = l->bias ? l->bias[r] : 0.0f;
                    y0[r] = b + s4[0];
                    y1[r] = b + s4[1];
                    y2[r] = b + s4[2];
                    y3[r] = b + s4[3];
                }
            }
            for (; i < m; i++) {
                const float *xi = c->x + (size_t)i * cols;
                float *yi = c->y + (size_t)i * rows;
                for (int r = n0; r < n1; r++) {
                    yi[r] = (l->bias ? l->bias[r] : 0.0f) + dot_f32(l->f32 + (size_t)r * cols, xi, cols);
                }
            }
            return;
        }
#endif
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
    /* Stack buffer sized for up to M=64, K=512 (zero malloc/free inside encoder FF!) */
    int8_t xq_stk[32768];
    float xs_stk[512];
    int32_t xsum_stk[512];

    if (l->kind == TV_W_I4) {
        size_t total_q = (size_t)m * (size_t)l->k_pad;
        size_t total_g = (size_t)m * (size_t)l->n_groups;
        if (total_q <= sizeof(xq_stk) && total_g <= 512) {
            xq = xq_stk;
            xs = xs_stk;
            xsum = xsum_stk;
        } else {
            xq = (int8_t *)tv_malloc(total_q);
            xs = (float *)tv_malloc(total_g * sizeof(float));
            xsum = (int32_t *)tv_malloc(total_g * sizeof(int32_t));
            if (!xq || !xs || !xsum) {
                free(xq);
                free(xs);
                free(xsum);
                return;
            }
        }
        if (l->group == 64) {
            for (int i = 0; i < m; i++) {
                quant_act_group64(x + (size_t)i * l->cols, l->cols, l->k_pad, xq + (size_t)i * l->k_pad,
                                  xs + (size_t)i * l->n_groups, xsum + (size_t)i * l->n_groups);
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

    uint32_t nt = pool ? tv_pool_threads(pool) : 1u;
    int n_block;
    if (nt <= 1u) {
        n_block = l->rows;
    } else if (nt == 2u) {
        n_block = l->rows >= 256 ? 64 : 32;
        if (n_block > l->rows) n_block = l->rows;
    } else {
        n_block = l->rows >= 256 ? 32 : 16;
        if (l->rows <= 16) n_block = l->rows;
    }
    int n_blocks = (l->rows + n_block - 1) / n_block;
    size_t work = (size_t)m * (size_t)l->rows * (size_t)l->cols;
    lin_task_ctx ctx = {l, x, xq, xs, xsum, y, m, n_block};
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
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 z = _mm256_sub_ps(v, vshift);
        __m256 t = tv_exp_avx2(_mm256_xor_ps(_mm256_and_ps(z, abs_mask), neg_zero));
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

void tv_swoosh_l(float *x, size_t n) { swoosh_inplace(x, n, 4.0f, 0.035f); }

void tv_swoosh_r(float *x, size_t n) { swoosh_inplace(x, n, 1.0f, 0.3132617f); }

void tv_gelu(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tv_erf_approx(v * inv_sqrt2));
    }
}

void tv_silu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = x[i] * tv_sigmoid(x[i]);
}

void tv_swash(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.25f * tv_softplus(4.0f * v - 1.0f) - 0.08f * v - 0.07831542f;
    }
}

void tv_sigmoid_inplace(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = tv_sigmoid(x[i]);
}

void tv_tanh_inplace(float *x, size_t n) {
    size_t i = 0;
#if defined(TV_USE_AVX2)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, tv_tanh_avx2(_mm256_loadu_ps(x + i)));
    }
#elif defined(TV_USE_NEON)
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(x + i, tv_tanh_neon(vld1q_f32(x + i)));
    }
#endif
    for (; i < n; i++) x[i] = tanhf(x[i]);
}

void tv_sigmoid_mul_inplace(const float *z, int d, float *out) {
    int c = 0;
#if defined(TV_USE_AVX2)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    for (; c + 8 <= d; c += 8) {
        __m256 a = _mm256_loadu_ps(z + c);
        __m256 b = _mm256_loadu_ps(z + d + c);
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, tv_exp_avx2(_mm256_xor_ps(b, neg_zero))));
        _mm256_storeu_ps(out + c, _mm256_mul_ps(a, sig));
    }
#elif defined(TV_USE_NEON)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; c + 4 <= d; c += 4) {
        float32x4_t a = vld1q_f32(z + c);
        float32x4_t b = vld1q_f32(z + d + c);
        float32x4_t sig = vdivq_f32(one, vaddq_f32(one, tv_exp_neon(vnegq_f32(b))));
        vst1q_f32(out + c, vmulq_f32(a, sig));
    }
#endif
    for (; c < d; c++) out[c] = z[c] * tv_sigmoid(z[d + c]);
}

void tv_softmax_inplace(float *x, size_t n) {
    if (n == 0) return;
    float mx = x[0];
    for (size_t i = 1; i < n; i++)
        if (x[i] > mx) mx = x[i];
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
    sum = hsum256_ps(vsum);
#elif defined(TV_USE_NEON)
    float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t e = tv_exp_neon(vsubq_f32(vld1q_f32(x + i), vmx));
        vst1q_f32(x + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    sum = vaddvq_f32(vsum);
#endif
    for (; i < n; i++) {
        float e = tv_fast_exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    size_t j = 0;
#if defined(TV_USE_AVX2)
    __m256 vinv = _mm256_set1_ps(inv);
    for (; j + 8 <= n; j += 8) {
        _mm256_storeu_ps(x + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vinv));
    }
#elif defined(TV_USE_NEON)
    float32x4_t vinv = vdupq_n_f32(inv);
    for (; j + 4 <= n; j += 4) {
        vst1q_f32(x + j, vmulq_f32(vld1q_f32(x + j), vinv));
    }
#endif
    for (; j < n; j++) x[j] *= inv;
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
    s = hsum256_ps(vsum);
#elif defined(TV_USE_NEON)
    float32x4_t vmx = vdupq_n_f32(max_val);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        vsum = vaddq_f32(vsum, tv_exp_neon(vsubq_f32(vld1q_f32(x + i), vmx)));
    }
    s = vaddvq_f32(vsum);
#endif
    for (; i < n; i++) s += tv_fast_exp(x[i] - max_val);
    if (s <= 0.0f) return max_val;
    return max_val + logf(s);
}

float tv_sum_diff_sq(const float *x, const float *b, size_t n) {
    float s = 0.0f;
    size_t i = 0;
#if defined(TV_USE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(b + i));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    s = hsum256_ps(acc);
#elif defined(TV_USE_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(x + i), vld1q_f32(b + i));
        acc = vfmaq_f32(acc, d, d);
    }
    s = vaddvq_f32(acc);
#endif
    for (; i < n; i++) {
        float d = x[i] - b[i];
        s += d * d;
    }
    return s;
}

void tv_dec_conv_g4(const float *w_packed, const float *rows, int d, int c, float *out) {
    int ng = d / 4;
    for (int g = 0; g < ng; g++) {
#if defined(TV_USE_NEON)
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int k = 0; k < c; k++) {
            const float *r = rows + k * d + g * 4;
            const float *w = w_packed + (g * c + k) * 16;
            acc = vfmaq_n_f32(acc, vld1q_f32(w + 0), r[0]);
            acc = vfmaq_n_f32(acc, vld1q_f32(w + 4), r[1]);
            acc = vfmaq_n_f32(acc, vld1q_f32(w + 8), r[2]);
            acc = vfmaq_n_f32(acc, vld1q_f32(w + 12), r[3]);
        }
        vst1q_f32(out + g * 4, vmaxq_f32(acc, vdupq_n_f32(0.0f)));
#elif defined(TV_USE_AVX2)
        __m128 acc = _mm_setzero_ps();
        for (int k = 0; k < c; k++) {
            const float *r = rows + k * d + g * 4;
            const float *w = w_packed + (g * c + k) * 16;
            acc = _mm_fmadd_ps(_mm_loadu_ps(w + 0), _mm_set1_ps(r[0]), acc);
            acc = _mm_fmadd_ps(_mm_loadu_ps(w + 4), _mm_set1_ps(r[1]), acc);
            acc = _mm_fmadd_ps(_mm_loadu_ps(w + 8), _mm_set1_ps(r[2]), acc);
            acc = _mm_fmadd_ps(_mm_loadu_ps(w + 12), _mm_set1_ps(r[3]), acc);
        }
        _mm_storeu_ps(out + g * 4, _mm_max_ps(acc, _mm_setzero_ps()));
#else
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
#endif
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
#if defined(TV_USE_AVX2)
        int c = 0;
        for (; c + 8 <= vd_head; c += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < tk; j++) {
                acc = _mm256_fmadd_ps(_mm256_set1_ps(wr[j]), _mm256_loadu_ps(v + j * v_stride + v_off + c), acc);
            }
            _mm256_storeu_ps(orow + c, acc);
        }
        for (int j = 0; j < tk; j++) {
            float wt = wr[j];
            const float *vr = v + j * v_stride + v_off;
            for (int cc = c; cc < vd_head; cc++) orow[cc] += wt * vr[cc];
        }
#elif defined(TV_USE_NEON)
        int c = 0;
        for (; c + 4 <= vd_head; c += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int j = 0; j < tk; j++) {
                acc = vfmaq_n_f32(acc, vld1q_f32(v + j * v_stride + v_off + c), wr[j]);
            }
            vst1q_f32(orow + c, acc);
        }
        for (int j = 0; j < tk; j++) {
            float wt = wr[j];
            const float *vr = v + j * v_stride + v_off;
            for (int cc = c; cc < vd_head; cc++) orow[cc] += wt * vr[cc];
        }
#else
        for (int j = 0; j < tk; j++) {
            float wt = wr[j];
            const float *vr = v + j * v_stride + v_off;
            for (int c = 0; c < vd_head; c++) orow[c] += wt * vr[c];
        }
#endif
    }
}
