#include "tv_internal.h"

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>

int tv_compiled_dotprod_available(void) { return 1; }

int32_t tv_dot_i4g64_neon_dotprod(const uint8_t *wp, const int8_t *xq, int32_t xsum) {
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
    acc = vdotq_s32(acc, we0, xe0);
    acc = vdotq_s32(acc, wo0, xo0);
    acc = vdotq_s32(acc, we1, xe1);
    acc = vdotq_s32(acc, wo1, xo1);
    return vaddvq_s32(acc) - 8 * xsum;
}

void tv_linear_i4g64_neon_dotprod(const tv_linear *l, const int8_t *xq, const float *xs, const int32_t *xsum, float *y,
                                  int m, int n0, int n1) {
    int ng = l->n_groups;
    int k_pad = l->k_pad;
    int rows = l->rows;
    size_t row_bytes = (size_t)(k_pad >> 1);
    const uint8x16_t mask = vdupq_n_u8(0x0f);
    int i = 0;

    for (; i + 4 <= m; i += 4) {
        const int8_t *q0 = xq + (size_t)(i + 0) * k_pad;
        const int8_t *q1 = xq + (size_t)(i + 1) * k_pad;
        const int8_t *q2 = xq + (size_t)(i + 2) * k_pad;
        const int8_t *q3 = xq + (size_t)(i + 3) * k_pad;
        const float *s0 = xs + (size_t)(i + 0) * ng;
        const float *s1 = xs + (size_t)(i + 1) * ng;
        const float *s2 = xs + (size_t)(i + 2) * ng;
        const float *s3 = xs + (size_t)(i + 3) * ng;
        const int32_t *z0 = xsum + (size_t)(i + 0) * ng;
        const int32_t *z1 = xsum + (size_t)(i + 1) * ng;
        const int32_t *z2 = xsum + (size_t)(i + 2) * ng;
        const int32_t *z3 = xsum + (size_t)(i + 3) * ng;
        float *y0 = y + (size_t)(i + 0) * rows;
        float *y1 = y + (size_t)(i + 1) * rows;
        float *y2 = y + (size_t)(i + 2) * rows;
        float *y3 = y + (size_t)(i + 3) * rows;
        for (int r = n0; r < n1; r++) {
            const uint8_t *wp = l->q + (size_t)r * row_bytes;
            const float *ws = l->s + (size_t)r * ng;
            float32x4_t acc = vdupq_n_f32(l->bias ? l->bias[r] : 0.0f);
            for (int gg = 0; gg < ng; gg++) {
                int off = gg * 64;
                uint8x16_t raw0 = vld1q_u8(wp + gg * 32);
                uint8x16_t raw1 = vld1q_u8(wp + gg * 32 + 16);
                int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask));
                int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask));
                int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                a0 = vdotq_s32(a0, we0, vld1q_s8(q0 + off));
                a0 = vdotq_s32(a0, we1, vld1q_s8(q0 + off + 16));
                a0 = vdotq_s32(a0, wo0, vld1q_s8(q0 + off + 32));
                a0 = vdotq_s32(a0, wo1, vld1q_s8(q0 + off + 48));

                a1 = vdotq_s32(a1, we0, vld1q_s8(q1 + off));
                a1 = vdotq_s32(a1, we1, vld1q_s8(q1 + off + 16));
                a1 = vdotq_s32(a1, wo0, vld1q_s8(q1 + off + 32));
                a1 = vdotq_s32(a1, wo1, vld1q_s8(q1 + off + 48));

                a2 = vdotq_s32(a2, we0, vld1q_s8(q2 + off));
                a2 = vdotq_s32(a2, we1, vld1q_s8(q2 + off + 16));
                a2 = vdotq_s32(a2, wo0, vld1q_s8(q2 + off + 32));
                a2 = vdotq_s32(a2, wo1, vld1q_s8(q2 + off + 48));

                a3 = vdotq_s32(a3, we0, vld1q_s8(q3 + off));
                a3 = vdotq_s32(a3, we1, vld1q_s8(q3 + off + 16));
                a3 = vdotq_s32(a3, wo0, vld1q_s8(q3 + off + 32));
                a3 = vdotq_s32(a3, wo1, vld1q_s8(q3 + off + 48));

                int32x4_t d4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                int32x4_t zv = {z0[gg], z1[gg], z2[gg], z3[gg]};
                float32x4_t df = vcvtq_f32_s32(vmlsq_n_s32(d4, zv, 8));
                float32x4_t sv = {s0[gg], s1[gg], s2[gg], s3[gg]};
                acc = vfmaq_f32(acc, df, vmulq_n_f32(sv, ws[gg]));
            }
            y0[r] = vgetq_lane_f32(acc, 0);
            y1[r] = vgetq_lane_f32(acc, 1);
            y2[r] = vgetq_lane_f32(acc, 2);
            y3[r] = vgetq_lane_f32(acc, 3);
        }
    }

    for (; i < m; i++) {
        const int8_t *qi = xq + (size_t)i * k_pad;
        const float *si = xs + (size_t)i * ng;
        const int32_t *zi = xsum + (size_t)i * ng;
        float *yi = y + (size_t)i * rows;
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
            float32x4_t acc = l->bias ? vld1q_f32(l->bias + r) : vdupq_n_f32(0.0f);
            for (int gg = 0; gg < ng; gg++) {
                int off = gg * 64;
                int8x16_t xe0 = vld1q_s8(qi + off);
                int8x16_t xe1 = vld1q_s8(qi + off + 16);
                int8x16_t xo0 = vld1q_s8(qi + off + 32);
                int8x16_t xo1 = vld1q_s8(qi + off + 48);
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
                uint8x16_t r0a = vld1q_u8(w0 + gg * 32), r0b = vld1q_u8(w0 + gg * 32 + 16);
                uint8x16_t r1a = vld1q_u8(w1 + gg * 32), r1b = vld1q_u8(w1 + gg * 32 + 16);
                uint8x16_t r2a = vld1q_u8(w2 + gg * 32), r2b = vld1q_u8(w2 + gg * 32 + 16);
                uint8x16_t r3a = vld1q_u8(w3 + gg * 32), r3b = vld1q_u8(w3 + gg * 32 + 16);
                a0 = vdotq_s32(vdotq_s32(a0, vreinterpretq_s8_u8(vandq_u8(r0a, mask)), xe0),
                               vreinterpretq_s8_u8(vshrq_n_u8(r0a, 4)), xo0);
                a0 = vdotq_s32(vdotq_s32(a0, vreinterpretq_s8_u8(vandq_u8(r0b, mask)), xe1),
                               vreinterpretq_s8_u8(vshrq_n_u8(r0b, 4)), xo1);
                a1 = vdotq_s32(vdotq_s32(a1, vreinterpretq_s8_u8(vandq_u8(r1a, mask)), xe0),
                               vreinterpretq_s8_u8(vshrq_n_u8(r1a, 4)), xo0);
                a1 = vdotq_s32(vdotq_s32(a1, vreinterpretq_s8_u8(vandq_u8(r1b, mask)), xe1),
                               vreinterpretq_s8_u8(vshrq_n_u8(r1b, 4)), xo1);
                a2 = vdotq_s32(vdotq_s32(a2, vreinterpretq_s8_u8(vandq_u8(r2a, mask)), xe0),
                               vreinterpretq_s8_u8(vshrq_n_u8(r2a, 4)), xo0);
                a2 = vdotq_s32(vdotq_s32(a2, vreinterpretq_s8_u8(vandq_u8(r2b, mask)), xe1),
                               vreinterpretq_s8_u8(vshrq_n_u8(r2b, 4)), xo1);
                a3 = vdotq_s32(vdotq_s32(a3, vreinterpretq_s8_u8(vandq_u8(r3a, mask)), xe0),
                               vreinterpretq_s8_u8(vshrq_n_u8(r3a, 4)), xo0);
                a3 = vdotq_s32(vdotq_s32(a3, vreinterpretq_s8_u8(vandq_u8(r3b, mask)), xe1),
                               vreinterpretq_s8_u8(vshrq_n_u8(r3b, 4)), xo1);
                int32x4_t d4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                float32x4_t dv = vcvtq_f32_s32(vsubq_s32(d4, vdupq_n_s32(8 * zi[gg])));
                float32x4_t wsv = {ws0[gg], ws1[gg], ws2[gg], ws3[gg]};
                acc = vfmaq_f32(acc, dv, vmulq_n_f32(wsv, si[gg]));
            }
            vst1q_f32(yi + r, acc);
        }
        for (; r < n1; r++) {
            const uint8_t *wp = l->q + (size_t)r * row_bytes;
            const float *ws = l->s + (size_t)r * ng;
            float acc = l->bias ? l->bias[r] : 0.0f;
            for (int gg = 0; gg < ng; gg++) {
                acc += (float)tv_dot_i4g64_neon_dotprod(wp + gg * 32, qi + gg * 64, zi[gg]) * (ws[gg] * si[gg]);
            }
            yi[r] = acc;
        }
    }
}

#else

int tv_compiled_dotprod_available(void) { return 0; }

int32_t tv_dot_i4g64_neon_dotprod(const uint8_t *wp, const int8_t *xq, int32_t xsum) {
    (void)wp;
    (void)xq;
    (void)xsum;
    return 0;
}

void tv_linear_i4g64_neon_dotprod(const tv_linear *l, const int8_t *xq, const float *xs, const int32_t *xsum, float *y,
                                  int m, int n0, int n1) {
    (void)l;
    (void)xq;
    (void)xs;
    (void)xsum;
    (void)y;
    (void)m;
    (void)n0;
    (void)n1;
}

#endif
