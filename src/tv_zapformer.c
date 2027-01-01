#include "tv_internal.h"

#if defined(TV_FORCE_SCALAR)
/* Portable C11 only */
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX2__)
#include <immintrin.h>
#define TV_ZAP_AVX2 1
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define TV_ZAP_NEON 1
#endif

#define TV_ZAP_FW 19
#define TV_ZAP_C3 128
#define TV_ZAP_FREQS 64

static inline float zap_dot_f32(const float *a, const float *b, int n) {
    int i = 0;
#if defined(TV_ZAP_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    float acc = _mm_cvtss_f32(lo);
#elif defined(TV_ZAP_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    s0 = vaddq_f32(s0, s1);
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float acc = vaddvq_f32(s0);
#else
    float acc = 0.0f;
#endif
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
}

static inline void zap_fmadd_vec(float *dst, const float *a, const float *b, int n) {
    int i = 0;
#if defined(TV_ZAP_AVX2)
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        d = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), d);
        _mm256_storeu_ps(dst + i, d);
    }
#elif defined(TV_ZAP_NEON)
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vld1q_f32(dst + i);
        d = vfmaq_f32(d, vld1q_f32(a + i), vld1q_f32(b + i));
        vst1q_f32(dst + i, d);
    }
#endif
    for (; i < n; i++) dst[i] += a[i] * b[i];
}

static inline void zap_axpy_f32(float *dst, float alpha, const float *src, int n) {
    int i = 0;
#if defined(TV_ZAP_AVX2)
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
#elif defined(TV_ZAP_NEON)
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vld1q_f32(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] += alpha * src[i];
}

static void add_inplace(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] += b[i];
}

static void rms_norm_apply(const tv_rms_norm *n, float *x, int rows, int d) {
    float inv_d = 1.0f / (float)d;
    for (int r = 0; r < rows; r++) {
        float *row = x + (size_t)r * d;
        float s = zap_dot_f32(row, row, d);
        float mult = n->scale / sqrtf(s * inv_d + n->eps2);
        for (int c = 0; c < d; c++) row[c] *= mult;
    }
}

static void cseq_norm_apply(const tv_cseq_norm *n, float *x, int rows, int d) {
    float inv_d = 1.0f / (float)d;
    float run = n->ballast_sum;
    for (int t = 0; t < rows; t++) {
        float *row = x + (size_t)t * d;
        float s = zap_dot_f32(row, row, d);
        run += s * inv_d;
        float len = n->ballast_frames + (float)(t + 1);
        float mult = n->scale * sqrtf(len / (run > 1e-12f ? run : 1e-12f)) + n->offset;
        for (int c = 0; c < d; c++) {
            float v = row[c] * mult;
            if (v > 5.0f) v = 5.0f;
            if (v < -5.0f) v = -5.0f;
            row[c] = v;
        }
    }
}

/* 3x3 conv with optional freq pad, then Swash. Layout: t x f x c, row-major.
 * Tiled along time (TB=16) so im2col stays L2-resident and transient RSS is <1 MB. */
static float *conv3_swash(const float *x, int t, int f, int cin, const tv_linear *lin, int st, int sf, int pf, int pad,
                          tv_pool *pool, int *out_t, int *out_f) {
    int to = (t - 3) / st + 1;
    int fo = (f + 2 * pf - 3) / sf + 1;
    int n = lin->rows;
    if (to <= 0 || fo <= 0) {
        *out_t = 0;
        *out_f = 0;
        return NULL;
    }
    int k = 9 * cin;
    int tb = 16;
    if (tb > to) tb = to;
    float *col = (float *)tv_malloc((size_t)tb * fo * k * sizeof(float));
    float *y = (float *)tv_malloc((size_t)(to + 2 * pad) * fo * n * sizeof(float));
    if (pad > 0) {
        memset(y, 0, (size_t)pad * fo * n * sizeof(float));
        memset(y + (size_t)(to + pad) * fo * n, 0, (size_t)pad * fo * n * sizeof(float));
    }
    for (int i0 = 0; i0 < to; i0 += tb) {
        int ti = to - i0 < tb ? to - i0 : tb;
        for (int di = 0; di < ti; di++) {
            int i = i0 + di;
            for (int j = 0; j < fo; j++) {
                float *row = col + ((size_t)di * fo + j) * k;
                for (int a = 0; a < 3; a++) {
                    int tt = i * st + a;
                    for (int b = 0; b < 3; b++) {
                        int ff = j * sf + b - pf;
                        float *d = row + (a * 3 + b) * cin;
                        if (ff >= 0 && ff < f && tt >= 0 && tt < t) {
                            memcpy(d, x + ((size_t)tt * f + ff) * cin, (size_t)cin * sizeof(float));
                        } else {
                            memset(d, 0, (size_t)cin * sizeof(float));
                        }
                    }
                }
            }
        }
        float *yout = y + (size_t)(pad + i0) * fo * n;
        tv_linear_apply(lin, col, ti * fo, yout, pool);
        tv_swash(yout, (size_t)ti * fo * n);
    }
    free(col);
    *out_t = to;
    *out_f = fo;
    return y;
}

static int zap_embed_forward(const tv_zap_embed *e, const float *feats, int t, tv_pool *pool, float **out,
                             int *out_tc) {
    if (t < 3) return 0;
    int t0_all = t - 2;
    if (t0_all < 3) return 0;
    int t1_all = (t0_all - 3) / 2 + 1;
    if (t1_all < 3) return 0;
    int t2_all = t1_all - 2;
    if (t2_all <= 6) return 0;
    int tc = t2_all - 6;
    int row = TV_ZAP_FW * TV_ZAP_C3;
    float *emb = (float *)tv_malloc((size_t)tc * e->out.rows * sizeof(float));
    int tc_tile = 64;
    if (tc_tile > tc) tc_tile = tc;
    int tb = 16;
    if (tb > tc_tile) tb = tc_tile;
    float *y = (float *)tv_malloc((size_t)tb * row * sizeof(float));
    float *h = (float *)tv_malloc((size_t)tb * TV_ZAP_FW * e->pw1.rows * sizeof(float));
    float *zb = (float *)tv_malloc((size_t)tb * row * sizeof(float));
    float *rows_tile = (float *)tv_malloc((size_t)(tc_tile + 6) * row * sizeof(float));

    for (int tile0 = 0; tile0 < tc; tile0 += tc_tile) {
        int tile_n = tc - tile0 < tc_tile ? tc - tile0 : tc_tile;
        int c2_lo = tile0 > 3 ? tile0 - 3 : 0;
        int c2_hi = tile0 + tile_n + 3 < t2_all ? tile0 + tile_n + 3 : t2_all;
        int pad_l = tile0 < 3 ? 3 - tile0 : 0;
        int pad_r = (tile0 + tile_n + 3 > t2_all) ? (tile0 + tile_n + 3 - t2_all) : 0;
        int x1_lo = c2_lo;
        int x1_hi = c2_hi + 2;
        int x0_lo = 2 * x1_lo;
        int x0_hi = 2 * (x1_hi - 1) + 3;
        int in_len = x0_hi - x0_lo + 2;

        int t0, f0, t1, f1, t2, f2;
        float *x0 = conv3_swash(feats + (size_t)x0_lo * TV_FBANK_BINS, in_len, TV_FBANK_BINS, 1, &e->c0, 1, 1, 1, 0,
                                pool, &t0, &f0);
        if (!x0) {
            free(rows_tile);
            free(zb);
            free(h);
            free(y);
            free(emb);
            return 0;
        }
        float *x1 = conv3_swash(x0, t0, f0, 16, &e->c1, 2, 2, 0, 0, pool, &t1, &f1);
        free(x0);
        if (!x1) {
            free(rows_tile);
            free(zb);
            free(h);
            free(y);
            free(emb);
            return 0;
        }
        float *c2 = conv3_swash(x1, t1, f1, 64, &e->c2, 1, 2, 0, 0, pool, &t2, &f2);
        free(x1);
        if (!c2) {
            free(rows_tile);
            free(zb);
            free(h);
            free(y);
            free(emb);
            return 0;
        }
        if (pad_l > 0) memset(rows_tile, 0, (size_t)pad_l * row * sizeof(float));
        memcpy(rows_tile + (size_t)pad_l * row, c2, (size_t)t2 * row * sizeof(float));
        if (pad_r > 0) memset(rows_tile + (size_t)(pad_l + t2) * row, 0, (size_t)pad_r * row * sizeof(float));
        free(c2);

        for (int sub = 0; sub < tile_n; sub += tb) {
            int ti = tile_n - sub < tb ? tile_n - sub : tb;
            for (int di = 0; di < ti; di++) {
                int i = sub + di;
                float *yi = y + (size_t)di * row;
                for (int f = 0; f < TV_ZAP_FW; f++) {
                    float *a = yi + f * TV_ZAP_C3;
                    memcpy(a, e->dw_b, (size_t)TV_ZAP_C3 * sizeof(float));
                    int f0s = 3 - f;
                    if (f0s < 0) f0s = 0;
                    int f1s = 7;
                    if (TV_ZAP_FW + 3 - f < f1s) f1s = TV_ZAP_FW + 3 - f;
                    for (int dt = 0; dt < 7; dt++) {
                        for (int df = f0s; df < f1s; df++) {
                            int ff = f + df - 3;
                            const float *w = e->dw_w + (size_t)(dt * 7 + df) * TV_ZAP_C3;
                            const float *xv = rows_tile + ((size_t)(i + dt) * TV_ZAP_FW + ff) * TV_ZAP_C3;
                            zap_fmadd_vec(a, w, xv, TV_ZAP_C3);
                        }
                    }
                }
            }
            int m_rows = ti * TV_ZAP_FW;
            tv_linear_apply(&e->pw1, y, m_rows, h, pool);
            tv_swash(h, (size_t)m_rows * e->pw1.rows);
            tv_linear_apply(&e->pw2, h, m_rows, zb, pool);
            add_inplace(zb, rows_tile + (size_t)(3 + sub) * row, ti * row);
            tv_linear_apply(&e->out, zb, ti, emb + (size_t)(tile0 + sub) * e->out.rows, pool);
        }
    }
    free(rows_tile);
    free(zb);
    free(h);
    free(y);
    for (int i = 0; i < tc * e->out.rows; i++) emb[i] *= 0.15f;
    *out = emb;
    *out_tc = tc;
    return 1;
}

static float *angular_freq_basis(int max_neg, int max_pos) {
    const double low = 0.001;
    double lo = log(low);
    double hi = log(1.0 + low);
    double freqs[TV_ZAP_FREQS];
    freqs[0] = 0.0;
    for (int k = 1; k < TV_ZAP_FREQS; k++) {
        double a = lo + (hi - lo) * (double)k / (double)(TV_ZAP_FREQS - 1);
        freqs[k] = 3.14159265358979323846 * (exp(a) - low);
    }
    double wl[TV_ZAP_FREQS], wr[TV_ZAP_FREQS], sf[TV_ZAP_FREQS];
    for (int k = 0; k < TV_ZAP_FREQS; k++) {
        wl[k] = (k == 0) ? freqs[1] - freqs[0] : freqs[k] - freqs[k - 1];
        wr[k] = (k + 1 == TV_ZAP_FREQS) ? freqs[TV_ZAP_FREQS - 1] - freqs[TV_ZAP_FREQS - 2] : freqs[k + 1] - freqs[k];
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }
    int n_lags = max_neg + max_pos + 1;
    int nf2 = 2 * TV_ZAP_FREQS;
    float *basis = (float *)tv_calloc((size_t)n_lags * nf2, sizeof(float));
    int zero = max_neg;
    for (int k = 0; k < TV_ZAP_FREQS; k++) basis[zero * nf2 + k] = 1.0f;
    int max_d = max_neg > max_pos ? max_neg : max_pos;
    for (int d = 1; d <= max_d; d++) {
        double dt = (double)d;
        double t2 = dt * dt;
        int has_pos = d <= max_pos;
        int has_neg = d <= max_neg;
        int pos = (zero + d) * nf2;
        int neg = (zero - d) * nf2;
        for (int k = 0; k < TV_ZAP_FREQS; k++) {
            double c = freqs[k];
            double ang = c * dt;
            double ang_r = (c - wr[k]) * dt;
            double ang_l = (c + wl[k]) * dt;
            double inv_sf = 1.0 / sf[k];
            float re =
                (float)((((cos(ang) - cos(ang_r)) / (wr[k] * t2) + (cos(ang) - cos(ang_l)) / (wl[k] * t2)) * inv_sf));
            float im =
                (float)((((sin(ang) - sin(ang_r)) / (wr[k] * t2) + (sin(ang) - sin(ang_l)) / (wl[k] * t2)) * inv_sf));
            if (has_pos) {
                basis[pos + k] = re;
                basis[pos + TV_ZAP_FREQS + k] = im;
            }
            if (has_neg) {
                basis[neg + k] = re;
                basis[neg + TV_ZAP_FREQS + k] = -im;
            }
        }
    }
    return basis;
}

static void zap_ffn_forward(const tv_zap_ffn *ff, const float *x, int t, tv_pool *pool, float *y) {
    int hid = ff->in_proj.rows;
    int din = ff->in_proj.cols;
    int dout = ff->out_proj.rows;
    int tb = t < 128 ? t : 128;
    float *h = (float *)tv_malloc((size_t)tb * hid * sizeof(float));
    for (int i0 = 0; i0 < t; i0 += tb) {
        int ti = t - i0 < tb ? t - i0 : tb;
        tv_linear_apply(&ff->in_proj, x + (size_t)i0 * din, ti, h, pool);
        tv_silu(h, (size_t)ti * hid);
        tv_linear_apply(&ff->out_proj, h, ti, y + (size_t)i0 * dout, pool);
    }
    free(h);
}

static void zap_ffn_add(const tv_zap_ffn *ff, float *x, int t, tv_pool *pool) {
    int hid = ff->in_proj.rows;
    int din = ff->in_proj.cols;
    int dout = ff->out_proj.rows;
    int tb = t < 128 ? t : 128;
    float *h = (float *)tv_malloc((size_t)tb * hid * sizeof(float));
    float *yt = (float *)tv_malloc((size_t)tb * dout * sizeof(float));
    for (int i0 = 0; i0 < t; i0 += tb) {
        int ti = t - i0 < tb ? t - i0 : tb;
        tv_linear_apply(&ff->in_proj, x + (size_t)i0 * din, ti, h, pool);
        tv_silu(h, (size_t)ti * hid);
        tv_linear_apply(&ff->out_proj, h, ti, yt, pool);
        add_inplace(x + (size_t)i0 * dout, yt, ti * dout);
    }
    free(yt);
    free(h);
}

static void zap_conv_add(const tv_zap_conv *cv, float *x, int t, tv_pool *pool) {
    int d = cv->dim, k = cv->kernel, left = k - 1;
    float *x_part = (float *)tv_malloc((size_t)t * d * sizeof(float));
    float *y_gate = (float *)tv_malloc((size_t)t * d * sizeof(float));
    int tb = t < 128 ? t : 128;
    float *xs = (float *)tv_malloc((size_t)tb * d * sizeof(float));
    float *xy = (float *)tv_malloc((size_t)tb * 2 * d * sizeof(float));
    for (int i0 = 0; i0 < t; i0 += tb) {
        int ti = t - i0 < tb ? t - i0 : tb;
        const float *xb = x + (size_t)i0 * d;
        for (int i = 0; i < ti * d; i++) xs[i] = xb[i] * 3.0f;
        tv_linear_apply(&cv->in_proj, xs, ti, xy, pool);
        for (int di = 0; di < ti; di++) {
            memcpy(x_part + (size_t)(i0 + di) * d, xy + (size_t)di * 2 * d, (size_t)d * sizeof(float));
            memcpy(y_gate + (size_t)(i0 + di) * d, xy + (size_t)di * 2 * d + d, (size_t)d * sizeof(float));
        }
    }
    free(xy);
    free(xs);
    tv_sigmoid_inplace(y_gate, (size_t)t * d);
    float *h = (float *)tv_malloc((size_t)t * d * sizeof(float));
    float *cumsum = (float *)tv_calloc((size_t)d, sizeof(float));
    for (int i = 0; i < t; i++) {
        const float *cur = x_part + (size_t)i * d;
        add_inplace(cumsum, cur, d);
        float inv_n = 1.0f / (float)(i + 1);
        float *dst = h + (size_t)i * d;
        memset(dst, 0, (size_t)d * sizeof(float));
        int j0 = left > i ? left - i : 0;
        for (int j = j0; j < k; j++) {
            int ti = i + j - left;
            zap_fmadd_vec(dst, cv->dw_w + (size_t)j * d, x_part + (size_t)ti * d, d);
        }
        const float *yg = y_gate + (size_t)i * d;
        for (int c = 0; c < d; c++) dst[c] = (dst[c] + cumsum[c] * inv_n * cv->wm_w[c]) * yg[c];
    }
    free(cumsum);
    free(x_part);
    free(y_gate);
    tv_silu(h, (size_t)t * d);
    float *ot = (float *)tv_malloc((size_t)tb * d * sizeof(float));
    for (int i0 = 0; i0 < t; i0 += tb) {
        int ti = t - i0 < tb ? t - i0 : tb;
        tv_linear_apply(&cv->out_proj, h + (size_t)i0 * d, ti, ot, pool);
        add_inplace(x + (size_t)i0 * d, ot, ti * d);
    }
    free(ot);
    free(h);
}

static void zap_attn_add(const tv_zap_attn *at, const float *x_qkp, float *x_vg, int t, int dim, const float *basis,
                         int max_neg, int n_lags, int chunk_s, int left_chunks, tv_pool *pool) {
    int h = at->heads, qd = at->qd, pd = at->pd, vd = at->vd;
    int qdim = h * qd, vdim = h * vd;
    int qkp_dim = 2 * qdim + h * pd;
    int nf2 = 2 * TV_ZAP_FREQS;

    int tb = t < 128 ? t : 128;
    float *qkp = (float *)tv_malloc((size_t)t * qkp_dim * sizeof(float));
    float *xq = (float *)tv_malloc((size_t)tb * dim * sizeof(float));
    for (int i0 = 0; i0 < t; i0 += tb) {
        int ti = t - i0 < tb ? t - i0 : tb;
        memcpy(xq, x_qkp + (size_t)i0 * dim, (size_t)ti * dim * sizeof(float));
        rms_norm_apply(&at->in_norm, xq, ti, dim);
        tv_linear_apply(&at->qkp_in_proj, xq, ti, qkp + (size_t)i0 * qkp_dim, pool);
    }
    free(xq);

    /* rwb = rel_w @ basis.T : (h*pd) x n_lags */
    int hpd = h * pd;
    float *rwb = (float *)tv_malloc((size_t)hpd * n_lags * sizeof(float));
    for (int r = 0; r < hpd; r++) {
        const float *w = at->rel_w + (size_t)r * nf2;
        float *dst = rwb + (size_t)r * n_lags;
        for (int lag = 0; lag < n_lags; lag++) {
            dst[lag] = zap_dot_f32(w, basis + (size_t)lag * nf2, nf2);
        }
    }

    float *v_all = (float *)tv_malloc((size_t)t * vdim * sizeof(float));
    float *g_out = (float *)tv_malloc((size_t)t * vdim * sizeof(float));
    float *vg = (float *)tv_malloc((size_t)tb * 3 * vdim * sizeof(float));
    for (int i0 = 0; i0 < t; i0 += tb) {
        int ti = t - i0 < tb ? t - i0 : tb;
        tv_linear_apply(&at->vg_in_proj, x_vg + (size_t)i0 * dim, ti, vg, pool);
        for (int di = 0; di < ti; di++) {
            const float *src = vg + (size_t)di * 3 * vdim;
            float *v = v_all + (size_t)(i0 + di) * vdim;
            float *go = g_out + (size_t)(i0 + di) * vdim;
            for (int c = 0; c < vdim; c++) {
                float gin = tv_sigmoid(src[vdim + c]);
                v[c] = src[c] * gin;
                go[c] = tv_sigmoid(src[2 * vdim + c]);
            }
        }
    }
    free(vg);

    /* Fused windowed attention per head and row:
     * Only computes QK, positional bias, softmax, and WV over [lo_j, hi_j),
     * avoiding O(t^2) buffers and masked subnormal multiplies. */
    float k_scale = 1.0f / sqrtf((float)qd);
    float *out_v = (float *)tv_malloc((size_t)tb * vdim * sizeof(float));
    float *ot = (float *)tv_malloc((size_t)tb * dim * sizeof(float));
    float *srow = (float *)tv_malloc((size_t)t * sizeof(float));
    float *q_scaled = (float *)tv_malloc((size_t)qd * sizeof(float));
    float *cumsum = (float *)tv_calloc((size_t)vdim, sizeof(float));
    for (int i0 = 0; i0 < t; i0 += tb) {
        int ti = t - i0 < tb ? t - i0 : tb;
        memset(out_v, 0, (size_t)ti * vdim * sizeof(float));
        for (int hi = 0; hi < h; hi++) {
            const float *rwb_h = rwb + (size_t)hi * pd * n_lags;
            int q_off = hi * qd;
            int k_off = qdim + hi * qd;
            int p_off = 2 * qdim + hi * pd;
            int v_off = hi * vd;
            for (int di = 0; di < ti; di++) {
                int i = i0 + di;
                int lo_j = 0, hi_j = t;
                if (chunk_s > 0) {
                    int tc = i / chunk_s;
                    int lo_c = tc - left_chunks;
                    if (lo_c < 0) lo_c = 0;
                    lo_j = lo_c * chunk_s;
                    hi_j = (tc + 1) * chunk_s;
                    if (hi_j > t) hi_j = t;
                }
                int span = hi_j - lo_j;
                const float *qrow = qkp + (size_t)i * qkp_dim;
                for (int c = 0; c < qd; c++) q_scaled[c] = qrow[q_off + c] * k_scale;
                for (int j = 0; j < span; j++) {
                    const float *krow = qkp + (size_t)(lo_j + j) * qkp_dim + k_off;
                    srow[j] = zap_dot_f32(q_scaled, krow, qd);
                }
                const float *prow = qrow + p_off;
                int lag0 = max_neg + (lo_j - i);
                for (int c = 0; c < pd; c++) {
                    zap_axpy_f32(srow, prow[c], rwb_h + (size_t)c * n_lags + lag0, span);
                }
                tv_softmax_inplace(srow, (size_t)span);
                float *dst = out_v + (size_t)di * vdim + v_off;
                for (int j = 0; j < span; j++) {
                    zap_axpy_f32(dst, srow[j], v_all + (size_t)(lo_j + j) * vdim + v_off, vd);
                }
            }
        }
        for (int di = 0; di < ti; di++) {
            int i = i0 + di;
            float inv_n = 1.0f / (float)(i + 1);
            const float *vi = v_all + (size_t)i * vdim;
            float *oi = out_v + (size_t)di * vdim;
            const float *gi = g_out + (size_t)i * vdim;
            for (int c = 0; c < vdim; c++) {
                cumsum[c] += vi[c];
                oi[c] = (oi[c] + cumsum[c] * inv_n * at->wm_w[c]) * gi[c];
            }
        }
        tv_linear_apply(&at->out_proj, out_v, ti, ot, pool);
        add_inplace(x_vg + (size_t)i0 * dim, ot, ti * dim);
    }
    free(cumsum);
    free(q_scaled);
    free(srow);
    free(ot);
    free(out_v);
    free(qkp);
    free(rwb);
    free(v_all);
    free(g_out);
}

static void zap_layer_forward(tv_zap_layer *ly, float *src, int t, int dim, const float *basis, int max_neg, int n_lags,
                              int chunk_s, int left_chunks, tv_pool *pool) {
    float *orig = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    memcpy(orig, src, (size_t)t * dim * sizeof(float));
    zap_ffn_add(&ly->ff1, src, t, pool);
    zap_attn_add(&ly->attn, orig, src, t, dim, basis, max_neg, n_lags, chunk_s, left_chunks, pool);
    if (ly->has_conv) {
        zap_conv_add(&ly->conv, src, t, pool);
        zap_ffn_add(&ly->ff2, src, t, pool);
    }
    for (int i = 0; i < t * dim; i++) src[i] = orig[i] + 0.25f * (src[i] - orig[i]);
    cseq_norm_apply(&ly->norm, src, t, dim);
    free(orig);
}

static void zap_proj_t_add(const tv_linear *proj, const float *bypass, int t, float *x_full) {
    int dim = proj->rows;
    int full_dim = proj->cols;
    const float *w = proj->f32;
    for (int i = 0; i < t; i++) {
        const float *bi = bypass + (size_t)i * dim;
        float *xi = x_full + (size_t)i * full_dim;
        for (int r = 0; r < dim; r++) {
            zap_axpy_f32(xi, bi[r], w + (size_t)r * full_dim, full_dim);
        }
    }
}

static void zap_stack_forward(tv_zap_stack *st, float *x_full, int t_pad, int d0, int chunk_size, int left_chunks,
                              tv_pool *pool) {
    int t = t_pad / st->ds;
    int full_dim = d0 * st->ds;
    int dim = st->dim;
    int chunk_s = (chunk_size >= st->ds) ? chunk_size / st->ds : 0;
    float *src = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    tv_linear_apply(&st->proj, x_full, t, src, pool);
    float *bypass = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    float r0 = st->residual_scales[0];
    for (int i = 0; i < t * dim; i++) {
        bypass[i] = r0 * src[i];
        src[i] *= st->input_scale;
    }
    int max_neg = t - 1;
    int max_pos = t - 1;
    if (chunk_s > 0) {
        int lim_neg = (left_chunks + 1) * chunk_s - 1;
        int lim_pos = chunk_s - 1;
        if (lim_neg < max_neg) max_neg = lim_neg;
        if (lim_pos < max_pos) max_pos = lim_pos;
    }
    int n_lags = max_neg + max_pos + 1;
    float *basis = angular_freq_basis(max_neg, max_pos);
    for (int l = 0; l < st->n_layers; l++) {
        zap_layer_forward(&st->layers[l], src, t, dim, basis, max_neg, n_lags, chunk_s, left_chunks, pool);
        float rl = st->residual_scales[l + 1];
        for (int i = 0; i < t * dim; i++) bypass[i] += rl * src[i];
    }
    free(src);
    free(basis);
    (void)full_dim;
    zap_proj_t_add(&st->proj, bypass, t, x_full);
    free(bypass);
}

float *tv_zap_encode(const tinyasr_models *m, const float *feats, int t, int lang, int chunk_size, int left_frames,
                     int *out_te) {
    *out_te = 0;
    if (!m || !m->is_zap || t < 7) return NULL;
    float *e = NULL;
    int tc = 0;
    if (!zap_embed_forward(&m->zap.embed, feats, t, m->pool, &e, &tc) || tc <= 0) {
        free(e);
        return NULL;
    }
    int d0 = m->zap.d0;
    const float *lv = m->lang_vec[lang];
    for (int i = 0; i < tc; i++) add_inplace(e + (size_t)i * d0, lv, d0);

    int t_pad = ((tc + m->zap.ds_max - 1) / m->zap.ds_max) * m->zap.ds_max;
    if (t_pad > tc) {
        e = (float *)tv_xrealloc(e, (size_t)t_pad * d0 * sizeof(float));
        for (int i = tc; i < t_pad; i++) {
            memcpy(e + (size_t)i * d0, e + (size_t)(tc - 1) * d0, (size_t)d0 * sizeof(float));
        }
    }
    int left_chunks = (chunk_size > 0) ? left_frames / chunk_size : 0;
    for (int s = 0; s < m->zap.n_stacks; s++) {
        zap_stack_forward(&m->zap.stacks[s], e, t_pad, d0, chunk_size, left_chunks, m->pool);
    }
    int t_out = (tc + m->zap.out_ds - 1) / m->zap.out_ds;
    int enc_dim = m->zap.enc_dim;
    rms_norm_apply(&m->zap.out_norm, e, t_out, enc_dim);
    *out_te = t_out;
    return e;
}

void tv_zap_free(tv_zapformer *z) {
    if (!z) return;
    tv_linear_free(&z->embed.c0);
    tv_linear_free(&z->embed.c1);
    tv_linear_free(&z->embed.c2);
    free(z->embed.dw_w);
    free(z->embed.dw_b);
    tv_linear_free(&z->embed.pw1);
    tv_linear_free(&z->embed.pw2);
    tv_linear_free(&z->embed.out);
    if (z->stacks) {
        for (int s = 0; s < z->n_stacks; s++) {
            tv_zap_stack *st = &z->stacks[s];
            tv_linear_free(&st->proj);
            free(st->residual_scales);
            for (int l = 0; l < st->n_layers; l++) {
                tv_zap_layer *ly = &st->layers[l];
                tv_linear_free(&ly->ff1.in_proj);
                tv_linear_free(&ly->ff1.out_proj);
                tv_linear_free(&ly->attn.qkp_in_proj);
                tv_linear_free(&ly->attn.vg_in_proj);
                tv_linear_free(&ly->attn.out_proj);
                free(ly->attn.rel_w);
                free(ly->attn.wm_w);
                if (ly->has_conv) {
                    tv_linear_free(&ly->conv.in_proj);
                    tv_linear_free(&ly->conv.out_proj);
                    free(ly->conv.dw_w);
                    free(ly->conv.wm_w);
                    tv_linear_free(&ly->ff2.in_proj);
                    tv_linear_free(&ly->ff2.out_proj);
                }
            }
            free(st->layers);
        }
        free(z->stacks);
    }
    memset(z, 0, sizeof(*z));
}

/* ---------- Stateful chunk-by-chunk Zapformer streaming ---------- */
typedef struct {
    float *k_cache; /* left_s * qdim */
    float *v_cache; /* left_s * vdim */
    float *wm_cumsum; /* vdim */
    float *rwb; /* (heads * pd) * n_lags (precomputed once) */
    float *conv_cache; /* (kernel - 1) * dim */
    float *conv_cumsum; /* dim */
    float cseq_run;
    int cache_len;
    int wm_count;
    int conv_count;
    int cseq_count;
} tv_zap_layer_state;

typedef struct {
    int left_s;
    int chunk_s;
    int max_neg;
    int n_lags;
    int n_layers;
    tv_zap_layer_state *layers;
} tv_zap_stack_state;

struct tv_zap_stream_state {
    float *embed_cache; /* 3 * TV_ZAP_FW * TV_ZAP_C3 */
    tv_zap_stack_state *stacks;
    int n_stacks;
};

tv_zap_stream_state *tv_zap_stream_state_new(const tinyasr_models *m) {
    if (!m || !m->is_zap || m->chunk <= 0 || m->zap.ds_max <= 0 || m->zap.out_ds <= 0) return NULL;
    if ((m->chunk % m->zap.ds_max) != 0 || (m->chunk % m->zap.out_ds) != 0) return NULL;
    tv_zap_stream_state *st = (tv_zap_stream_state *)tv_calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->embed_cache = (float *)tv_calloc((size_t)3 * TV_ZAP_FW * TV_ZAP_C3, sizeof(float));
    st->n_stacks = m->zap.n_stacks;
    st->stacks = (tv_zap_stack_state *)tv_calloc((size_t)st->n_stacks, sizeof(tv_zap_stack_state));
    if (!st->embed_cache || !st->stacks) {
        tv_zap_stream_state_free(m, st);
        return NULL;
    }
    int left_chunks = m->left / m->chunk;
    int nf2 = 2 * TV_ZAP_FREQS;
    for (int s = 0; s < st->n_stacks; s++) {
        const tv_zap_stack *sk = &m->zap.stacks[s];
        tv_zap_stack_state *ss = &st->stacks[s];
        int chunk_s = m->chunk / sk->ds;
        int left_s = left_chunks * chunk_s;
        int max_neg = left_s + chunk_s - 1;
        int max_pos = chunk_s - 1;
        int n_lags = max_neg + max_pos + 1;
        ss->left_s = left_s;
        ss->chunk_s = chunk_s;
        ss->max_neg = max_neg;
        ss->n_lags = n_lags;
        ss->n_layers = sk->n_layers;
        ss->layers = (tv_zap_layer_state *)tv_calloc((size_t)sk->n_layers, sizeof(tv_zap_layer_state));
        float *basis = angular_freq_basis(max_neg, max_pos);
        if (!ss->layers || !basis) {
            free(basis);
            tv_zap_stream_state_free(m, st);
            return NULL;
        }
        for (int l = 0; l < sk->n_layers; l++) {
            const tv_zap_layer *ly = &sk->layers[l];
            tv_zap_layer_state *ls = &ss->layers[l];
            int qdim = ly->attn.heads * ly->attn.qd;
            int vdim = ly->attn.heads * ly->attn.vd;
            int hpd = ly->attn.heads * ly->attn.pd;
            if (left_s > 0) {
                ls->k_cache = (float *)tv_calloc((size_t)left_s * qdim, sizeof(float));
                ls->v_cache = (float *)tv_calloc((size_t)left_s * vdim, sizeof(float));
            }
            ls->wm_cumsum = (float *)tv_calloc((size_t)vdim, sizeof(float));
            ls->rwb = (float *)tv_malloc((size_t)hpd * n_lags * sizeof(float));
            if ((left_s > 0 && (!ls->k_cache || !ls->v_cache)) || !ls->wm_cumsum || !ls->rwb) {
                free(basis);
                tv_zap_stream_state_free(m, st);
                return NULL;
            }
            for (int r = 0; r < hpd; r++) {
                const float *w = ly->attn.rel_w + (size_t)r * nf2;
                float *dst = ls->rwb + (size_t)r * n_lags;
                for (int lag = 0; lag < n_lags; lag++) {
                    dst[lag] = zap_dot_f32(w, basis + (size_t)lag * nf2, nf2);
                }
            }
            if (ly->has_conv && ly->conv.kernel > 1) {
                ls->conv_cache = (float *)tv_calloc((size_t)(ly->conv.kernel - 1) * sk->dim, sizeof(float));
                ls->conv_cumsum = (float *)tv_calloc((size_t)sk->dim, sizeof(float));
                if (!ls->conv_cache || !ls->conv_cumsum) {
                    free(basis);
                    tv_zap_stream_state_free(m, st);
                    return NULL;
                }
            }
            ls->cseq_run = ly->norm.ballast_sum;
        }
        free(basis);
    }
    return st;
}

void tv_zap_stream_state_free(const tinyasr_models *m, tv_zap_stream_state *st) {
    (void)m;
    if (!st) return;
    free(st->embed_cache);
    if (st->stacks) {
        for (int s = 0; s < st->n_stacks; s++) {
            tv_zap_stack_state *ss = &st->stacks[s];
            if (ss->layers) {
                for (int l = 0; l < ss->n_layers; l++) {
                    free(ss->layers[l].k_cache);
                    free(ss->layers[l].v_cache);
                    free(ss->layers[l].wm_cumsum);
                    free(ss->layers[l].rwb);
                    free(ss->layers[l].conv_cache);
                    free(ss->layers[l].conv_cumsum);
                }
                free(ss->layers);
            }
        }
        free(st->stacks);
    }
    free(st);
}

static int zap_embed_chunk(const tv_zap_embed *e, const float *feats, int win_t, float *embed_cache, tv_pool *pool,
                           float **out, int *out_tc) {
    int t0, f0, t1, f1, t2, f2;
    float *x0 = conv3_swash(feats, win_t, TV_FBANK_BINS, 1, &e->c0, 1, 1, 1, 0, pool, &t0, &f0);
    if (!x0) return 0;
    float *x1 = conv3_swash(x0, t0, f0, 16, &e->c1, 2, 2, 0, 0, pool, &t1, &f1);
    free(x0);
    if (!x1) return 0;
    float *c2 = conv3_swash(x1, t1, f1, 64, &e->c2, 1, 2, 0, 0, pool, &t2, &f2);
    free(x1);
    if (!c2 || t2 <= 3) {
        free(c2);
        return 0;
    }
    int tc = t2 - 3;
    int row = TV_ZAP_FW * TV_ZAP_C3;
    float *rows = (float *)tv_malloc((size_t)(t2 + 3) * row * sizeof(float));
    memcpy(rows, embed_cache, (size_t)3 * row * sizeof(float));
    memcpy(rows + (size_t)3 * row, c2, (size_t)t2 * row * sizeof(float));
    free(c2);
    memcpy(embed_cache, rows + (size_t)tc * row, (size_t)3 * row * sizeof(float));

    float *y = (float *)tv_malloc((size_t)tc * row * sizeof(float));
    for (int i = 0; i < tc; i++) {
        float *yi = y + (size_t)i * row;
        for (int f = 0; f < TV_ZAP_FW; f++) {
            float *a = yi + f * TV_ZAP_C3;
            memcpy(a, e->dw_b, (size_t)TV_ZAP_C3 * sizeof(float));
            int f0s = 3 - f;
            if (f0s < 0) f0s = 0;
            int f1s = 7;
            if (TV_ZAP_FW + 3 - f < f1s) f1s = TV_ZAP_FW + 3 - f;
            for (int dt = 0; dt < 7; dt++) {
                for (int df = f0s; df < f1s; df++) {
                    int ff = f + df - 3;
                    const float *w = e->dw_w + (size_t)(dt * 7 + df) * TV_ZAP_C3;
                    const float *xv = rows + ((size_t)(i + dt) * TV_ZAP_FW + ff) * TV_ZAP_C3;
                    zap_fmadd_vec(a, w, xv, TV_ZAP_C3);
                }
            }
        }
    }
    int m_rows = tc * TV_ZAP_FW;
    float *h = (float *)tv_malloc((size_t)m_rows * e->pw1.rows * sizeof(float));
    float *z = (float *)tv_malloc((size_t)tc * row * sizeof(float));
    tv_linear_apply(&e->pw1, y, m_rows, h, pool);
    free(y);
    tv_swash(h, (size_t)m_rows * e->pw1.rows);
    tv_linear_apply(&e->pw2, h, m_rows, z, pool);
    free(h);
    add_inplace(z, rows + (size_t)3 * row, tc * row);
    free(rows);

    float *emb = (float *)tv_malloc((size_t)tc * e->out.rows * sizeof(float));
    tv_linear_apply(&e->out, z, tc, emb, pool);
    free(z);
    for (int i = 0; i < tc * e->out.rows; i++) emb[i] *= 0.15f;
    *out = emb;
    *out_tc = tc;
    return 1;
}

static void zap_attn_chunk(const tv_zap_attn *at, const float *x_qkp, const float *x_vg, int t, int dim,
                           tv_zap_layer_state *ls, int left_s, int max_neg, int n_lags, tv_pool *pool, float *out) {
    int h = at->heads, qd = at->qd, pd = at->pd, vd = at->vd;
    int qdim = h * qd, vdim = h * vd;
    int qkp_dim = 2 * qdim + h * pd;

    float *xq = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    memcpy(xq, x_qkp, (size_t)t * dim * sizeof(float));
    rms_norm_apply(&at->in_norm, xq, t, dim);
    float *qkp = (float *)tv_malloc((size_t)t * qkp_dim * sizeof(float));
    tv_linear_apply(&at->qkp_in_proj, xq, t, qkp, pool);
    free(xq);

    float *vg = (float *)tv_malloc((size_t)t * 3 * vdim * sizeof(float));
    tv_linear_apply(&at->vg_in_proj, x_vg, t, vg, pool);
    float *v_new = (float *)tv_malloc((size_t)t * vdim * sizeof(float));
    float *g_out = (float *)tv_malloc((size_t)t * vdim * sizeof(float));
    for (int i = 0; i < t; i++) {
        const float *src = vg + (size_t)i * 3 * vdim;
        float *v = v_new + (size_t)i * vdim;
        float *go = g_out + (size_t)i * vdim;
        for (int c = 0; c < vdim; c++) {
            float gin = tv_sigmoid(src[vdim + c]);
            v[c] = src[c] * gin;
            go[c] = tv_sigmoid(src[2 * vdim + c]);
        }
    }
    free(vg);

    float *wm = (float *)tv_malloc((size_t)t * vdim * sizeof(float));
    for (int i = 0; i < t; i++) {
        ls->wm_count++;
        float inv_n = 1.0f / (float)ls->wm_count;
        const float *vi = v_new + (size_t)i * vdim;
        float *wmi = wm + (size_t)i * vdim;
        for (int c = 0; c < vdim; c++) {
            ls->wm_cumsum[c] += vi[c];
            wmi[c] = ls->wm_cumsum[c] * inv_n * at->wm_w[c];
        }
    }

    int clen = ls->cache_len;
    int k_base = left_s - clen;
    int span = clen + t;
    float k_scale = 1.0f / sqrtf((float)qd);
    float *out_v = (float *)tv_calloc((size_t)t * vdim, sizeof(float));
    float *srow = (float *)tv_malloc((size_t)span * sizeof(float));
    float *q_scaled = (float *)tv_malloc((size_t)qd * sizeof(float));
    for (int hi = 0; hi < h; hi++) {
        const float *rwb_h = ls->rwb + (size_t)hi * pd * n_lags;
        int q_off = hi * qd;
        int k_off = qdim + hi * qd;
        int p_off = 2 * qdim + hi * pd;
        int v_off = hi * vd;
        for (int i = 0; i < t; i++) {
            const float *qrow = qkp + (size_t)i * qkp_dim;
            for (int c = 0; c < qd; c++) q_scaled[c] = qrow[q_off + c] * k_scale;
            for (int j = 0; j < clen; j++) {
                srow[j] = zap_dot_f32(q_scaled, ls->k_cache + (size_t)(k_base + j) * qdim + q_off, qd);
            }
            for (int j = 0; j < t; j++) {
                srow[clen + j] = zap_dot_f32(q_scaled, qkp + (size_t)j * qkp_dim + k_off, qd);
            }
            const float *prow = qrow + p_off;
            int lag0 = max_neg - clen - i;
            for (int c = 0; c < pd; c++) {
                zap_axpy_f32(srow, prow[c], rwb_h + (size_t)c * n_lags + lag0, span);
            }
            tv_softmax_inplace(srow, (size_t)span);
            float *dst = out_v + (size_t)i * vdim + v_off;
            for (int j = 0; j < clen; j++) {
                zap_axpy_f32(dst, srow[j], ls->v_cache + (size_t)(k_base + j) * vdim + v_off, vd);
            }
            for (int j = 0; j < t; j++) {
                zap_axpy_f32(dst, srow[clen + j], v_new + (size_t)j * vdim + v_off, vd);
            }
        }
    }
    free(q_scaled);
    free(srow);

    /* Shift K/V cache left by t and append current chunk's K/V */
    if (left_s > 0) {
        if (t < left_s) {
            int keep = left_s - t;
            memmove(ls->k_cache, ls->k_cache + (size_t)t * qdim, (size_t)keep * qdim * sizeof(float));
            memmove(ls->v_cache, ls->v_cache + (size_t)t * vdim, (size_t)keep * vdim * sizeof(float));
            for (int j = 0; j < t; j++) {
                memcpy(ls->k_cache + (size_t)(keep + j) * qdim, qkp + (size_t)j * qkp_dim + qdim,
                       (size_t)qdim * sizeof(float));
            }
            memcpy(ls->v_cache + (size_t)keep * vdim, v_new, (size_t)t * vdim * sizeof(float));
        } else {
            int off = t - left_s;
            for (int j = 0; j < left_s; j++) {
                memcpy(ls->k_cache + (size_t)j * qdim, qkp + (size_t)(off + j) * qkp_dim + qdim,
                       (size_t)qdim * sizeof(float));
            }
            memcpy(ls->v_cache, v_new + (size_t)off * vdim, (size_t)left_s * vdim * sizeof(float));
        }
        ls->cache_len += t;
        if (ls->cache_len > left_s) ls->cache_len = left_s;
    }

    for (int i = 0; i < t * vdim; i++) out_v[i] = (out_v[i] + wm[i]) * g_out[i];
    tv_linear_apply(&at->out_proj, out_v, t, out, pool);

    free(qkp);
    free(v_new);
    free(g_out);
    free(wm);
    free(out_v);
}

static void zap_conv_chunk(const tv_zap_conv *cv, const float *x, int t, tv_zap_layer_state *ls, tv_pool *pool,
                           float *out) {
    int d = cv->dim, k = cv->kernel, left = k - 1;
    float *xs = (float *)tv_malloc((size_t)t * d * sizeof(float));
    for (int i = 0; i < t * d; i++) xs[i] = x[i] * 3.0f;
    float *xy = (float *)tv_malloc((size_t)t * 2 * d * sizeof(float));
    tv_linear_apply(&cv->in_proj, xs, t, xy, pool);
    free(xs);
    float *x_ext = (float *)tv_malloc((size_t)(left + t) * d * sizeof(float));
    float *y_gate = (float *)tv_malloc((size_t)t * d * sizeof(float));
    if (left > 0) memcpy(x_ext, ls->conv_cache, (size_t)left * d * sizeof(float));
    for (int i = 0; i < t; i++) {
        memcpy(x_ext + (size_t)(left + i) * d, xy + (size_t)i * 2 * d, (size_t)d * sizeof(float));
        memcpy(y_gate + (size_t)i * d, xy + (size_t)i * 2 * d + d, (size_t)d * sizeof(float));
    }
    free(xy);
    tv_sigmoid_inplace(y_gate, (size_t)t * d);
    float *h = (float *)tv_malloc((size_t)t * d * sizeof(float));
    for (int i = 0; i < t; i++) {
        const float *cur = x_ext + (size_t)(left + i) * d;
        ls->conv_count++;
        add_inplace(ls->conv_cumsum, cur, d);
        float inv_n = 1.0f / (float)ls->conv_count;
        float *dst = h + (size_t)i * d;
        memset(dst, 0, (size_t)d * sizeof(float));
        for (int j = 0; j < k; j++) {
            zap_fmadd_vec(dst, cv->dw_w + (size_t)j * d, x_ext + (size_t)(i + j) * d, d);
        }
        const float *yg = y_gate + (size_t)i * d;
        for (int c = 0; c < d; c++) dst[c] = (dst[c] + ls->conv_cumsum[c] * inv_n * cv->wm_w[c]) * yg[c];
    }
    if (left > 0) memcpy(ls->conv_cache, x_ext + (size_t)t * d, (size_t)left * d * sizeof(float));
    free(x_ext);
    free(y_gate);
    tv_silu(h, (size_t)t * d);
    tv_linear_apply(&cv->out_proj, h, t, out, pool);
    free(h);
}

static void cseq_norm_chunk(const tv_cseq_norm *n, float *x, int rows, int d, tv_zap_layer_state *ls) {
    float inv_d = 1.0f / (float)d;
    float run = ls->cseq_run;
    int count = ls->cseq_count;
    for (int t = 0; t < rows; t++) {
        float *row = x + (size_t)t * d;
        float s = zap_dot_f32(row, row, d);
        run += s * inv_d;
        count++;
        float len = n->ballast_frames + (float)count;
        float mult = n->scale * sqrtf(len / (run > 1e-12f ? run : 1e-12f)) + n->offset;
        for (int c = 0; c < d; c++) {
            float v = row[c] * mult;
            if (v > 5.0f) v = 5.0f;
            if (v < -5.0f) v = -5.0f;
            row[c] = v;
        }
    }
    ls->cseq_run = run;
    ls->cseq_count = count;
}

float *tv_zap_encode_chunk(const tinyasr_models *m, const float *feats, int win_t, int lang, tv_zap_stream_state *st,
                           int *out_te) {
    *out_te = 0;
    if (!m || !m->is_zap || !st || win_t < 15) return NULL;
    float *e = NULL;
    int tc = 0;
    if (!zap_embed_chunk(&m->zap.embed, feats, win_t, st->embed_cache, m->pool, &e, &tc) || tc <= 0) {
        free(e);
        return NULL;
    }
    int d0 = m->zap.d0;
    const float *lv = m->lang_vec[lang];
    for (int i = 0; i < tc; i++) add_inplace(e + (size_t)i * d0, lv, d0);

    for (int s = 0; s < m->zap.n_stacks; s++) {
        const tv_zap_stack *sk = &m->zap.stacks[s];
        tv_zap_stack_state *ss = &st->stacks[s];
        int t = tc / sk->ds;
        int full_dim = d0 * sk->ds;
        int dim = sk->dim;
        float *src = (float *)tv_malloc((size_t)t * dim * sizeof(float));
        tv_linear_apply(&sk->proj, e, t, src, m->pool);
        float *bypass = (float *)tv_malloc((size_t)t * dim * sizeof(float));
        float r0 = sk->residual_scales[0];
        for (int i = 0; i < t * dim; i++) {
            bypass[i] = r0 * src[i];
            src[i] *= sk->input_scale;
        }
        float *orig = (float *)tv_malloc((size_t)t * dim * sizeof(float));
        float *tmp = (float *)tv_malloc((size_t)t * dim * sizeof(float));
        for (int l = 0; l < sk->n_layers; l++) {
            const tv_zap_layer *ly = &sk->layers[l];
            tv_zap_layer_state *ls = &ss->layers[l];
            memcpy(orig, src, (size_t)t * dim * sizeof(float));
            zap_ffn_forward(&ly->ff1, src, t, m->pool, tmp);
            add_inplace(src, tmp, t * dim);
            zap_attn_chunk(&ly->attn, orig, src, t, dim, ls, ss->left_s, ss->max_neg, ss->n_lags, m->pool, tmp);
            add_inplace(src, tmp, t * dim);
            if (ly->has_conv) {
                zap_conv_chunk(&ly->conv, src, t, ls, m->pool, tmp);
                add_inplace(src, tmp, t * dim);
                zap_ffn_forward(&ly->ff2, src, t, m->pool, tmp);
                add_inplace(src, tmp, t * dim);
            }
            for (int i = 0; i < t * dim; i++) src[i] = orig[i] + 0.25f * (src[i] - orig[i]);
            cseq_norm_chunk(&ly->norm, src, t, dim, ls);
            float rl = sk->residual_scales[l + 1];
            for (int i = 0; i < t * dim; i++) bypass[i] += rl * src[i];
        }
        free(orig);
        free(tmp);
        free(src);
        (void)full_dim;
        zap_proj_t_add(&sk->proj, bypass, t, e);
        free(bypass);
    }
    int t_out = tc / m->zap.out_ds;
    rms_norm_apply(&m->zap.out_norm, e, t_out, m->zap.enc_dim);
    *out_te = t_out;
    return e;
}
