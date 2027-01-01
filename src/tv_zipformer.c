#include "tv_internal.h"
#if defined(TV_FORCE_SCALAR)
/* Portable C11 encoder helpers only. */
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define TV_ZF_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define TV_ZF_AVX2 1
#endif

#ifdef TV_PROFILE
#include <time.h>
double g_prof_emb_conv = 0, g_prof_cnext = 0, g_prof_emb_out = 0, g_prof_stacks = 0, g_prof_cnt = 0;
double g_prof_ff = 0, g_prof_attn = 0, g_prof_nonlin = 0, g_prof_sa = 0, g_prof_cm = 0;
static inline double tv_prof_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

static void apply_bias_norm(const tv_bias_norm *bn, float *x, int rows) {
    int d = bn->dim;
    float inv_d = 1.0f / (float)d;
    for (int r = 0; r < rows; r++) {
        float *xr = x + (size_t)r * d;
        float ms = tv_sum_diff_sq(xr, bn->bias, (size_t)d) * inv_d;
        float s = bn->scale / sqrtf(ms + 1e-12f);
        for (int c = 0; c < d; c++) xr[c] *= s;
    }
}

static void apply_bypass(const float *orig, float *x, const float *scale, int rows, int d) {
    for (int r = 0; r < rows; r++) {
        const float *orow = orig + (size_t)r * d;
        float *xrow = x + (size_t)r * d;
        int c = 0;
#if defined(TV_ZF_NEON)
        for (; c + 4 <= d; c += 4) {
            float32x4_t o = vld1q_f32(orow + c);
            float32x4_t xv = vld1q_f32(xrow + c);
            float32x4_t sc = vld1q_f32(scale + c);
            vst1q_f32(xrow + c, vfmaq_f32(o, vsubq_f32(xv, o), sc));
        }
#elif defined(TV_ZF_AVX2)
        for (; c + 8 <= d; c += 8) {
            __m256 o = _mm256_loadu_ps(orow + c);
            __m256 xv = _mm256_loadu_ps(xrow + c);
            __m256 sc = _mm256_loadu_ps(scale + c);
            _mm256_storeu_ps(xrow + c, _mm256_fmadd_ps(_mm256_sub_ps(xv, o), sc, o));
        }
#endif
        for (; c < d; c++) {
            xrow[c] = orow[c] + (xrow[c] - orow[c]) * scale[c];
        }
    }
}

static void rel_pe_row(float v, int dim, float *out) {
    float cl = sqrtf((float)dim);
    float sgn = v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
    float av = v < 0.0f ? -v : v;
    float xc = cl * sgn * (logf(av + cl) - logf(cl));
    float ls = (float)dim / (2.0f * 3.14159265358979323846f);
    float a = atanf(xc / ls);
    for (int f = 0; f < dim / 2; f++) {
        float ang = a * (float)(f + 1);
        out[2 * f] = cosf(ang);
        out[2 * f + 1] = sinf(ang);
    }
    out[dim - 1] = 1.0f;
}

static float *cat_cache(float **cache, size_t cache_len, const float *new_data, size_t new_len, int mutate,
                        tv_arena *arena) {
    if (!cache || cache_len == 0) {
        float *out = arena ? tv_arena_alloc_f32(arena, new_len) : (float *)tv_malloc(new_len * sizeof(float));
        memcpy(out, new_data, new_len * sizeof(float));
        return out;
    }
    size_t total = cache_len + new_len;
    float *all = arena ? tv_arena_alloc_f32(arena, total) : (float *)tv_malloc(total * sizeof(float));
    memcpy(all, *cache, cache_len * sizeof(float));
    memcpy(all + cache_len, new_data, new_len * sizeof(float));
    if (mutate) {
        memcpy(*cache, all + (total - cache_len), cache_len * sizeof(float));
    }
    return all;
}

static float *downsample_seq(const float *x, int t, int d, const float *w, int ds, int *out_dt) {
    int dt = (t + ds - 1) / ds;
    float *out = (float *)tv_calloc((size_t)dt * d, sizeof(float));
    for (int i = 0; i < dt; i++) {
        float *orow = out + (size_t)i * d;
        for (int k = 0; k < ds; k++) {
            int s = i * ds + k;
            if (s >= t) s = t - 1;
            const float *xrow = x + (size_t)s * d;
            float wk = w[k];
            for (int c = 0; c < d; c++) orow[c] += wk * xrow[c];
        }
    }
    *out_dt = dt;
    return out;
}

/* ---------- Parallel tiled conv3 (low peak RAM, multi-core!) ---------- */
typedef struct {
    const float *x;
    float *y;
    const tv_linear *lin;
    int t, f, cin, to, fo, st, sf, pf, tb;
} conv3_ctx;

static void conv3_block_task(void *vctx, size_t blk) {
    const conv3_ctx *c = (const conv3_ctx *)vctx;
    int i0 = (int)(blk * (size_t)c->tb);
    int nb = c->tb;
    if (i0 + nb > c->to) nb = c->to - i0;
    int fo = c->fo, cin = c->cin, kk = 9 * cin, n = c->lin->rows;
    float col_stk[32768];
    size_t col_n = (size_t)nb * fo * kk;
    float *col = (col_n <= 32768) ? col_stk : (float *)tv_malloc(col_n * sizeof(float));
    for (int ii = 0; ii < nb; ii++) {
        int i = i0 + ii;
        for (int j = 0; j < fo; j++) {
            float *row = col + ((size_t)ii * fo + j) * kk;
            if (cin == 1) {
                for (int a = 0; a < 3; a++) {
                    const float *xrow = c->x + (size_t)(i * c->st + a) * c->f;
                    for (int b = 0; b < 3; b++) {
                        int ff = j * c->sf + b - c->pf;
                        row[a * 3 + b] = (ff >= 0 && ff < c->f) ? xrow[ff] : 0.0f;
                    }
                }
            } else {
                for (int a = 0; a < 3; a++) {
                    const float *xrow = c->x + (size_t)(i * c->st + a) * c->f * cin;
                    for (int b = 0; b < 3; b++) {
                        int ff = j * c->sf + b - c->pf;
                        float *dst = row + (a * 3 + b) * cin;
                        if (ff >= 0 && ff < c->f) {
                            memcpy(dst, xrow + (size_t)ff * cin, (size_t)cin * sizeof(float));
                        } else {
                            memset(dst, 0, (size_t)cin * sizeof(float));
                        }
                    }
                }
            }
        }
    }
    float *yb = c->y + (size_t)i0 * fo * n;
    tv_linear_apply_single_thread(c->lin, col, nb * fo, yb);
    tv_swoosh_r(yb, (size_t)nb * fo * n);
    if (col != col_stk) free(col);
}

static float *conv3_im2col(const float *x, int t, int f, int cin, const tv_linear *lin, int st, int sf, int pf, int pad,
                           int *out_to, int *out_fo, tv_pool *pool) {
    int to = (t - 3) / st + 1;
    int fo = (f + 2 * pf - 3) / sf + 1;
    int n = lin->rows;
    int kk = 9 * cin;
    int tb = (int)((1 << 16) / (fo * kk));
    if (tb < 1) tb = 1;
    if (tb > 32) tb = 32;
    float *y = (float *)tv_calloc((size_t)(to + 2 * pad) * fo * n, sizeof(float));
    int n_blocks = (to + tb - 1) / tb;
    conv3_ctx ctx = {x, y + (size_t)pad * fo * n, lin, t, f, cin, to, fo, st, sf, pf, tb};
    tv_pool_run(pool, (size_t)n_blocks, (size_t)to * fo * kk * n, conv3_block_task, &ctx);
    *out_to = to;
    *out_fo = fo;
    return y;
}

/* ---------- Parallel ConvNeXt ---------- */
typedef struct {
    const tv_embed *emb;
    const float *rows;
    float *out;
    int t, tb;
} cnext_ctx;

static void convnext_block_task(void *vctx, size_t blk) {
    const cnext_ctx *c = (const cnext_ctx *)vctx;
    int i0 = (int)(blk * (size_t)c->tb);
    int nb = c->tb;
    if (i0 + nb > c->t) nb = c->t - i0;
    const tv_embed *emb = c->emb;
    const int row_len = TV_SUB_FW * TV_SUB_C3;
    float *y = (float *)tv_malloc((size_t)nb * row_len * sizeof(float));
    for (int ii = 0; ii < nb; ii++) {
        int i = i0 + ii;
        for (int f = 0; f < TV_SUB_FW; f++) {
            float *acc = y + (size_t)ii * row_len + f * TV_SUB_C3;
            memcpy(acc, emb->dw_b, TV_SUB_C3 * sizeof(float));
            int df0 = f < 3 ? 3 - f : 0;
            int df1 = (TV_SUB_FW + 3 - f) < 7 ? (TV_SUB_FW + 3 - f) : 7;
            for (int dt = 0; dt < 7; dt++) {
                const float *xrow_base = c->rows + (size_t)(i + dt) * row_len;
                const float *wrow_base = emb->dw_w + dt * 7 * TV_SUB_C3;
                for (int df = df0; df < df1; df++) {
                    int ff = f + df - 3;
                    const float *w = wrow_base + df * TV_SUB_C3;
                    const float *x = xrow_base + ff * TV_SUB_C3;
                    int ch = 0;
#if defined(TV_ZF_NEON)
                    for (; ch + 16 <= TV_SUB_C3; ch += 16) {
                        vst1q_f32(acc + ch + 0,
                                  vfmaq_f32(vld1q_f32(acc + ch + 0), vld1q_f32(w + ch + 0), vld1q_f32(x + ch + 0)));
                        vst1q_f32(acc + ch + 4,
                                  vfmaq_f32(vld1q_f32(acc + ch + 4), vld1q_f32(w + ch + 4), vld1q_f32(x + ch + 4)));
                        vst1q_f32(acc + ch + 8,
                                  vfmaq_f32(vld1q_f32(acc + ch + 8), vld1q_f32(w + ch + 8), vld1q_f32(x + ch + 8)));
                        vst1q_f32(acc + ch + 12,
                                  vfmaq_f32(vld1q_f32(acc + ch + 12), vld1q_f32(w + ch + 12), vld1q_f32(x + ch + 12)));
                    }
#elif defined(TV_ZF_AVX2)
                    for (; ch + 8 <= TV_SUB_C3; ch += 8) {
                        _mm256_storeu_ps(acc + ch, _mm256_fmadd_ps(_mm256_loadu_ps(w + ch), _mm256_loadu_ps(x + ch),
                                                                   _mm256_loadu_ps(acc + ch)));
                    }
#endif
                    for (; ch < TV_SUB_C3; ch++) acc[ch] += w[ch] * x[ch];
                }
            }
        }
    }
    int n_pix = nb * TV_SUB_FW;
    int hid = emb->pw1.rows;
    float *h = (float *)tv_malloc((size_t)n_pix * hid * sizeof(float));
    tv_linear_apply_single_thread(&emb->pw1, y, n_pix, h);
    tv_swoosh_l(h, (size_t)n_pix * hid);
    float *zb = c->out + (size_t)i0 * row_len;
    tv_linear_apply_single_thread(&emb->pw2, h, n_pix, zb);
    const float *res = c->rows + (size_t)(3 + i0) * row_len;
    for (size_t k = 0; k < (size_t)nb * row_len; k++) zb[k] += res[k];
    free(h);
    free(y);
}

static float *run_convnext(const tv_embed *emb, const float *rows, int t_in, tv_pool *pool) {
    int t = t_in - 6;
    int row_len = TV_SUB_FW * TV_SUB_C3;
    float *out = (float *)tv_malloc((size_t)(t > 0 ? t : 1) * row_len * sizeof(float));
    if (t <= 0) return out;
    int tb = 4;
    int n_blocks = (t + tb - 1) / tb;
    cnext_ctx ctx = {emb, rows, out, t, tb};
    tv_pool_run(pool, (size_t)n_blocks, (size_t)t * TV_SUB_FW * 2 * TV_SUB_C3 * emb->pw1.rows, convnext_block_task,
                &ctx);
    return out;
}

/* ---------- Layer modules ---------- */
static void ff_add_to(const tv_ff *ff, float *x, int t, int d, tv_arena *arena, tv_pool *pool) {
    int hid = ff->inp.rows;
    size_t mk = arena ? tv_arena_mark(arena) : 0;
    float *h = arena ? tv_arena_alloc_f32(arena, (size_t)t * hid) : (float *)tv_malloc((size_t)t * hid * sizeof(float));
    float *o = arena ? tv_arena_alloc_f32(arena, (size_t)t * d) : (float *)tv_malloc((size_t)t * d * sizeof(float));
    tv_linear_apply(&ff->inp, x, t, h, pool);
    tv_swoosh_l(h, (size_t)t * hid);
    tv_linear_apply(&ff->out, h, t, o, pool);
    for (size_t i = 0; i < (size_t)t * d; i++) x[i] += o[i];
    if (arena) {
        tv_arena_maybe_free(arena, h);
        tv_arena_maybe_free(arena, o);
        tv_arena_reset(arena, mk);
    } else {
        free(h);
        free(o);
    }
}

static float *weighted_sum(const float *wts, int heads, int t, int tk, const float *v, int hd, tv_arena *arena) {
    int vd = heads * hd;
    float *out = arena ? tv_arena_alloc_f32(arena, (size_t)t * vd) : (float *)tv_malloc((size_t)t * vd * sizeof(float));
    float oh_stk[2048];
    float *oh = ((size_t)t * hd <= 2048) ? oh_stk : (float *)tv_malloc((size_t)t * hd * sizeof(float));
    for (int hh = 0; hh < heads; hh++) {
        tv_gemm_attn_wv(wts + (size_t)hh * t * tk, t, tk, v, hd, vd, hh * hd, oh);
        for (int i = 0; i < t; i++) {
            memcpy(out + (size_t)i * vd + hh * hd, oh + (size_t)i * hd, (size_t)hd * sizeof(float));
        }
    }
    if (oh != oh_stk) free(oh);
    return out;
}

/* Parallel attention heads */
typedef struct {
    const float *y;
    const float *k_all;
    const float *p;
    const float *pos_pt_cached; /* [heads, pd, np] pre-transposed cache (may be NULL) */
    const uint8_t *masked;
    float *out;
    int h, qd, pd, w, qdim, t, tk, np;
} attn_head_ctx;

static void attn_head_task(void *vctx, size_t hidx) {
    const attn_head_ctx *c = (const attn_head_ctx *)vctx;
    int hh = (int)hidx;
    int t = c->t, tk = c->tk, qd = c->qd, pd = c->pd, np = c->np, w = c->w, qdim = c->qdim, h = c->h;
    float qh_stk[4096];
    float pt_stk[4096];
    float *qh = ((size_t)t * qd <= 4096) ? qh_stk : (float *)tv_malloc((size_t)t * qd * sizeof(float));
    for (int i = 0; i < t; i++) {
        memcpy(qh + (size_t)i * qd, c->y + (size_t)i * w + hh * qd, (size_t)qd * sizeof(float));
    }
    float *oh = c->out + (size_t)hh * t * tk;
    tv_gemm_attn_qk(qh, t, c->k_all, tk, qd, qdim, hh * qd, oh);
    const float *pt = NULL;
    float *pt_tmp = NULL;
    if (c->pos_pt_cached) {
        pt = c->pos_pt_cached + (size_t)hh * pd * np;
    } else {
        pt_tmp = ((size_t)pd * np <= 4096) ? pt_stk : (float *)tv_malloc((size_t)pd * np * sizeof(float));
        for (int n = 0; n < np; n++) {
            for (int cc = 0; cc < pd; cc++) pt_tmp[cc * np + n] = c->p[(size_t)n * h * pd + hh * pd + cc];
        }
        pt = pt_tmp;
    }
    for (int i = 0; i < t; i++) {
        float *row = oh + (size_t)i * tk;
        int n0 = t - 1 - i;
        for (int cc = 0; cc < pd; cc++) {
            float pq = c->y[(size_t)i * w + 2 * qdim + hh * pd + cc];
            const float *pr = pt + cc * np + n0;
            for (int j = 0; j < tk; j++) row[j] += pq * pr[j];
        }
        if (c->masked) {
            for (int j = 0; j < tk; j++)
                if (c->masked[j]) row[j] = -1000.0f;
        }
        tv_softmax_inplace(row, (size_t)tk);
    }
    if (qh != qh_stk) free(qh);
    if (pt_tmp && pt_tmp != pt_stk) free(pt_tmp);
}

static float *attn_weights_apply(const tv_attn_wts *aw, const float *x, int t, tv_layer_state *ls, int left,
                                 const uint8_t *masked, const float *pe, int mutate, tv_arena *arena, tv_pool *pool) {
    int h = aw->heads, qd = aw->qd, pd = aw->pd;
    int qdim = h * qd;
    int w = 2 * qdim + h * pd;
    int tk = left + t;
    int np = left + 2 * t - 1;

    float *y = arena ? tv_arena_alloc_f32(arena, (size_t)t * w) : (float *)tv_malloc((size_t)t * w * sizeof(float));
    tv_linear_apply(&aw->in_proj, x, t, y, pool);

    float *k_new =
        arena ? tv_arena_alloc_f32(arena, (size_t)t * qdim) : (float *)tv_malloc((size_t)t * qdim * sizeof(float));
    for (int i = 0; i < t; i++) {
        memcpy(k_new + (size_t)i * qdim, y + (size_t)i * w + qdim, (size_t)qdim * sizeof(float));
    }
    float *k_all = cat_cache(ls ? &ls->key : NULL, (size_t)left * qdim, k_new, (size_t)t * qdim, mutate, arena);
    if (!arena) free(k_new);

    const float *pos_pt_cached = NULL;
    float *p = NULL;
    if (ls && ls->pos_pt && ls->pos_left == left && ls->pos_t == t) {
        pos_pt_cached = ls->pos_pt;
    } else if (ls && ls->spec_pos_pt[0] && ls->spec_pos_left[0] == left && ls->spec_pos_t[0] == t) {
        pos_pt_cached = ls->spec_pos_pt[0];
    } else if (ls && ls->spec_pos_pt[1] && ls->spec_pos_left[1] == left && ls->spec_pos_t[1] == t) {
        pos_pt_cached = ls->spec_pos_pt[1];
    } else {
        p = arena ? tv_arena_alloc_f32(arena, (size_t)np * h * pd)
                  : (float *)tv_malloc((size_t)np * h * pd * sizeof(float));
        tv_linear_apply(&aw->pos, pe, np, p, pool);
        if (ls) {
            size_t pt_elems = (size_t)h * pd * np;
            int si = (t <= 4) ? 0 : 1;
            float **slot_ptr = mutate ? &ls->pos_pt : &ls->spec_pos_pt[si];
            int *slot_l = mutate ? &ls->pos_left : &ls->spec_pos_left[si];
            int *slot_t = mutate ? &ls->pos_t : &ls->spec_pos_t[si];
            float *pt_buf = *slot_ptr;
            if (tv_realloc((void **)&pt_buf, pt_elems * sizeof(float))) {
                for (int hh = 0; hh < h; hh++) {
                    float *dst = pt_buf + (size_t)hh * pd * np;
                    for (int n = 0; n < np; n++) {
                        for (int cc = 0; cc < pd; cc++) {
                            dst[cc * np + n] = p[(size_t)n * h * pd + hh * pd + cc];
                        }
                    }
                }
                *slot_ptr = pt_buf;
                *slot_l = left;
                *slot_t = t;
                pos_pt_cached = pt_buf;
            }
        }
    }

    float *out =
        arena ? tv_arena_alloc_f32(arena, (size_t)h * t * tk) : (float *)tv_malloc((size_t)h * t * tk * sizeof(float));
    attn_head_ctx ctx = {y, k_all, p, pos_pt_cached, masked, out, h, qd, pd, w, qdim, t, tk, np};
    tv_pool_run(pool, (size_t)h, (size_t)h * t * tk * (qd + pd), attn_head_task, &ctx);
    if (arena) {
        tv_arena_maybe_free(arena, p);
        tv_arena_maybe_free(arena, k_all);
        tv_arena_maybe_free(arena, y);
    } else {
        free(p);
        free(k_all);
        free(y);
    }
    return out;
}

static void nonlin_add_to(const tv_nonlin_attn *na, float *x, int t, int d, const float *wts, int left, int tk,
                          float **cache, int mutate, tv_arena *arena, tv_pool *pool) {
    int hid = na->hid;
    size_t mk = arena ? tv_arena_mark(arena) : 0;
    float *z = arena ? tv_arena_alloc_f32(arena, (size_t)t * 3 * hid)
                     : (float *)tv_malloc((size_t)t * 3 * hid * sizeof(float));
    tv_linear_apply(&na->inp, x, t, z, pool);

    float *xs_new =
        arena ? tv_arena_alloc_f32(arena, (size_t)t * hid) : (float *)tv_malloc((size_t)t * hid * sizeof(float));
    for (int i = 0; i < t; i++) {
        const float *zr = z + (size_t)i * 3 * hid;
        float *xr = xs_new + (size_t)i * hid;
        memcpy(xr, zr, (size_t)hid * sizeof(float));
        tv_tanh_inplace(xr, (size_t)hid);
        for (int c = 0; c < hid; c++) xr[c] *= zr[hid + c];
    }
    float *xs = cat_cache(cache, (size_t)left * hid, xs_new, (size_t)t * hid, mutate, arena);
    if (arena) tv_arena_maybe_free(arena, xs_new);
    else free(xs_new);

    float *o = weighted_sum(wts, 1, t, tk, xs, hid, arena);
    for (int i = 0; i < t; i++) {
        const float *zr = z + (size_t)i * 3 * hid + 2 * hid;
        float *orow = o + (size_t)i * hid;
        for (int c = 0; c < hid; c++) orow[c] *= zr[c];
    }
    float *y = arena ? tv_arena_alloc_f32(arena, (size_t)t * d) : (float *)tv_malloc((size_t)t * d * sizeof(float));
    tv_linear_apply(&na->out, o, t, y, pool);
    for (size_t i = 0; i < (size_t)t * d; i++) x[i] += y[i];
    if (arena) {
        tv_arena_maybe_free(arena, o);
        tv_arena_maybe_free(arena, y);
        tv_arena_maybe_free(arena, xs);
        tv_arena_maybe_free(arena, z);
        tv_arena_reset(arena, mk);
    } else {
        free(o);
        free(y);
        free(xs);
        free(z);
    }
}

static void self_attn_add_to(const tv_self_attn *sa, float *x, int t, int d, const float *wts, int left, int tk,
                             float **cache, int mutate, tv_arena *arena, tv_pool *pool) {
    int vd = sa->inp.rows;
    int hd = vd / sa->heads;
    size_t mk = arena ? tv_arena_mark(arena) : 0;
    float *v_new =
        arena ? tv_arena_alloc_f32(arena, (size_t)t * vd) : (float *)tv_malloc((size_t)t * vd * sizeof(float));
    tv_linear_apply(&sa->inp, x, t, v_new, pool);
    float *v = cat_cache(cache, (size_t)left * vd, v_new, (size_t)t * vd, mutate, arena);
    if (arena) tv_arena_maybe_free(arena, v_new);
    else free(v_new);
    float *o = weighted_sum(wts, sa->heads, t, tk, v, hd, arena);
    float *y = arena ? tv_arena_alloc_f32(arena, (size_t)t * d) : (float *)tv_malloc((size_t)t * d * sizeof(float));
    tv_linear_apply(&sa->out, o, t, y, pool);
    for (size_t i = 0; i < (size_t)t * d; i++) x[i] += y[i];
    if (arena) {
        tv_arena_maybe_free(arena, o);
        tv_arena_maybe_free(arena, y);
        tv_arena_maybe_free(arena, v);
        tv_arena_reset(arena, mk);
    } else {
        free(o);
        free(y);
        free(v);
    }
}

/* Parallel depthwise + chunkwise conv */
typedef struct {
    const tv_conv_mod *cm;
    const float *pad;
    const float *g;
    float *yo;
    int t, tb;
} cm_dw_ctx;

static void cm_dw_task(void *vctx, size_t blk) {
    const cm_dw_ctx *c = (const cm_dw_ctx *)vctx;
    const tv_conv_mod *cm = c->cm;
    int d = cm->dim, k = cm->kernel, lp = k / 2, half = cm->half, t = c->t;
    int i0 = (int)(blk * (size_t)c->tb);
    int i1 = i0 + c->tb;
    if (i1 > t) i1 = t;
    float b_stk[1024];
    float *b = (d <= 1024) ? b_stk : (float *)tv_malloc((size_t)d * sizeof(float));
    for (int i = i0; i < i1; i++) {
        float *a = c->yo + (size_t)i * d;
        memcpy(a, cm->causal_b, (size_t)d * sizeof(float));
        for (int u = 0; u < half; u++) {
            const float *cw = cm->causal_w + (size_t)u * d;
            const float *pr = c->pad + (size_t)(i + u) * d;
            int ch = 0;
#if defined(TV_ZF_NEON)
            for (; ch + 4 <= d; ch += 4)
                vst1q_f32(a + ch, vfmaq_f32(vld1q_f32(a + ch), vld1q_f32(cw + ch), vld1q_f32(pr + ch)));
#elif defined(TV_ZF_AVX2)
            for (; ch + 8 <= d; ch += 8)
                _mm256_storeu_ps(a + ch, _mm256_fmadd_ps(_mm256_loadu_ps(cw + ch), _mm256_loadu_ps(pr + ch),
                                                         _mm256_loadu_ps(a + ch)));
#endif
            for (; ch < d; ch++) a[ch] += cw[ch] * pr[ch];
        }
        memcpy(b, cm->chunk_b, (size_t)d * sizeof(float));
        int u0 = lp > i ? lp - i : 0;
        int u1 = k < (t + lp - i) ? k : (t + lp - i);
        for (int u = u0; u < u1; u++) {
            const float *kw = cm->chunk_w + (size_t)u * d;
            const float *gr = c->g + (size_t)(i + u - lp) * d;
            int ch = 0;
#if defined(TV_ZF_NEON)
            for (; ch + 4 <= d; ch += 4)
                vst1q_f32(b + ch, vfmaq_f32(vld1q_f32(b + ch), vld1q_f32(kw + ch), vld1q_f32(gr + ch)));
#elif defined(TV_ZF_AVX2)
            for (; ch + 8 <= d; ch += 8)
                _mm256_storeu_ps(b + ch, _mm256_fmadd_ps(_mm256_loadu_ps(kw + ch), _mm256_loadu_ps(gr + ch),
                                                         _mm256_loadu_ps(b + ch)));
#endif
            for (; ch < d; ch++) b[ch] += kw[ch] * gr[ch];
        }
        int li = (t < k) ? i : (i < k ? i : -1);
        int ri = (t < k) ? (k - t + i) : (i >= t - k ? (i - (t - k)) : -1);
        if (li >= 0 && ri >= 0) {
            const float *le = cm->scale + (size_t)li * d;
            const float *re = cm->scale + (size_t)(k + ri) * d;
            for (int ch = 0; ch < d; ch++) a[ch] += b[ch] * (1.0f + le[ch] + re[ch]);
        } else if (li >= 0) {
            const float *le = cm->scale + (size_t)li * d;
            for (int ch = 0; ch < d; ch++) a[ch] += b[ch] * (1.0f + le[ch]);
        } else if (ri >= 0) {
            const float *re = cm->scale + (size_t)(k + ri) * d;
            for (int ch = 0; ch < d; ch++) a[ch] += b[ch] * (1.0f + re[ch]);
        } else {
            for (int ch = 0; ch < d; ch++) a[ch] += b[ch];
        }
    }
    if (b != b_stk) free(b);
}

static void conv_add_to(const tv_conv_mod *cm, float *x, int t, float **cache, int mutate, tv_arena *arena,
                        tv_pool *pool) {
    int d = cm->dim, k = cm->kernel, lp = k / 2;
    size_t mk = arena ? tv_arena_mark(arena) : 0;
    float *z =
        arena ? tv_arena_alloc_f32(arena, (size_t)t * 2 * d) : (float *)tv_malloc((size_t)t * 2 * d * sizeof(float));
    tv_linear_apply(&cm->inp, x, t, z, pool);

    float *g = arena ? tv_arena_alloc_f32(arena, (size_t)t * d) : (float *)tv_malloc((size_t)t * d * sizeof(float));
    for (int i = 0; i < t; i++) {
        tv_sigmoid_mul_inplace(z + (size_t)i * 2 * d, d, g + (size_t)i * d);
    }
    if (arena) tv_arena_maybe_free(arena, z);
    else free(z);

    size_t pad_len = (size_t)lp * d;
    float *pad = arena ? tv_arena_alloc_f32(arena, pad_len + (size_t)t * d)
                       : (float *)tv_malloc((pad_len + (size_t)t * d) * sizeof(float));
    if (cache && *cache) memcpy(pad, *cache, pad_len * sizeof(float));
    else memset(pad, 0, pad_len * sizeof(float));
    memcpy(pad + pad_len, g, (size_t)t * d * sizeof(float));
    if (mutate && cache && *cache) memcpy(*cache, pad + (size_t)t * d, pad_len * sizeof(float));

    float *yo = arena ? tv_arena_alloc_f32(arena, (size_t)t * d) : (float *)tv_malloc((size_t)t * d * sizeof(float));
    int tb = 32;
    int n_blocks = (t + tb - 1) / tb;
    cm_dw_ctx ctx = {cm, pad, g, yo, t, tb};
    tv_pool_run(pool, (size_t)n_blocks, (size_t)t * d * (cm->half + k), cm_dw_task, &ctx);
    if (arena) {
        tv_arena_maybe_free(arena, g);
        tv_arena_maybe_free(arena, pad);
    } else {
        free(g);
        free(pad);
    }

    tv_swoosh_r(yo, (size_t)t * d);
    float *y = arena ? tv_arena_alloc_f32(arena, (size_t)t * d) : (float *)tv_malloc((size_t)t * d * sizeof(float));
    tv_linear_apply(&cm->out, yo, t, y, pool);
    for (size_t i = 0; i < (size_t)t * d; i++) x[i] += y[i];
    if (arena) {
        tv_arena_maybe_free(arena, y);
        tv_arena_maybe_free(arena, yo);
        tv_arena_reset(arena, mk);
    } else {
        free(y);
        free(yo);
    }
}

static void run_layers(const tv_stack *st, float *x, int t, tv_stack_state *st_state, int left, const uint8_t *masked,
                       int pos_dim, int mutate, tv_arena *arena, tv_pool *pool) {
    int d = st->dim;
    int tk = left + t;
    int np = left + 2 * t - 1;
    tv_layer_state *ls = st_state ? st_state->layers : NULL;
    size_t mk_st = arena ? tv_arena_mark(arena) : 0;

    float *pe = NULL;
    int pe_heap = 0;
    if (st_state && st_state->pe && st_state->pe_left == left && st_state->pe_t == t) {
        pe = st_state->pe;
    } else if (st_state && st_state->spec_pe[0] && st_state->spec_pe_left[0] == left && st_state->spec_pe_t[0] == t) {
        pe = st_state->spec_pe[0];
    } else if (st_state && st_state->spec_pe[1] && st_state->spec_pe_left[1] == left && st_state->spec_pe_t[1] == t) {
        pe = st_state->spec_pe[1];
    } else {
        if (st_state) {
            int si = (t <= 4) ? 0 : 1;
            float **slot_pe = mutate ? &st_state->pe : &st_state->spec_pe[si];
            int *slot_l = mutate ? &st_state->pe_left : &st_state->spec_pe_left[si];
            int *slot_t = mutate ? &st_state->pe_t : &st_state->spec_pe_t[si];
            float *pb = *slot_pe;
            if (tv_realloc((void **)&pb, (size_t)np * pos_dim * sizeof(float))) {
                *slot_pe = pb;
                *slot_l = left;
                *slot_t = t;
                pe = pb;
            }
        }
        if (!pe) {
            pe = arena ? tv_arena_alloc_f32(arena, (size_t)np * pos_dim)
                       : (float *)tv_malloc((size_t)np * pos_dim * sizeof(float));
            pe_heap = !(arena && tv_arena_owns(arena, pe));
        }
        for (int i = 0; i < np; i++) {
            rel_pe_row((float)i - (float)(left + t - 1), pos_dim, pe + (size_t)i * pos_dim);
        }
    }

    float *orig = arena ? tv_arena_alloc_f32(arena, (size_t)t * d) : (float *)tv_malloc((size_t)t * d * sizeof(float));
    for (int l = 0; l < st->n_layers; l++) {
        const tv_layer *ly = &st->layers[l];
        tv_layer_state *s = ls ? &ls[l] : NULL;
        memcpy(orig, x, (size_t)t * d * sizeof(float));
        size_t mk_l = arena ? tv_arena_mark(arena) : 0;

#ifdef TV_PROFILE
        double tp0 = tv_prof_now_ms();
        float *wts = attn_weights_apply(&ly->attn, x, t, s, left, masked, pe, mutate, arena, pool);
        double tp1 = tv_prof_now_ms();
        ff_add_to(&ly->ff1, x, t, d, arena, pool);
        double tp2 = tv_prof_now_ms();
        nonlin_add_to(&ly->nonlin, x, t, d, wts, left, tk, s ? &s->nonlin : NULL, mutate, arena, pool);
        double tp3 = tv_prof_now_ms();
        self_attn_add_to(&ly->sa1, x, t, d, wts, left, tk, s ? &s->val1 : NULL, mutate, arena, pool);
        double tp4 = tv_prof_now_ms();
        conv_add_to(&ly->conv1, x, t, s ? &s->conv1 : NULL, mutate, arena, pool);
        double tp5 = tv_prof_now_ms();
        ff_add_to(&ly->ff2, x, t, d, arena, pool);
        double tp6 = tv_prof_now_ms();
        apply_bypass(orig, x, ly->bypass_mid, t, d);
        self_attn_add_to(&ly->sa2, x, t, d, wts, left, tk, s ? &s->val2 : NULL, mutate, arena, pool);
        double tp7 = tv_prof_now_ms();
        conv_add_to(&ly->conv2, x, t, s ? &s->conv2 : NULL, mutate, arena, pool);
        double tp8 = tv_prof_now_ms();
        ff_add_to(&ly->ff3, x, t, d, arena, pool);
        double tp9 = tv_prof_now_ms();
        g_prof_attn += tp1 - tp0;
        g_prof_ff += (tp2 - tp1) + (tp6 - tp5) + (tp9 - tp8);
        g_prof_nonlin += tp3 - tp2;
        g_prof_sa += (tp4 - tp3) + (tp7 - tp6);
        g_prof_cm += (tp5 - tp4) + (tp8 - tp7);
#else
        float *wts = attn_weights_apply(&ly->attn, x, t, s, left, masked, pe, mutate, arena, pool);
        ff_add_to(&ly->ff1, x, t, d, arena, pool);
        nonlin_add_to(&ly->nonlin, x, t, d, wts, left, tk, s ? &s->nonlin : NULL, mutate, arena, pool);
        self_attn_add_to(&ly->sa1, x, t, d, wts, left, tk, s ? &s->val1 : NULL, mutate, arena, pool);
        conv_add_to(&ly->conv1, x, t, s ? &s->conv1 : NULL, mutate, arena, pool);
        ff_add_to(&ly->ff2, x, t, d, arena, pool);
        apply_bypass(orig, x, ly->bypass_mid, t, d);
        self_attn_add_to(&ly->sa2, x, t, d, wts, left, tk, s ? &s->val2 : NULL, mutate, arena, pool);
        conv_add_to(&ly->conv2, x, t, s ? &s->conv2 : NULL, mutate, arena, pool);
        ff_add_to(&ly->ff3, x, t, d, arena, pool);
#endif
        apply_bias_norm(&ly->norm, x, t);
        apply_bypass(orig, x, ly->bypass, t, d);
        if (arena) {
            tv_arena_maybe_free(arena, wts);
            tv_arena_reset(arena, mk_l);
        } else free(wts);
    }
    if (arena) {
        tv_arena_maybe_free(arena, orig);
        tv_arena_reset(arena, mk_st);
    } else {
        free(orig);
    }
    if (pe_heap) free(pe);
}

static float *encode_stacks(const tinyasr_models *m, float *e, int t, tv_stack_state *states,
                            const uint8_t *masked_full, int mutate, tv_arena *arena, int *out_te) {
    float **outs = (float **)tv_calloc((size_t)m->n_stacks, sizeof(float *));
    float *cur = e;
    int cd = m->stacks[0].dim;
    int left_full = states ? m->left : 0;

    for (int s = 0; s < m->n_stacks; s++) {
        const tv_stack *st = &m->stacks[s];
        if (st->dim != cd) {
            float *y = (float *)tv_calloc((size_t)t * st->dim, sizeof(float));
            int cp = st->dim < cd ? st->dim : cd;
            for (int i = 0; i < t; i++) {
                memcpy(y + (size_t)i * st->dim, cur + (size_t)i * cd, (size_t)cp * sizeof(float));
            }
            free(cur);
            cur = y;
            cd = st->dim;
        }
        int left = left_full / st->ds;
        tv_stack_state *ss = states ? &states[s] : NULL;
        if (st->ds == 1) {
            uint8_t *msk = (uint8_t *)tv_calloc((size_t)(left + t), 1);
            if (masked_full)
                for (int j = 0; j < left; j++) msk[j] = masked_full[j];
            run_layers(st, cur, t, ss, left, msk, m->pos_dim, mutate, arena, m->pool);
            free(msk);
        } else {
            int dt = 0;
            float *y = downsample_seq(cur, t, st->dim, st->down, st->ds, &dt);
            uint8_t *msk = (uint8_t *)tv_calloc((size_t)(left + dt), 1);
            if (masked_full)
                for (int j = 0; j < left; j++) msk[j] = masked_full[j * st->ds];
            run_layers(st, y, dt, ss, left, msk, m->pos_dim, mutate, arena, m->pool);
            free(msk);
            float *up = (float *)tv_malloc((size_t)t * st->dim * sizeof(float));
            for (int i = 0; i < t; i++) {
                memcpy(up + (size_t)i * st->dim, y + (size_t)(i / st->ds) * st->dim, (size_t)st->dim * sizeof(float));
            }
            free(y);
            apply_bypass(cur, up, st->combine, t, st->dim);
            free(cur);
            cur = up;
        }
        outs[s] = (float *)tv_malloc((size_t)t * st->dim * sizeof(float));
        memcpy(outs[s], cur, (size_t)t * st->dim * sizeof(float));
    }
    free(cur);

    int last = m->n_stacks - 1;
    int p_s[16], p_a[16], p_b[16], np = 0;
    p_s[np] = last;
    p_a[np] = 0;
    p_b[np] = m->stacks[last].dim;
    np++;
    int od = m->stacks[last].dim;
    for (int i = last - 1; i >= 0; i--) {
        int d = m->stacks[i].dim;
        if (d > od) {
            p_s[np] = i;
            p_a[np] = od;
            p_b[np] = d;
            np++;
            od = d;
        }
    }
    float *full = (float *)tv_malloc((size_t)t * od * sizeof(float));
    for (int i = 0; i < t; i++) {
        int o = 0;
        for (int p = 0; p < np; p++) {
            int sd = m->stacks[p_s[p]].dim;
            int w = p_b[p] - p_a[p];
            memcpy(full + (size_t)i * od + o, outs[p_s[p]] + (size_t)i * sd + p_a[p], (size_t)w * sizeof(float));
            o += w;
        }
    }
    for (int s = 0; s < m->n_stacks; s++) free(outs[s]);
    free(outs);

    float *enc = downsample_seq(full, t, od, m->out_down, m->out_down_len, out_te);
    free(full);
    return enc;
}

static float *embed_convs(const tinyasr_models *m, const float *feats, int t, int pad, int *out_tc) {
    int t0, f0, t1, f1, t2, f2;
    float *x0 = conv3_im2col(feats, t, TV_FBANK_BINS, 1, &m->embed.c0, 1, 1, 1, 0, &t0, &f0, m->pool);
    float *x1 = conv3_im2col(x0, t0, f0, 8, &m->embed.c1, 2, 2, 0, 0, &t1, &f1, m->pool);
    free(x0);
    float *x2 = conv3_im2col(x1, t1, f1, 32, &m->embed.c2, 1, 2, 0, pad, &t2, &f2, m->pool);
    free(x1);
    *out_tc = t2;
    return x2;
}

float *tv_encode_full(const tinyasr_models *m, const float *feats, int t, int lang, int *out_te) {
    if (!m) {
        if (out_te) *out_te = 0;
        return NULL;
    }
    if (m->is_zap) return tv_zap_encode(m, feats, t, lang, 0, 0, out_te);
    int tc = 0;
    float *rows = embed_convs(m, feats, t, 3, &tc);
    if (tc <= 0) {
        free(rows);
        *out_te = 0;
        return NULL;
    }
    float *x = run_convnext(&m->embed, rows, tc + 6, m->pool);
    free(rows);
    float *e = (float *)tv_malloc((size_t)tc * m->d0 * sizeof(float));
    tv_linear_apply(&m->embed.out, x, tc, e, m->pool);
    free(x);
    apply_bias_norm(&m->embed.norm, e, tc);
    const float *lv = m->lang_vec[lang];
    for (int i = 0; i < tc; i++) {
        for (int c = 0; c < m->d0; c++) e[(size_t)i * m->d0 + c] += lv[c];
    }
    return encode_stacks(m, e, tc, NULL, NULL, 1, NULL, out_te);
}

tv_stack_state *tv_stream_states_new(const tinyasr_models *m) {
    tv_stack_state *st = (tv_stack_state *)tv_calloc((size_t)m->n_stacks, sizeof(tv_stack_state));
    for (int s = 0; s < m->n_stacks; s++) {
        const tv_stack *sk = &m->stacks[s];
        int left = m->left / sk->ds;
        int d = sk->dim;
        st[s].n_layers = sk->n_layers;
        st[s].layers = (tv_layer_state *)tv_calloc((size_t)sk->n_layers, sizeof(tv_layer_state));
        for (int l = 0; l < sk->n_layers; l++) {
            const tv_layer *ly = &sk->layers[l];
            st[s].layers[l].key = (float *)tv_calloc((size_t)left * ly->attn.heads * ly->attn.qd, sizeof(float));
            st[s].layers[l].nonlin = (float *)tv_calloc((size_t)left * ly->nonlin.hid, sizeof(float));
            st[s].layers[l].val1 = (float *)tv_calloc((size_t)left * ly->sa1.inp.rows, sizeof(float));
            st[s].layers[l].val2 = (float *)tv_calloc((size_t)left * ly->sa2.inp.rows, sizeof(float));
            st[s].layers[l].conv1 = (float *)tv_calloc((size_t)(ly->conv1.kernel / 2) * d, sizeof(float));
            st[s].layers[l].conv2 = (float *)tv_calloc((size_t)(ly->conv2.kernel / 2) * d, sizeof(float));
        }
    }
    return st;
}

void tv_stream_states_free(const tinyasr_models *m, tv_stack_state *st) {
    if (!st || !m) return;
    for (int s = 0; s < m->n_stacks; s++) {
        for (int l = 0; l < st[s].n_layers; l++) {
            free(st[s].layers[l].key);
            free(st[s].layers[l].nonlin);
            free(st[s].layers[l].val1);
            free(st[s].layers[l].val2);
            free(st[s].layers[l].conv1);
            free(st[s].layers[l].conv2);
            free(st[s].layers[l].pos_pt);
            free(st[s].layers[l].spec_pos_pt[0]);
            free(st[s].layers[l].spec_pos_pt[1]);
        }
        free(st[s].layers);
        free(st[s].pe);
        free(st[s].spec_pe[0]);
        free(st[s].spec_pe[1]);
    }
    free(st);
}

float *tv_encode_chunk(const tinyasr_models *m, const float *feats, int win_t, int lang, float *embed_cache,
                       tv_stack_state *states, int *processed, tv_arena *arena, int *out_te) {
    int tc_full = 0;
    float *crows = embed_convs(m, feats, win_t, 0, &tc_full);
    int row_len = TV_SUB_FW * TV_SUB_C3;
    float *all = (float *)tv_malloc((size_t)(tc_full + 3) * row_len * sizeof(float));
    memcpy(all, embed_cache, (size_t)3 * row_len * sizeof(float));
    memcpy(all + (size_t)3 * row_len, crows, (size_t)tc_full * row_len * sizeof(float));
    free(crows);
    int tc = tc_full - 3;
    memcpy(embed_cache, all + (size_t)tc * row_len, (size_t)3 * row_len * sizeof(float));
    float *x = run_convnext(&m->embed, all, tc_full + 3, m->pool);
    free(all);
    float *e = (float *)tv_malloc((size_t)tc * m->d0 * sizeof(float));
    tv_linear_apply(&m->embed.out, x, tc, e, m->pool);
    free(x);
    apply_bias_norm(&m->embed.norm, e, tc);
    const float *lv = m->lang_vec[lang];
    for (int i = 0; i < tc; i++) {
        for (int c = 0; c < m->d0; c++) e[(size_t)i * m->d0 + c] += lv[c];
    }
    uint8_t *masked = (uint8_t *)tv_calloc((size_t)m->left, 1);
    int unfilled = m->left - *processed;
    if (unfilled > 0) {
        if (unfilled > m->left) unfilled = m->left;
        memset(masked, 1, (size_t)unfilled);
    }
    float *enc = encode_stacks(m, e, tc, states, masked, 1, arena, out_te);
    free(masked);
    *processed += tc;
    return enc;
}

/* DFlash2-inspired zero-copy speculative lookahead:
 * Computes live encoder frames from a read-only view of committed ring state WITHOUT mutating caches! */
float *tv_encode_chunk_speculative(const tinyasr_models *m, const float *feats, int win_t, int lang,
                                   const float *embed_cache, const tv_stack_state *states, int processed,
                                   tv_arena *arena, int *out_te) {
#ifdef TV_PROFILE
    double p0 = tv_prof_now_ms();
#endif
    int tc_full = 0;
    float *crows = embed_convs(m, feats, win_t, 0, &tc_full);
    if (tc_full <= 3) {
        free(crows);
        *out_te = 0;
        return NULL;
    }
    int row_len = TV_SUB_FW * TV_SUB_C3;
    float *all = (float *)tv_malloc((size_t)(tc_full + 3) * row_len * sizeof(float));
    memcpy(all, embed_cache, (size_t)3 * row_len * sizeof(float));
    memcpy(all + (size_t)3 * row_len, crows, (size_t)tc_full * row_len * sizeof(float));
    free(crows);
#ifdef TV_PROFILE
    double p1 = tv_prof_now_ms();
#endif
    int tc = tc_full - 3;
    float *x = run_convnext(&m->embed, all, tc_full + 3, m->pool);
    free(all);
#ifdef TV_PROFILE
    double p2 = tv_prof_now_ms();
#endif
    float *e = (float *)tv_malloc((size_t)tc * m->d0 * sizeof(float));
    tv_linear_apply(&m->embed.out, x, tc, e, m->pool);
    free(x);
    apply_bias_norm(&m->embed.norm, e, tc);
    const float *lv = m->lang_vec[lang];
    for (int i = 0; i < tc; i++) {
        for (int c = 0; c < m->d0; c++) e[(size_t)i * m->d0 + c] += lv[c];
    }
#ifdef TV_PROFILE
    double p3 = tv_prof_now_ms();
#endif
    uint8_t *masked = (uint8_t *)tv_calloc((size_t)m->left, 1);
    int unfilled = m->left - processed;
    if (unfilled > 0) {
        if (unfilled > m->left) unfilled = m->left;
        memset(masked, 1, (size_t)unfilled);
    }
    float *enc = encode_stacks(m, e, tc, (tv_stack_state *)states, masked, 0, arena, out_te);
    free(masked);
#ifdef TV_PROFILE
    double p4 = tv_prof_now_ms();
    g_prof_emb_conv += p1 - p0;
    g_prof_cnext += p2 - p1;
    g_prof_emb_out += p3 - p2;
    g_prof_stacks += p4 - p3;
    g_prof_cnt += 1.0;
#endif
    return enc;
}

float tv_head_prob(const tinyasr_models *m, const float *enc, int te, const tv_token *toks, int n_toks) {
    if (!m->has_head || te <= 0) return -1.0f;
    int valid = te < TV_HEAD_K ? te : TV_HEAD_K;
    int d = m->enc_dim;
    int hd = m->head.hd;
    float *h = (float *)tv_malloc((size_t)valid * hd * sizeof(float));
    tv_linear_apply_single_thread(&m->head.e, enc + (size_t)(te - valid) * d, valid, h);
    tv_gelu(h, (size_t)valid * hd);
    for (int i = 0; i < valid; i++) {
        const float *pr = m->head.pos + (size_t)(TV_HEAD_K - valid + i) * hd;
        for (int c = 0; c < hd; c++) h[(size_t)i * hd + c] += pr[c];
    }
    float *sc = (float *)tv_malloc((size_t)valid * sizeof(float));
    tv_linear_apply_single_thread(&m->head.att, h, valid, sc);
    tv_softmax_inplace(sc, (size_t)valid);

    float *x = (float *)tv_calloc((size_t)(2 * hd + m->head.dd), sizeof(float));
    for (int i = 0; i < valid; i++) {
        float w = sc[i];
        for (int c = 0; c < hd; c++) x[c] += w * h[(size_t)i * hd + c];
    }
    memcpy(x + hd, h + (size_t)(valid - 1) * hd, (size_t)hd * sizeof(float));
    free(sc);
    free(h);

    int csz = m->context;
    int dd = m->dec_dim;
    uint32_t ctx_buf[16];
    for (int i = 0; i < csz; i++) ctx_buf[i] = 0;
    int written = 0;
    for (int i = n_toks - 1; i >= 0 && written < csz; i--) {
        if (toks[i].id == TV_EOU_TOKEN) continue;
        ctx_buf[csz - 1 - written] = toks[i].id;
        written++;
    }
    float *rows = (float *)tv_malloc((size_t)csz * dd * sizeof(float));
    for (int i = 0; i < csz; i++) {
        uint32_t tid = ctx_buf[i];
        float *dst = rows + (size_t)i * dd;
        if (m->dec_emb.is_i8) {
            const int8_t *q = (const int8_t *)(m->dec_emb.q + (size_t)tid * dd);
            float s = m->dec_emb.s[tid];
            for (int c = 0; c < dd; c++) dst[c] = (float)q[c] * s;
        } else {
            memcpy(dst, m->dec_emb.f32 + (size_t)tid * dd, (size_t)dd * sizeof(float));
        }
    }
    float *dy = (float *)tv_malloc((size_t)dd * sizeof(float));
    tv_dec_conv_g4(m->dec_conv_packed, rows, dd, csz, dy);
    free(rows);
    tv_linear_apply_single_thread(&m->head.d, dy, 1, x + 2 * hd);
    free(dy);
    tv_gelu(x + 2 * hd, (size_t)m->head.dd);

    float *y = (float *)tv_malloc((size_t)m->head.out0.rows * sizeof(float));
    tv_linear_apply_single_thread(&m->head.out0, x, 1, y);
    free(x);
    tv_gelu(y, (size_t)m->head.out0.rows);
    float logit = 0.0f;
    tv_linear_apply_single_thread(&m->head.out2, y, 1, &logit);
    free(y);
    return tv_sigmoid(logit);
}
