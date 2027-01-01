#include "tv_internal.h"

#define TV_ZAP_FW 19
#define TV_ZAP_C3 128
#define TV_ZAP_FREQS 64

static void add_inplace(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] += b[i];
}

static void rms_norm_apply(const tv_rms_norm *n, float *x, int rows, int d) {
    float inv_d = 1.0f / (float)d;
    for (int r = 0; r < rows; r++) {
        float *row = x + (size_t)r * d;
        float s = 0.0f;
        for (int c = 0; c < d; c++) s += row[c] * row[c];
        float mult = n->scale / sqrtf(s * inv_d + n->eps2);
        for (int c = 0; c < d; c++) row[c] *= mult;
    }
}

static void cseq_norm_apply(const tv_cseq_norm *n, float *x, int rows, int d) {
    float inv_d = 1.0f / (float)d;
    float run = n->ballast_sum;
    for (int t = 0; t < rows; t++) {
        float *row = x + (size_t)t * d;
        float s = 0.0f;
        for (int c = 0; c < d; c++) s += row[c] * row[c];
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

/* 3x3 conv with optional freq pad, then Swash. Layout: t x f x c, row-major. */
static float *conv3_swash(const float *x, int t, int f, int cin, const tv_linear *lin,
                          int st, int sf, int pf, int pad, int *out_t, int *out_f) {
    int to = (t - 3) / st + 1;
    int fo = (f + 2 * pf - 3) / sf + 1;
    int n = lin->rows;
    if (to <= 0 || fo <= 0) {
        *out_t = 0;
        *out_f = 0;
        return NULL;
    }
    int k = 9 * cin;
    float *col = (float *)tv_malloc((size_t)to * fo * k * sizeof(float));
    for (int i = 0; i < to; i++) {
        for (int j = 0; j < fo; j++) {
            float *row = col + ((size_t)i * fo + j) * k;
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    int tt = i * st + a;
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
    float *y = (float *)tv_malloc((size_t)(to + 2 * pad) * fo * n * sizeof(float));
    memset(y, 0, (size_t)(to + 2 * pad) * fo * n * sizeof(float));
    tv_linear_apply(lin, col, to * fo, y + (size_t)pad * fo * n, NULL);
    tv_swash(y + (size_t)pad * fo * n, (size_t)to * fo * n);
    free(col);
    *out_t = to;
    *out_f = fo;
    return y;
}

static int zap_embed_forward(const tv_zap_embed *e, const float *feats, int t, float **out, int *out_tc) {
    int t0, f0, t1, f1, t2, f2;
    float *x0 = conv3_swash(feats, t, TV_FBANK_BINS, 1, &e->c0, 1, 1, 1, 0, &t0, &f0);
    if (!x0) return 0;
    float *x1 = conv3_swash(x0, t0, f0, 16, &e->c1, 2, 2, 0, 0, &t1, &f1);
    free(x0);
    if (!x1) return 0;
    float *rows = conv3_swash(x1, t1, f1, 64, &e->c2, 1, 2, 0, 3, &t2, &f2);
    free(x1);
    if (!rows || t2 <= 6) { free(rows); return 0; }
    int tc = t2 - 6;
    int row = TV_ZAP_FW * TV_ZAP_C3;
    float *z = (float *)tv_malloc((size_t)tc * row * sizeof(float));
    float *y = (float *)tv_malloc((size_t)row * sizeof(float));
    for (int i = 0; i < tc; i++) {
        for (int f = 0; f < TV_ZAP_FW; f++) {
            float *a = y + f * TV_ZAP_C3;
            memcpy(a, e->dw_b, (size_t)TV_ZAP_C3 * sizeof(float));
            int f0s = 3 - f; if (f0s < 0) f0s = 0;
            int f1s = 7; if (TV_ZAP_FW + 3 - f < f1s) f1s = TV_ZAP_FW + 3 - f;
            for (int dt = 0; dt < 7; dt++) {
                for (int df = f0s; df < f1s; df++) {
                    int ff = f + df - 3;
                    const float *w = e->dw_w + (size_t)(dt * 7 + df) * TV_ZAP_C3;
                    const float *xv = rows + ((size_t)(i + dt) * TV_ZAP_FW + ff) * TV_ZAP_C3;
                    for (int c = 0; c < TV_ZAP_C3; c++) a[c] += w[c] * xv[c];
                }
            }
        }
        float *h = (float *)tv_malloc((size_t)e->pw1.rows * TV_ZAP_FW * sizeof(float));
        tv_linear_apply_single_thread(&e->pw1, y, TV_ZAP_FW, h);
        tv_swash(h, (size_t)e->pw1.rows * TV_ZAP_FW);
        float *zb = z + (size_t)i * row;
        tv_linear_apply_single_thread(&e->pw2, h, TV_ZAP_FW, zb);
        add_inplace(zb, rows + (size_t)(3 + i) * row, row);
        free(h);
    }
    free(y);
    free(rows);
    float *emb = (float *)tv_malloc((size_t)tc * e->out.rows * sizeof(float));
    tv_linear_apply(&e->out, z, tc, emb, NULL);
    free(z);
    for (int i = 0; i < tc * e->out.rows; i++) emb[i] *= 0.15f;
    *out = emb;
    *out_tc = tc;
    return 1;
}

static float *angular_freq_basis(int t) {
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
        wr[k] = (k + 1 == TV_ZAP_FREQS) ? freqs[TV_ZAP_FREQS - 1] - freqs[TV_ZAP_FREQS - 2]
                                        : freqs[k + 1] - freqs[k];
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }
    int n_lags = 2 * t - 1;
    int nf2 = 2 * TV_ZAP_FREQS;
    float *basis = (float *)tv_calloc((size_t)n_lags * nf2, sizeof(float));
    int zero = t - 1;
    for (int k = 0; k < TV_ZAP_FREQS; k++) basis[zero * nf2 + k] = 1.0f;
    for (int d = 1; d < t; d++) {
        double dt = (double)d;
        double t2 = dt * dt;
        int pos = (zero + d) * nf2;
        int neg = (zero - d) * nf2;
        for (int k = 0; k < TV_ZAP_FREQS; k++) {
            double c = freqs[k];
            double ang = c * dt;
            double ang_r = (c - wr[k]) * dt;
            double ang_l = (c + wl[k]) * dt;
            double inv_sf = 1.0 / sf[k];
            float re = (float)((((cos(ang) - cos(ang_r)) / (wr[k] * t2) +
                                 (cos(ang) - cos(ang_l)) / (wl[k] * t2)) * inv_sf));
            float im = (float)((((sin(ang) - sin(ang_r)) / (wr[k] * t2) +
                                 (sin(ang) - sin(ang_l)) / (wl[k] * t2)) * inv_sf));
            basis[pos + k] = re;
            basis[pos + TV_ZAP_FREQS + k] = im;
            basis[neg + k] = re;
            basis[neg + TV_ZAP_FREQS + k] = -im;
        }
    }
    return basis;
}

static void zap_ffn_forward(const tv_zap_ffn *ff, const float *x, int t, float *y) {
    int hid = ff->in_proj.rows;
    float *h = (float *)tv_malloc((size_t)t * hid * sizeof(float));
    tv_linear_apply(&ff->in_proj, x, t, h, NULL);
    tv_silu(h, (size_t)t * hid);
    tv_linear_apply(&ff->out_proj, h, t, y, NULL);
    free(h);
}

static void zap_conv_forward(const tv_zap_conv *cv, const float *x, int t, float *out) {
    int d = cv->dim, k = cv->kernel, left = k - 1;
    float *xs = (float *)tv_malloc((size_t)t * d * sizeof(float));
    for (int i = 0; i < t * d; i++) xs[i] = x[i] * 3.0f;
    float *xy = (float *)tv_malloc((size_t)t * 2 * d * sizeof(float));
    tv_linear_apply(&cv->in_proj, xs, t, xy, NULL);
    free(xs);
    float *x_part = (float *)tv_malloc((size_t)t * d * sizeof(float));
    float *y_gate = (float *)tv_malloc((size_t)t * d * sizeof(float));
    for (int i = 0; i < t; i++) {
        memcpy(x_part + (size_t)i * d, xy + (size_t)i * 2 * d, (size_t)d * sizeof(float));
        memcpy(y_gate + (size_t)i * d, xy + (size_t)i * 2 * d + d, (size_t)d * sizeof(float));
    }
    free(xy);
    tv_sigmoid_inplace(y_gate, (size_t)t * d);
    float *h = (float *)tv_malloc((size_t)t * d * sizeof(float));
    float *cumsum = (float *)tv_calloc((size_t)d, sizeof(float));
    for (int i = 0; i < t; i++) {
        const float *cur = x_part + (size_t)i * d;
        for (int c = 0; c < d; c++) cumsum[c] += cur[c];
        float inv_n = 1.0f / (float)(i + 1);
        float *dst = h + (size_t)i * d;
        memset(dst, 0, (size_t)d * sizeof(float));
        int j0 = left > i ? left - i : 0;
        for (int j = j0; j < k; j++) {
            int ti = i + j - left;
            const float *w = cv->dw_w + (size_t)j * d;
            const float *xv = x_part + (size_t)ti * d;
            for (int c = 0; c < d; c++) dst[c] += w[c] * xv[c];
        }
        const float *yg = y_gate + (size_t)i * d;
        for (int c = 0; c < d; c++) dst[c] = (dst[c] + cumsum[c] * inv_n * cv->wm_w[c]) * yg[c];
    }
    free(cumsum);
    free(x_part);
    free(y_gate);
    tv_silu(h, (size_t)t * d);
    tv_linear_apply(&cv->out_proj, h, t, out, NULL);
    free(h);
}

static void zap_attn_forward(const tv_zap_attn *at, const float *x_qkp, const float *x_vg,
                             int t, int dim, const float *basis, int chunk_s, int left_chunks,
                             float *out) {
    int h = at->heads, qd = at->qd, pd = at->pd, vd = at->vd;
    int qdim = h * qd, vdim = h * vd;
    int qkp_dim = 2 * qdim + h * pd;
    int n_lags = 2 * t - 1;
    int nf2 = 2 * TV_ZAP_FREQS;

    float *xq = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    memcpy(xq, x_qkp, (size_t)t * dim * sizeof(float));
    rms_norm_apply(&at->in_norm, xq, t, dim);
    float *qkp = (float *)tv_malloc((size_t)t * qkp_dim * sizeof(float));
    tv_linear_apply(&at->qkp_in_proj, xq, t, qkp, NULL);
    free(xq);

    /* rwb = rel_w @ basis.T : (h*pd) x n_lags */
    int hpd = h * pd;
    float *rwb = (float *)tv_malloc((size_t)hpd * n_lags * sizeof(float));
    for (int r = 0; r < hpd; r++) {
        const float *w = at->rel_w + (size_t)r * nf2;
        for (int lag = 0; lag < n_lags; lag++) {
            const float *b = basis + (size_t)lag * nf2;
            float acc = 0.0f;
            for (int k = 0; k < nf2; k++) acc += w[k] * b[k];
            rwb[(size_t)r * n_lags + lag] = acc;
        }
    }

    float *vg = (float *)tv_malloc((size_t)t * 3 * vdim * sizeof(float));
    tv_linear_apply(&at->vg_in_proj, x_vg, t, vg, NULL);
    float *v_all = (float *)tv_malloc((size_t)t * vdim * sizeof(float));
    float *g_out = (float *)tv_malloc((size_t)t * vdim * sizeof(float));
    for (int i = 0; i < t; i++) {
        const float *src = vg + (size_t)i * 3 * vdim;
        float *v = v_all + (size_t)i * vdim;
        float *go = g_out + (size_t)i * vdim;
        for (int c = 0; c < vdim; c++) {
            float gin = tv_sigmoid(src[vdim + c]);
            v[c] = src[c] * gin;
            go[c] = tv_sigmoid(src[2 * vdim + c]);
        }
    }
    free(vg);

    float *wm = (float *)tv_malloc((size_t)t * vdim * sizeof(float));
    float *cumsum = (float *)tv_calloc((size_t)vdim, sizeof(float));
    for (int i = 0; i < t; i++) {
        float inv_n = 1.0f / (float)(i + 1);
        for (int c = 0; c < vdim; c++) {
            cumsum[c] += v_all[(size_t)i * vdim + c];
            wm[(size_t)i * vdim + c] = cumsum[c] * inv_n * at->wm_w[c];
        }
    }
    free(cumsum);

    float k_scale = 1.0f / sqrtf((float)qd);
    float *out_v = (float *)tv_calloc((size_t)t * vdim, sizeof(float));
    float *qh = (float *)tv_malloc((size_t)t * qd * sizeof(float));
    float *ph = (float *)tv_malloc((size_t)t * pd * sizeof(float));
    float *scores = (float *)tv_malloc((size_t)t * t * sizeof(float));
    float *pos_all = (float *)tv_malloc((size_t)t * n_lags * sizeof(float));
    float *packed = (float *)tv_malloc((size_t)t * vd * sizeof(float));
    for (int hi = 0; hi < h; hi++) {
        for (int i = 0; i < t; i++) {
            const float *row = qkp + (size_t)i * qkp_dim;
            for (int c = 0; c < qd; c++) qh[i * qd + c] = row[hi * qd + c] * k_scale;
            memcpy(ph + (size_t)i * pd, row + 2 * qdim + hi * pd, (size_t)pd * sizeof(float));
        }
        tv_gemm_attn_qk(qh, t, qkp, t, qd, qkp_dim, qdim + hi * qd, scores);
        const float *rwb_h = rwb + (size_t)hi * pd * n_lags;
        for (int i = 0; i < t; i++) {
            for (int lag = 0; lag < n_lags; lag++) {
                float acc = 0.0f;
                for (int c = 0; c < pd; c++) acc += ph[i * pd + c] * rwb_h[c * n_lags + lag];
                pos_all[i * n_lags + lag] = acc;
            }
        }
        for (int i = 0; i < t; i++) {
            float *srow = scores + (size_t)i * t;
            const float *prow = pos_all + (size_t)i * n_lags + (t - 1 - i);
            int lo_j = 0, hi_j = t;
            if (chunk_s > 0) {
                int tc = i / chunk_s;
                int lo_c = tc - left_chunks;
                if (lo_c < 0) lo_c = 0;
                lo_j = lo_c * chunk_s;
                hi_j = (tc + 1) * chunk_s;
                if (hi_j > t) hi_j = t;
            }
            for (int j = 0; j < t; j++) {
                srow[j] = (j < lo_j || j >= hi_j) ? -1000.0f : srow[j] + prow[j];
            }
            tv_softmax_inplace(srow, (size_t)t);
        }
        tv_gemm_attn_wv(scores, t, t, v_all, vd, vdim, hi * vd, packed);
        for (int i = 0; i < t; i++) {
            memcpy(out_v + (size_t)i * vdim + hi * vd, packed + (size_t)i * vd, (size_t)vd * sizeof(float));
        }
    }
    free(packed);

    for (int i = 0; i < t * vdim; i++) out_v[i] = (out_v[i] + wm[i]) * g_out[i];
    tv_linear_apply(&at->out_proj, out_v, t, out, NULL);

    free(qkp); free(rwb); free(v_all); free(g_out); free(wm); free(out_v);
    free(qh); free(ph); free(scores); free(pos_all);
}

static void zap_layer_forward(tv_zap_layer *ly, float *src, int t, int dim,
                              const float *basis, int chunk_s, int left_chunks) {
    float *orig = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    memcpy(orig, src, (size_t)t * dim * sizeof(float));
    float *tmp = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    zap_ffn_forward(&ly->ff1, src, t, tmp);
    add_inplace(src, tmp, t * dim);
    zap_attn_forward(&ly->attn, orig, src, t, dim, basis, chunk_s, left_chunks, tmp);
    add_inplace(src, tmp, t * dim);
    if (ly->has_conv) {
        zap_conv_forward(&ly->conv, src, t, tmp);
        add_inplace(src, tmp, t * dim);
        zap_ffn_forward(&ly->ff2, src, t, tmp);
        add_inplace(src, tmp, t * dim);
    }
    for (int i = 0; i < t * dim; i++) src[i] = orig[i] + 0.25f * (src[i] - orig[i]);
    cseq_norm_apply(&ly->norm, src, t, dim);
    free(orig);
    free(tmp);
}

static void zap_stack_forward(tv_zap_stack *st, float *x_full, int t_pad, int d0,
                              int chunk_size, int left_chunks) {
    int t = t_pad / st->ds;
    int full_dim = d0 * st->ds;
    int dim = st->dim;
    int chunk_s = (chunk_size >= st->ds) ? chunk_size / st->ds : 0;
    float *src = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    tv_linear_apply(&st->proj, x_full, t, src, NULL);
    float *bypass = (float *)tv_malloc((size_t)t * dim * sizeof(float));
    float r0 = st->residual_scales[0];
    for (int i = 0; i < t * dim; i++) {
        bypass[i] = r0 * src[i];
        src[i] *= st->input_scale;
    }
    float *basis = angular_freq_basis(t);
    for (int l = 0; l < st->n_layers; l++) {
        zap_layer_forward(&st->layers[l], src, t, dim, basis, chunk_s, left_chunks);
        float rl = st->residual_scales[l + 1];
        for (int i = 0; i < t * dim; i++) bypass[i] += rl * src[i];
    }
    free(src);
    free(basis);
    float *delta = (float *)tv_malloc((size_t)t * full_dim * sizeof(float));
    tv_linear_apply(&st->proj_t, bypass, t, delta, NULL);
    free(bypass);
    add_inplace(x_full, delta, t * full_dim);
    free(delta);
}

float *tv_zap_encode(const tinyasr_models *m, const float *feats, int t, int lang,
                     int chunk_size, int left_frames, int *out_te) {
    *out_te = 0;
    if (!m || !m->is_zap || t < 7) return NULL;
    float *e = NULL;
    int tc = 0;
    if (!zap_embed_forward(&m->zap.embed, feats, t, &e, &tc) || tc <= 0) {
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
        zap_stack_forward(&m->zap.stacks[s], e, t_pad, d0, chunk_size, left_chunks);
    }
    int t_out = (tc + m->zap.out_ds - 1) / m->zap.out_ds;
    int enc_dim = m->zap.enc_dim;
    rms_norm_apply(&m->zap.out_norm, e, t_out, enc_dim);
    *out_te = t_out;
    return e;
}

int tv_zap_chunk_slice(int te, int out_step, int *start, int *end) {
    int take = out_step < te ? out_step : te;
    if (take <= 0) return 0;
    int e = te - 2;
    if (e < take) e = take;
    *end = e;
    *start = e - take;
    return 1;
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
            tv_linear_free(&st->proj_t);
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
