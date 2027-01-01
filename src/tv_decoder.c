#include "tv_internal.h"
#include <ctype.h>

static tv_token *tv_decode_beam_rnnt(const tinyasr_models *m, const float *enc, int te, int lang, int beam,
                                     uint32_t frame0, const tv_ctx_graph *cg, int *out_n);
static tv_token *decode_tdt_beam(const tinyasr_models *m, const float *enc, int te, int lang, int beam,
                                 const tv_ctx_graph *cg, int *out_n);

static void emb_row_into(const tinyasr_models *m, uint32_t id, float *dst) {
    int d = m->dec_dim;
    if (id >= (uint32_t)m->dec_emb.vocab) {
        memset(dst, 0, (size_t)d * sizeof(float));
        return;
    }
    if (m->dec_emb.is_i8) {
        const int8_t *q = (const int8_t *)(m->dec_emb.q + (size_t)id * d);
        float s = m->dec_emb.s[id];
        for (int c = 0; c < d; c++) dst[c] = (float)q[c] * s;
    } else {
        memcpy(dst, m->dec_emb.f32 + (size_t)id * d, (size_t)d * sizeof(float));
    }
}

static void lstm_step(const tv_lstm *l, const float *x, float *h, float *c) {
    int n = l->hidden;
    float *g = (float *)tv_malloc((size_t)4 * n * sizeof(float));
    float *r = (float *)tv_malloc((size_t)4 * n * sizeof(float));
    tv_linear_apply_single_thread(&l->ih, x, 1, g);
    tv_linear_apply_single_thread(&l->hh, h, 1, r);
    for (int j = 0; j < 4 * n; j++) g[j] += r[j];
    for (int j = 0; j < n; j++) {
        float i_g = tv_sigmoid(g[j]);
        float f_g = tv_sigmoid(g[n + j]);
        float gg = tanhf(g[2 * n + j]);
        float o_g = tv_sigmoid(g[3 * n + j]);
        c[j] = f_g * c[j] + i_g * gg;
        h[j] = o_g * tanhf(c[j]);
    }
    free(g);
    free(r);
}

static void decoder_y(const tinyasr_models *m, const tv_decoding *dec, float *y) {
    int c = m->context;
    int d = m->dec_dim;
    float rows_stk[4096];
    float *rows = (c * d <= 4096) ? rows_stk : (float *)tv_malloc((size_t)c * d * sizeof(float));
    for (int i = 0; i < c; i++) {
        uint32_t tok = dec->ctx[dec->ctx_len - c + i];
        emb_row_into(m, tok, rows + (size_t)i * d);
    }
    if (m->has_conv2) {
        int k2 = m->conv2.k2;
        int k1 = m->dec_conv_k;
        float *h1 = (float *)tv_malloc((size_t)k2 * d * sizeof(float));
        for (int t = 0; t < k2; t++) {
            tv_dec_conv_g4(m->dec_conv_packed, rows + (size_t)t * d, d, k1, h1 + (size_t)t * d);
        }
        float *dw = (float *)tv_malloc((size_t)d * sizeof(float));
        for (int o = 0; o < d; o++) {
            float a = m->conv2.dw_b[o];
            for (int t = 0; t < k2; t++) a += m->conv2.dw_w[o * k2 + t] * h1[(size_t)t * d + o];
            dw[o] = a;
        }
        memcpy(y, h1 + (size_t)(k2 - 1) * d, (size_t)d * sizeof(float));
        float *vg = (float *)tv_malloc((size_t)d * sizeof(float));
        tv_linear_apply_single_thread(&m->conv2.lin_in, dw, 1, vg);
        int half = d / 2;
        float *mid = (float *)tv_malloc((size_t)half * sizeof(float));
        for (int j = 0; j < half; j++) {
            float g = vg[half + j];
            mid[j] = vg[j] * (g * tv_sigmoid(g));
        }
        float *res = (float *)tv_malloc((size_t)d * sizeof(float));
        tv_linear_apply_single_thread(&m->conv2.lin_out, mid, 1, res);
        for (int o = 0; o < d; o++) y[o] += m->conv2.gate * res[o];
        free(h1);
        free(dw);
        free(vg);
        free(mid);
        free(res);
    } else {
        tv_dec_conv_g4(m->dec_conv_packed, rows, d, m->dec_conv_k, y);
    }
    if (rows != rows_stk) free(rows);
}

static void dec_compute_out(const tinyasr_models *m, tv_decoding *dec) {
    int d = m->dec_dim;
    float y_stk[1024];
    float *y = (d <= 1024) ? y_stk : (float *)tv_malloc((size_t)d * sizeof(float));
    decoder_y(m, dec, y);
    if (m->has_lstm && dec->h) {
        float *p = (float *)tv_malloc((size_t)d * sizeof(float));
        tv_linear_apply_single_thread(&m->lstm.proj, dec->h, 1, p);
        for (int j = 0; j < d; j++) y[j] += m->lstm.gate * p[j];
        free(p);
    }
    if (m->has_lang_dec && m->lang_dec && dec->lang < m->n_langs) {
        const float *lv = m->lang_dec[dec->lang];
        for (int j = 0; j < d; j++) y[j] += lv[j];
    }
    tv_linear_apply_single_thread(&m->joiner.dec, y, 1, dec->out);
    if (y != y_stk) free(y);
}

void tv_dec_init(const tinyasr_models *m, tv_decoding *d, int lang) {
    memset(d, 0, sizeof(*d));
    d->ctx_cap = m->context + 32;
    d->ctx_len = m->context;
    d->ctx = (uint32_t *)tv_calloc((size_t)d->ctx_cap, sizeof(uint32_t));
    d->out = (float *)tv_malloc((size_t)m->joiner_dim * sizeof(float));
    d->lang = lang;
    if (m->has_lstm) {
        d->h = (float *)tv_calloc((size_t)m->lstm.hidden, sizeof(float));
        d->c = (float *)tv_calloc((size_t)m->lstm.hidden, sizeof(float));
        float *blank = (float *)tv_malloc((size_t)m->dec_dim * sizeof(float));
        emb_row_into(m, 0, blank);
        lstm_step(&m->lstm, blank, d->h, d->c);
        free(blank);
    }
    dec_compute_out(m, d);
}

void tv_dec_free(tv_decoding *d) {
    if (!d) return;
    free(d->ctx);
    free(d->out);
    free(d->h);
    free(d->c);
    memset(d, 0, sizeof(*d));
}

static void dec_advance(const tinyasr_models *m, tv_decoding *d, uint32_t id) {
    if (d->ctx_len >= d->ctx_cap) {
        d->ctx_cap *= 2;
        d->ctx = (uint32_t *)tv_xrealloc(d->ctx, (size_t)d->ctx_cap * sizeof(uint32_t));
    }
    d->ctx[d->ctx_len++] = id;
    if (m->has_lstm && d->h) {
        float *emb = (float *)tv_malloc((size_t)m->dec_dim * sizeof(float));
        emb_row_into(m, id, emb);
        lstm_step(&m->lstm, emb, d->h, d->c);
        free(emb);
    }
    dec_compute_out(m, d);
}

void tv_dec_copy(const tinyasr_models *m, const tv_decoding *src, tv_decoding *dst) {
    memset(dst, 0, sizeof(*dst));
    dst->ctx_cap = src->ctx_cap;
    dst->ctx_len = src->ctx_len;
    dst->ctx = (uint32_t *)tv_malloc((size_t)src->ctx_cap * sizeof(uint32_t));
    memcpy(dst->ctx, src->ctx, (size_t)src->ctx_len * sizeof(uint32_t));
    dst->out = (float *)tv_malloc((size_t)m->joiner_dim * sizeof(float));
    memcpy(dst->out, src->out, (size_t)m->joiner_dim * sizeof(float));
    dst->lang = src->lang;
    dst->skip = src->skip;
    dst->run = src->run;
    dst->ctx_state = src->ctx_state;
    if (src->h && m->has_lstm) {
        dst->h = (float *)tv_malloc((size_t)m->lstm.hidden * sizeof(float));
        dst->c = (float *)tv_malloc((size_t)m->lstm.hidden * sizeof(float));
        memcpy(dst->h, src->h, (size_t)m->lstm.hidden * sizeof(float));
        memcpy(dst->c, src->c, (size_t)m->lstm.hidden * sizeof(float));
    }
}

static void dec_copy(const tinyasr_models *m, const tv_decoding *src, tv_decoding *dst) { tv_dec_copy(m, src, dst); }

static int argmax_from(const float *v, int n, int from) {
    int best = from;
    for (int i = from + 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

static int best_boosted(const float *logit, int vn, const uint32_t *ids, const tv_ctx_graph *cg, uint16_t state) {
    int best = 0;
    float mx = logit[0];
    if (cg && ids[0] != 0) mx += tv_ctx_delta(cg, state, ids[0]);
    for (int k = 1; k < vn; k++) {
        float sc = logit[k];
        if (cg && ids[k] != 0) sc += tv_ctx_delta(cg, state, ids[k]);
        if (sc > mx) {
            mx = sc;
            best = k;
        }
    }
    return best;
}

static tv_token *decode_tdt_greedy(const tinyasr_models *m, const float *enc, int te, int lang, tv_decoding *dec,
                                   uint32_t frame0, const tv_ctx_graph *cg, int *out_n) {
    *out_n = 0;
    if (te <= 0) return NULL;
    int jd = m->joiner_dim;
    const tv_linear *out_lin = &m->joiner.out[lang];
    const uint32_t *ids = m->joiner.out_ids[lang];
    int vn = m->joiner.out_len[lang];
    int dn = m->dur.rows;
    float *ep = (float *)tv_malloc((size_t)te * jd * sizeof(float));
    tv_linear_apply(&m->joiner.enc, enc, te, ep, m->pool);
    float *h = (float *)tv_malloc((size_t)jd * sizeof(float));
    float *logit = (float *)tv_malloc((size_t)vn * sizeof(float));
    float *dl = (float *)tv_malloc((size_t)dn * sizeof(float));
    int cap = 64, n = 0;
    tv_token *toks = (tv_token *)tv_malloc((size_t)cap * sizeof(tv_token));
    int i = dec->skip;
    while (i < te) {
        const float *e = ep + (size_t)i * jd;
        for (int c = 0; c < jd; c++) h[c] = e[c] + dec->out[c];
        tv_tanh_inplace(h, (size_t)jd);
        tv_linear_apply_single_thread(out_lin, h, 1, logit);
        tv_linear_apply_single_thread(&m->dur, h, 1, dl);
        int best = best_boosted(logit, vn, ids, cg, dec->ctx_state);
        uint32_t id = ids[best];
        int d;
        if (id == 0) {
            d = argmax_from(dl, dn, 1);
            dec->run = 0;
        } else {
            d = argmax_from(dl, dn, 0);
            if (cg) {
                float delta = 0.0f;
                dec->ctx_state = tv_ctx_step(cg, dec->ctx_state, id, &delta);
            }
            float mx = logit[0];
            for (int k = 1; k < vn; k++)
                if (logit[k] > mx) mx = logit[k];
            float lse = tv_log_sum_exp(logit, (size_t)vn, mx);
            if (n >= cap) {
                cap *= 2;
                toks = (tv_token *)tv_xrealloc(toks, (size_t)cap * sizeof(tv_token));
            }
            toks[n].id = id;
            toks[n].frame = frame0 + (uint32_t)i;
            toks[n].logp = mx - lse;
            n++;
            dec_advance(m, dec, id);
            dec->run = (d == 0) ? dec->run + 1 : 0;
            if (dec->run >= 5) {
                d = 1;
                dec->run = 0;
            }
        }
        if (d < 1 && id == 0) d = 1;
        i += d;
    }
    dec->skip = i - te;
    free(h);
    free(logit);
    free(dl);
    free(ep);
    *out_n = n;
    return toks;
}

tv_token *tv_decode_greedy(const tinyasr_models *m, const float *enc, int te, int lang, tv_decoding *dec,
                           uint32_t frame0, int *out_n) {
    return tv_decode_greedy_ctx(m, enc, te, lang, dec, frame0, NULL, out_n);
}

tv_token *tv_decode_greedy_ctx(const tinyasr_models *m, const float *enc, int te, int lang, tv_decoding *dec,
                               uint32_t frame0, const tv_ctx_graph *cg, int *out_n) {
    if (m->has_dur) return decode_tdt_greedy(m, enc, te, lang, dec, frame0, cg, out_n);
    *out_n = 0;
    if (te <= 0) return NULL;
    int jd = m->joiner_dim;
    const tv_linear *out_lin = &m->joiner.out[lang];
    const uint32_t *ids = m->joiner.out_ids[lang];
    int vn = m->joiner.out_len[lang];

    float *ep = (float *)tv_malloc((size_t)te * jd * sizeof(float));
    tv_linear_apply(&m->joiner.enc, enc, te, ep, m->pool);

    float h_stk[1024];
    float logit_stk[2048];
    float *h = (jd <= 1024) ? h_stk : (float *)tv_malloc((size_t)jd * sizeof(float));
    float *logit = (vn <= 2048) ? logit_stk : (float *)tv_malloc((size_t)vn * sizeof(float));

    int cap = 64, n = 0;
    tv_token *toks = (tv_token *)tv_malloc((size_t)cap * sizeof(tv_token));

    for (int i = 0; i < te; i++) {
        const float *e = ep + (size_t)i * jd;
        for (int sym = 0; sym < TV_MAX_SYM; sym++) {
            for (int c = 0; c < jd; c++) h[c] = e[c] + dec->out[c];
            tv_tanh_inplace(h, (size_t)jd);
            tv_linear_apply_single_thread(out_lin, h, 1, logit);
            int best = best_boosted(logit, vn, ids, cg, dec->ctx_state);
            float mx = logit[0];
            for (int k = 1; k < vn; k++)
                if (logit[k] > mx) mx = logit[k];
            uint32_t id = ids[best];
            if (id == 0) break;
            float lse = tv_log_sum_exp(logit, (size_t)vn, mx);
            if (cg) {
                float delta = 0.0f;
                dec->ctx_state = tv_ctx_step(cg, dec->ctx_state, id, &delta);
            }
            if (n >= cap) {
                cap *= 2;
                toks = (tv_token *)tv_xrealloc(toks, (size_t)cap * sizeof(tv_token));
            }
            toks[n].id = id;
            toks[n].frame = frame0 + (uint32_t)i;
            toks[n].logp = mx - lse;
            n++;
            dec_advance(m, dec, id);
        }
    }
    if (logit != logit_stk) free(logit);
    if (h != h_stk) free(h);
    free(ep);
    *out_n = n;
    return toks;
}

/* ---------- Modified Beam Search (icefall / TinyASR compatible) ---------- */
typedef struct {
    tv_token *toks;
    int n_toks;
    int cap_toks;
    tv_decoding dec;
    float logp;
    int pending;
    uint16_t ctx_state;
} tv_hyp;

static void hyp_free(tv_hyp *h) {
    free(h->toks);
    tv_dec_free(&h->dec);
}

static int hyps_same(const tv_hyp *a, const tv_hyp *b) {
    if (a->n_toks != b->n_toks) return 0;
    for (int i = 0; i < a->n_toks; i++) {
        if (a->toks[i].id != b->toks[i].id) return 0;
    }
    return 1;
}

tv_token *tv_decode_beam(const tinyasr_models *m, const float *enc, int te, int lang, int beam, uint32_t frame0,
                         int *out_n) {
    tv_decoding d;
    tv_dec_init(m, &d, lang);
    tv_token *t = tv_decode_search(m, enc, te, lang, &d, beam, frame0, NULL, out_n);
    tv_dec_free(&d);
    return t;
}

tv_token *tv_decode_search(const tinyasr_models *m, const float *enc, int te, int lang, tv_decoding *dec, int beam,
                           uint32_t frame0, const tv_ctx_graph *cg, int *out_n) {
    if (beam <= 1 || te <= 0) {
        return tv_decode_greedy_ctx(m, enc, te, lang, dec, frame0, cg, out_n);
    }
    int g_n = 0;
    tv_decoding gdec;
    tv_dec_copy(m, dec, &gdec);
    tv_token *greedy = tv_decode_greedy_ctx(m, enc, te, lang, &gdec, frame0, cg, &g_n);

    int b_n = 0;
    tv_token *beam_toks = NULL;
    if (m->has_dur) {
        beam_toks = decode_tdt_beam(m, enc, te, lang, beam, cg, &b_n);
    } else {
        /* RNN-T beam currently ignores streaming decoder state and starts fresh, matching full-context use. */
        beam_toks = tv_decode_beam_rnnt(m, enc, te, lang, beam, frame0, cg, &b_n);
    }
    /* Keep greedy when the beam drops most of the text (known RNN-T / TDT failure on fast speech). */
    if (!beam_toks || b_n * 2 < g_n) {
        free(beam_toks);
        tv_dec_free(dec);
        *dec = gdec;
        *out_n = g_n;
        return greedy;
    }
    free(greedy);
    tv_dec_free(&gdec);
    *out_n = b_n;
    return beam_toks;
}

static tv_token *tv_decode_beam_rnnt(const tinyasr_models *m, const float *enc, int te, int lang, int beam,
                                     uint32_t frame0, const tv_ctx_graph *cg, int *out_n) {
    *out_n = 0;
    if (te <= 0) return NULL;
    if (beam > 16) beam = 16;

    int jd = m->joiner_dim;
    const tv_linear *out_lin = &m->joiner.out[lang];
    const uint32_t *ids = m->joiner.out_ids[lang];
    int vn = m->joiner.out_len[lang];

    float *ep = (float *)tv_malloc((size_t)te * jd * sizeof(float));
    tv_linear_apply(&m->joiner.enc, enc, te, ep, m->pool);

    tv_hyp *hyps = (tv_hyp *)tv_calloc((size_t)beam, sizeof(tv_hyp));
    tv_hyp *next = (tv_hyp *)tv_calloc((size_t)beam, sizeof(tv_hyp));
    int nh = 1;
    hyps[0].cap_toks = 64;
    hyps[0].toks = (tv_token *)tv_malloc(64 * sizeof(tv_token));
    hyps[0].n_toks = 0;
    hyps[0].logp = 0.0f;
    tv_dec_init(m, &hyps[0].dec, lang);

    float *hrows = (float *)tv_malloc((size_t)beam * jd * sizeof(float));
    float *logits = (float *)tv_malloc((size_t)beam * vn * sizeof(float));

    typedef struct {
        float score;
        int hi;
        int k;
        float lp;
    } cand_t;
    cand_t cand[20];

    for (int i = 0; i < te; i++) {
        const float *e = ep + (size_t)i * jd;
        for (int hi = 0; hi < nh; hi++) {
            float *hr = hrows + (size_t)hi * jd;
            const float *do_ = hyps[hi].dec.out;
            for (int c = 0; c < jd; c++) hr[c] = e[c] + do_[c];
            tv_tanh_inplace(hr, (size_t)jd);
        }
        tv_linear_apply_single_thread(out_lin, hrows, nh, logits);

        int n_cand = 0;
        for (int hi = 0; hi < nh; hi++) {
            const float *lg = logits + (size_t)hi * vn;
            float mx = lg[0];
            for (int k = 1; k < vn; k++)
                if (lg[k] > mx) mx = lg[k];
            float lse = tv_log_sum_exp(lg, (size_t)vn, mx);
            float base_lp = hyps[hi].logp;
            for (int k = 0; k < vn; k++) {
                float lp = lg[k] - lse;
                float sc = base_lp + lp;
                if (cg && ids[k] != 0) sc += tv_ctx_delta(cg, hyps[hi].ctx_state, ids[k]);
                if (n_cand < beam || sc > cand[n_cand - 1].score) {
                    int pos = n_cand;
                    while (pos > 0 && sc > cand[pos - 1].score) pos--;
                    if (n_cand < beam) n_cand++;
                    for (int j = n_cand - 1; j > pos; j--) cand[j] = cand[j - 1];
                    cand[pos].score = sc;
                    cand[pos].hi = hi;
                    cand[pos].k = k;
                    cand[pos].lp = lp;
                }
            }
        }

        int n_next = 0;
        for (int ci = 0; ci < n_cand; ci++) {
            const tv_hyp *src = &hyps[cand[ci].hi];
            uint32_t id = ids[cand[ci].k];
            tv_hyp tmp;
            tmp.n_toks = src->n_toks + (id != 0 ? 1 : 0);
            tmp.cap_toks = tmp.n_toks > src->cap_toks ? src->cap_toks * 2 : src->cap_toks;
            tmp.toks = (tv_token *)tv_malloc((size_t)tmp.cap_toks * sizeof(tv_token));
            if (src->n_toks > 0) memcpy(tmp.toks, src->toks, (size_t)src->n_toks * sizeof(tv_token));
            if (id != 0) {
                tmp.toks[src->n_toks].id = id;
                tmp.toks[src->n_toks].frame = frame0 + (uint32_t)i;
                tmp.toks[src->n_toks].logp = cand[ci].lp;
            }
            tmp.logp = cand[ci].score;
            tmp.pending = (id != 0);
            tmp.ctx_state = src->ctx_state;
            memset(&tmp.dec, 0, sizeof(tmp.dec));
            if (cg && id != 0) {
                float delta = 0.0f;
                tmp.ctx_state = tv_ctx_step(cg, src->ctx_state, id, &delta);
            }

            int merged = 0;
            for (int ni = 0; ni < n_next; ni++) {
                if (hyps_same(&next[ni], &tmp)) {
                    float a = next[ni].logp > tmp.logp ? next[ni].logp : tmp.logp;
                    float b = next[ni].logp < tmp.logp ? next[ni].logp : tmp.logp;
                    next[ni].logp = a + log1pf(tv_fast_exp(b - a));
                    free(tmp.toks);
                    merged = 1;
                    break;
                }
            }
            if (!merged) {
                dec_copy(m, &src->dec, &tmp.dec);
                next[n_next++] = tmp;
            }
        }
        if (n_next == 0) continue;
        for (int hi = 0; hi < nh; hi++) hyp_free(&hyps[hi]);
        for (int ni = 0; ni < n_next; ni++) {
            if (next[ni].pending) {
                dec_advance(m, &next[ni].dec, next[ni].toks[next[ni].n_toks - 1].id);
                next[ni].pending = 0;
            }
            hyps[ni] = next[ni];
        }
        nh = n_next;
    }

    if (cg) {
        for (int hi = 0; hi < nh; hi++) hyps[hi].logp += tv_ctx_finalize(cg, hyps[hi].ctx_state);
    }
    int best = 0;
    for (int hi = 1; hi < nh; hi++)
        if (hyps[hi].logp > hyps[best].logp) best = hi;

    int n_out = hyps[best].n_toks;
    tv_token *out = (tv_token *)tv_malloc((size_t)(n_out ? n_out : 1) * sizeof(tv_token));
    if (n_out > 0) memcpy(out, hyps[best].toks, (size_t)n_out * sizeof(tv_token));

    for (int hi = 0; hi < nh; hi++) hyp_free(&hyps[hi]);
    free(hyps);
    free(next);
    free(hrows);
    free(logits);
    free(ep);
    *out_n = n_out;
    return out;
}

static tv_token *decode_tdt_beam(const tinyasr_models *m, const float *enc, int te, int lang, int beam,
                                 const tv_ctx_graph *cg, int *out_n) {
    *out_n = 0;
    if (te <= 0) return NULL;
    if (beam > 8) beam = 8;
    int jd = m->joiner_dim;
    const tv_linear *out_lin = &m->joiner.out[lang];
    const uint32_t *ids = m->joiner.out_ids[lang];
    int vn = m->joiner.out_len[lang];
    int dn = m->dur.rows;
    float *ep = (float *)tv_malloc((size_t)te * jd * sizeof(float));
    tv_linear_apply(&m->joiner.enc, enc, te, ep, m->pool);

    typedef struct {
        tv_hyp *hyps;
        int n;
        int cap;
    } bucket_t;
    bucket_t *buckets = (bucket_t *)tv_calloc((size_t)te, sizeof(bucket_t));
    tv_hyp *done = NULL;
    int n_done = 0, cap_done = 0;

    buckets[0].cap = beam;
    buckets[0].hyps = (tv_hyp *)tv_calloc((size_t)beam, sizeof(tv_hyp));
    buckets[0].hyps[0].cap_toks = 64;
    buckets[0].hyps[0].toks = (tv_token *)tv_malloc(64 * sizeof(tv_token));
    tv_dec_init(m, &buckets[0].hyps[0].dec, lang);
    buckets[0].n = 1;

    float *hrow = (float *)tv_malloc((size_t)jd * sizeof(float));
    float *logit = (float *)tv_malloc((size_t)vn * sizeof(float));
    float *dl = (float *)tv_malloc((size_t)dn * sizeof(float));

    for (int i = 0; i < te; i++) {
        tv_hyp *cur = buckets[i].hyps;
        int ncur = buckets[i].n;
        for (int round = 0; round <= 5 && ncur > 0; round++) {
            /* keep top `beam` */
            for (int a = 0; a < ncur; a++) {
                int best = a;
                for (int b = a + 1; b < ncur; b++)
                    if (cur[b].logp > cur[best].logp) best = b;
                if (best != a) {
                    tv_hyp tmp = cur[a];
                    cur[a] = cur[best];
                    cur[best] = tmp;
                }
            }
            if (ncur > beam) {
                for (int a = beam; a < ncur; a++) hyp_free(&cur[a]);
                ncur = beam;
            }
            for (int hi = 0; hi < ncur; hi++) {
                if (cur[hi].pending) {
                    dec_advance(m, &cur[hi].dec, cur[hi].toks[cur[hi].n_toks - 1].id);
                    cur[hi].pending = 0;
                }
            }
            tv_hyp *stay = (tv_hyp *)tv_calloc((size_t)ncur * 8 * (size_t)dn + 8, sizeof(tv_hyp));
            int n_stay = 0;
            const float *e = ep + (size_t)i * jd;
            for (int hi = 0; hi < ncur; hi++) {
                for (int c = 0; c < jd; c++) hrow[c] = e[c] + cur[hi].dec.out[c];
                tv_tanh_inplace(hrow, (size_t)jd);
                tv_linear_apply_single_thread(out_lin, hrow, 1, logit);
                tv_linear_apply_single_thread(&m->dur, hrow, 1, dl);
                float mx = logit[0];
                for (int k = 1; k < vn; k++)
                    if (logit[k] > mx) mx = logit[k];
                float lse = tv_log_sum_exp(logit, (size_t)vn, mx);
                float dmx = dl[0];
                for (int k = 1; k < dn; k++)
                    if (dl[k] > dmx) dmx = dl[k];
                float dlse = tv_log_sum_exp(dl, (size_t)dn, dmx);

                int topk[8];
                float topv[8];
                int nt = 0;
                int kk = beam < vn ? beam : vn;
                if (kk > 8) kk = 8;
                for (int k = 0; k < vn; k++) {
                    float biased = (logit[k] - lse);
                    if (cg && ids[k] != 0) biased += tv_ctx_delta(cg, cur[hi].ctx_state, ids[k]);
                    if (nt < kk || biased > topv[nt - 1]) {
                        int pos = nt;
                        while (pos > 0 && biased > topv[pos - 1]) pos--;
                        if (nt < kk) nt++;
                        for (int j = nt - 1; j > pos; j--) {
                            topv[j] = topv[j - 1];
                            topk[j] = topk[j - 1];
                        }
                        topv[pos] = biased;
                        topk[pos] = k;
                    }
                }
                for (int ti = 0; ti < nt; ti++) {
                    int k = topk[ti];
                    uint32_t id = ids[k];
                    for (int d = 0; d < dn; d++) {
                        if (id == 0 && d == 0) continue;
                        float score = cur[hi].logp + topv[ti] + (dl[d] - dlse);
                        tv_hyp nhyp;
                        memset(&nhyp, 0, sizeof(nhyp));
                        nhyp.n_toks = cur[hi].n_toks + (id != 0 ? 1 : 0);
                        nhyp.cap_toks = nhyp.n_toks > 0 ? nhyp.n_toks : 1;
                        nhyp.toks = (tv_token *)tv_malloc((size_t)nhyp.cap_toks * sizeof(tv_token));
                        if (cur[hi].n_toks > 0)
                            memcpy(nhyp.toks, cur[hi].toks, (size_t)cur[hi].n_toks * sizeof(tv_token));
                        if (id != 0) {
                            nhyp.toks[cur[hi].n_toks].id = id;
                            nhyp.toks[cur[hi].n_toks].frame = (uint32_t)i;
                            nhyp.toks[cur[hi].n_toks].logp = logit[k] - lse;
                            nhyp.pending = 1;
                            nhyp.ctx_state = cur[hi].ctx_state;
                            if (cg) {
                                float delta = 0;
                                nhyp.ctx_state = tv_ctx_step(cg, cur[hi].ctx_state, id, &delta);
                            }
                        } else {
                            nhyp.ctx_state = cur[hi].ctx_state;
                        }
                        nhyp.logp = score;
                        tv_dec_copy(m, &cur[hi].dec, &nhyp.dec);
                        if (d == 0) {
                            stay[n_stay++] = nhyp;
                        } else if (i + d >= te) {
                            if (n_done >= cap_done) {
                                cap_done = cap_done ? cap_done * 2 : 16;
                                done = (tv_hyp *)tv_xrealloc(done, (size_t)cap_done * sizeof(tv_hyp));
                            }
                            done[n_done++] = nhyp;
                        } else {
                            bucket_t *b = &buckets[i + d];
                            if (b->n >= b->cap) {
                                int nc = b->cap ? b->cap * 2 : 8;
                                b->hyps = (tv_hyp *)tv_xrealloc(b->hyps, (size_t)nc * sizeof(tv_hyp));
                                b->cap = nc;
                            }
                            b->hyps[b->n++] = nhyp;
                        }
                    }
                }
            }
            for (int hi = 0; hi < ncur; hi++) hyp_free(&cur[hi]);
            free(cur);
            cur = stay;
            ncur = n_stay;
            buckets[i].hyps = NULL;
            buckets[i].n = 0;
        }
        /* leftover zero-duration hyps: force advance one frame */
        for (int hi = 0; hi < ncur; hi++) {
            if (cur[hi].pending) {
                dec_advance(m, &cur[hi].dec, cur[hi].toks[cur[hi].n_toks - 1].id);
                cur[hi].pending = 0;
            }
            if (i + 1 >= te) {
                if (n_done >= cap_done) {
                    cap_done = cap_done ? cap_done * 2 : 16;
                    done = (tv_hyp *)tv_xrealloc(done, (size_t)cap_done * sizeof(tv_hyp));
                }
                done[n_done++] = cur[hi];
            } else {
                bucket_t *b = &buckets[i + 1];
                if (b->n >= b->cap) {
                    int nc = b->cap ? b->cap * 2 : 8;
                    b->hyps = (tv_hyp *)tv_xrealloc(b->hyps, (size_t)nc * sizeof(tv_hyp));
                    b->cap = nc;
                }
                b->hyps[b->n++] = cur[hi];
            }
        }
        free(cur);
        buckets[i].hyps = NULL;
        buckets[i].n = 0;
    }

    tv_token *out = NULL;
    if (n_done > 0) {
        if (cg) {
            for (int i = 0; i < n_done; i++) done[i].logp += tv_ctx_finalize(cg, done[i].ctx_state);
        }
        int best = 0;
        for (int i = 1; i < n_done; i++)
            if (done[i].logp > done[best].logp) best = i;
        int n_out = done[best].n_toks;
        out = (tv_token *)tv_malloc((size_t)(n_out ? n_out : 1) * sizeof(tv_token));
        if (n_out > 0) memcpy(out, done[best].toks, (size_t)n_out * sizeof(tv_token));
        *out_n = n_out;
    }
    for (int i = 0; i < n_done; i++) hyp_free(&done[i]);
    free(done);
    for (int i = 0; i < te; i++) {
        for (int h = 0; h < buckets[i].n; h++) hyp_free(&buckets[i].hyps[h]);
        free(buckets[i].hyps);
    }
    free(buckets);
    free(hrow);
    free(logit);
    free(dl);
    free(ep);
    return out;
}

/* ---------- Text assembly, timestamps, formatting, JSON ---------- */
static void str_append(char **buf, size_t *len, size_t *cap, const char *s, size_t slen) {
    if (*len + slen + 1 > *cap) {
        size_t nc = *cap ? *cap * 2 : 128;
        while (nc < *len + slen + 1) nc *= 2;
        *buf = (char *)tv_xrealloc(*buf, nc);
        *cap = nc;
    }
    memcpy(*buf + *len, s, slen);
    *len += slen;
    (*buf)[*len] = '\0';
}

static int is_sentence_end_utf8(const char *s, const tv_lang_info *li) {
    size_t n = strlen(s);
    if (n == 0) return 0;
    if (n >= 1 && (s[n - 1] == '.' || s[n - 1] == '?' || s[n - 1] == '!')) return 1;
    if (n >= 3 && memcmp(s + n - 3, "\xe2\x80\xa6", 3) == 0) return 1; /* … */
    if (li && li->ends && li->ends[0]) {
        size_t el = strlen(li->ends);
        if (n >= 1 && el > 0 && strstr(li->ends, s + n - 1)) return 1;
    }
    return 0;
}

tv_word *tv_tokens_to_words(const tinyasr_models *m, const tv_token *toks, int n_toks, int lang, float t0,
                            int capitalize_first, int force_end_stop, int *out_n) {
    *out_n = 0;
    if (!toks || n_toks <= 0) return NULL;
    const tv_lang_info *li = (lang >= 0 && lang < m->n_langs) ? &m->langs[lang] : NULL;
    const float LAG = 0.32f;

    int cap = 32, n = 0;
    tv_word *ws = (tv_word *)tv_calloc((size_t)cap, sizeof(tv_word));
    size_t *wcap = (size_t *)tv_calloc((size_t)cap, sizeof(size_t));
    size_t *wlen = (size_t *)tv_calloc((size_t)cap, sizeof(size_t));

    for (int i = 0; i < n_toks; i++) {
        if (toks[i].id == TV_EOU_TOKEN) continue;
        const char *p = (toks[i].id < (uint32_t)m->n_pieces) ? m->pieces[toks[i].id] : "";
        if (!p[0]) continue;
        float t = t0 + (float)toks[i].frame * 0.04f;
        int starts_word = (strncmp(p, "\xe2\x96\x81", 3) == 0); /* ▁ */
        const char *clean = starts_word ? p + 3 : p;

        if (!starts_word && n > 0) {
            str_append(&ws[n - 1].text, &wlen[n - 1], &wcap[n - 1], clean, strlen(clean));
            ws[n - 1].end = t;
            ws[n - 1].logp = toks[i].logp;
            for (const char *q = clean; *q; q++) {
                if (isalnum((unsigned char)*q)) {
                    ws[n - 1].t_last_alnum = t;
                    break;
                }
            }
        } else if (clean[0]) {
            if (n >= cap) {
                int nc = cap * 2;
                ws = (tv_word *)tv_xrealloc(ws, (size_t)nc * sizeof(tv_word));
                wcap = (size_t *)tv_xrealloc(wcap, (size_t)nc * sizeof(size_t));
                wlen = (size_t *)tv_xrealloc(wlen, (size_t)nc * sizeof(size_t));
                memset(ws + cap, 0, (size_t)(nc - cap) * sizeof(tv_word));
                memset(wcap + cap, 0, (size_t)(nc - cap) * sizeof(size_t));
                memset(wlen + cap, 0, (size_t)(nc - cap) * sizeof(size_t));
                cap = nc;
            }
            str_append(&ws[n].text, &wlen[n], &wcap[n], clean, strlen(clean));
            ws[n].start = t;
            ws[n].end = t;
            ws[n].t_last_alnum = t;
            ws[n].logp = toks[i].logp;
            n++;
        }
    }
    free(wcap);
    free(wlen);

    /* Apply latency-corrected monotonic spans + sentence capitalization */
    float from = t0;
    int cap_next = capitalize_first;
    for (int i = 0; i < n; i++) {
        float s = ws[i].start - LAG;
        if (s < from) s = from;
        float e = ws[i].t_last_alnum + 0.04f - LAG;
        if (e < s + 0.04f) e = s + 0.04f;
        ws[i].start = s;
        ws[i].end = e;
        from = e;

        if (cap_next && ws[i].text && isalpha((unsigned char)ws[i].text[0])) {
            ws[i].text[0] = (char)toupper((unsigned char)ws[i].text[0]);
        }
        cap_next = is_sentence_end_utf8(ws[i].text, li);
    }
    if (force_end_stop && n > 0 && !is_sentence_end_utf8(ws[n - 1].text, li)) {
        const char *stop = (li && li->full_stop && li->full_stop[0]) ? li->full_stop : ".";
        size_t sl = strlen(ws[n - 1].text);
        size_t fl = strlen(stop);
        ws[n - 1].text = (char *)tv_xrealloc(ws[n - 1].text, sl + fl + 1);
        memcpy(ws[n - 1].text + sl, stop, fl + 1);
    }
    *out_n = n;
    return ws;
}

void tv_words_free(tv_word *ws, int n) {
    if (!ws) return;
    for (int i = 0; i < n; i++) free(ws[i].text);
    free(ws);
}

void tv_json_append_escaped(char **buf, size_t *len, size_t *cap, const char *s) {
    str_append(buf, len, cap, "\"", 1);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*p == '"' || *p == '\\') {
                char esc[2] = {'\\', (char)*p};
                str_append(buf, len, cap, esc, 2);
            } else if (*p == '\n') {
                str_append(buf, len, cap, "\\n", 2);
            } else if (*p == '\r') {
                str_append(buf, len, cap, "\\r", 2);
            } else if (*p == '\t') {
                str_append(buf, len, cap, "\\t", 2);
            } else if (*p < 0x20) {
                char u[8];
                snprintf(u, sizeof(u), "\\u%04x", *p);
                str_append(buf, len, cap, u, 6);
            } else {
                char ch = (char)*p;
                str_append(buf, len, cap, &ch, 1);
            }
        }
    }
    str_append(buf, len, cap, "\"", 1);
}

char *tv_words_to_json_array(const tv_word *ws, int n) {
    char *buf = NULL;
    size_t len = 0, cap = 0;
    str_append(&buf, &len, &cap, "[", 1);
    for (int i = 0; i < n; i++) {
        if (i > 0) str_append(&buf, &len, &cap, ",", 1);
        str_append(&buf, &len, &cap, "{\"text\":", 8);
        tv_json_append_escaped(&buf, &len, &cap, ws[i].text);
        char num[64];
        int nl = snprintf(num, sizeof(num), ",\"start\":%.2f,\"end\":%.2f}", ws[i].start, ws[i].end);
        str_append(&buf, &len, &cap, num, (size_t)nl);
    }
    str_append(&buf, &len, &cap, "]", 1);
    return buf;
}
