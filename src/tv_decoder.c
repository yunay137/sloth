#include "tv_internal.h"
#include <ctype.h>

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

static void dec_compute_out(const tinyasr_models *m, tv_decoding *dec) {
    int c = m->context;
    int d = m->dec_dim;
    float rows_stk[4096];
    float y_stk[1024];
    float *rows = (c * d <= 4096) ? rows_stk : (float *)tv_malloc((size_t)c * d * sizeof(float));
    float *y = (d <= 1024) ? y_stk : (float *)tv_malloc((size_t)d * sizeof(float));
    for (int i = 0; i < c; i++) {
        uint32_t tok = dec->ctx[dec->ctx_len - c + i];
        emb_row_into(m, tok, rows + (size_t)i * d);
    }
    tv_dec_conv_g4(m->dec_conv_packed, rows, d, c, y);
    if (rows != rows_stk) free(rows);
    if (m->has_lang_dec && m->lang_dec && dec->lang < m->n_langs) {
        const float *lv = m->lang_dec[dec->lang];
        for (int j = 0; j < d; j++) y[j] += lv[j];
    }
    tv_linear_apply_single_thread(&m->joiner.dec, y, 1, dec->out);
    if (y != y_stk) free(y);
}

void tv_dec_init(const tinyasr_models *m, tv_decoding *d, int lang) {
    d->ctx_cap = m->context + 32;
    d->ctx_len = m->context;
    d->ctx = (uint32_t *)tv_calloc((size_t)d->ctx_cap, sizeof(uint32_t));
    d->out = (float *)tv_malloc((size_t)m->joiner_dim * sizeof(float));
    d->lang = lang;
    if (!d->ctx || !d->out) return;
    dec_compute_out(m, d);
}

void tv_dec_free(tv_decoding *d) {
    if (!d) return;
    free(d->ctx);
    free(d->out);
    memset(d, 0, sizeof(*d));
}

static void dec_advance(const tinyasr_models *m, tv_decoding *d, uint32_t id) {
    if (d->ctx_len >= d->ctx_cap) {
        int nc = d->ctx_cap * 2;
        uint32_t *grown = (uint32_t *)tv_realloc(d->ctx, (size_t)nc * sizeof(uint32_t));
        if (!grown) return;
        d->ctx = grown;
        d->ctx_cap = nc;
    }
    d->ctx[d->ctx_len++] = id;
    dec_compute_out(m, d);
}

void tv_dec_copy(const tinyasr_models *m, const tv_decoding *src, tv_decoding *dst) {
    dst->ctx_cap = src->ctx_cap;
    dst->ctx_len = src->ctx_len;
    dst->ctx = (uint32_t *)tv_malloc((size_t)src->ctx_cap * sizeof(uint32_t));
    dst->out = (float *)tv_malloc((size_t)m->joiner_dim * sizeof(float));
    dst->lang = src->lang;
    if (!dst->ctx || !dst->out) return;
    memcpy(dst->ctx, src->ctx, (size_t)src->ctx_len * sizeof(uint32_t));
    memcpy(dst->out, src->out, (size_t)m->joiner_dim * sizeof(float));
}

static void dec_copy(const tinyasr_models *m, const tv_decoding *src, tv_decoding *dst) { tv_dec_copy(m, src, dst); }

tv_token *tv_decode_greedy(const tinyasr_models *m, const float *enc, int te, int lang, tv_decoding *dec,
                           uint32_t frame0, int *out_n) {
    *out_n = 0;
    if (te <= 0) return NULL;
    int jd = m->joiner_dim;
    const tv_linear *out_lin = &m->joiner.out[lang];
    const uint32_t *ids = m->joiner.out_ids[lang];
    int vn = m->joiner.out_len[lang];

    float *ep = (float *)tv_malloc((size_t)te * jd * sizeof(float));
    if (!ep) return NULL;
    tv_linear_apply(&m->joiner.enc, enc, te, ep, m->pool);

    float h_stk[1024];
    float logit_stk[2048];
    float *h = (jd <= 1024) ? h_stk : (float *)tv_malloc((size_t)jd * sizeof(float));
    float *logit = (vn <= 2048) ? logit_stk : (float *)tv_malloc((size_t)vn * sizeof(float));
    if (!h || !logit) {
        if (logit != logit_stk) free(logit);
        if (h != h_stk) free(h);
        free(ep);
        return NULL;
    }

    int cap = 64, n = 0;
    tv_token *toks = (tv_token *)tv_malloc((size_t)cap * sizeof(tv_token));
    if (!toks) {
        if (logit != logit_stk) free(logit);
        if (h != h_stk) free(h);
        free(ep);
        return NULL;
    }

    for (int i = 0; i < te; i++) {
        const float *e = ep + (size_t)i * jd;
        for (int sym = 0; sym < TV_MAX_SYM; sym++) {
            for (int c = 0; c < jd; c++) h[c] = e[c] + dec->out[c];
            tv_tanh_inplace(h, (size_t)jd);
            tv_linear_apply_single_thread(out_lin, h, 1, logit);
            int best = 0;
            float mx = logit[0];
            for (int k = 1; k < vn; k++) {
                if (logit[k] > mx) {
                    mx = logit[k];
                    best = k;
                }
            }
            uint32_t id = ids[best];
            if (id == 0) break;
            float lse = tv_log_sum_exp(logit, (size_t)vn, mx);
            if (n >= cap) {
                int nc = cap * 2;
                tv_token *grown = (tv_token *)tv_realloc(toks, (size_t)nc * sizeof(tv_token));
                if (!grown) {
                    if (logit != logit_stk) free(logit);
                    if (h != h_stk) free(h);
                    free(ep);
                    free(toks);
                    *out_n = 0;
                    return NULL;
                }
                toks = grown;
                cap = nc;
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
    if (beam <= 1) {
        tv_decoding d;
        tv_dec_init(m, &d, lang);
        if (!d.ctx || !d.out) {
            tv_dec_free(&d);
            *out_n = 0;
            return NULL;
        }
        tv_token *t = tv_decode_greedy(m, enc, te, lang, &d, frame0, out_n);
        tv_dec_free(&d);
        return t;
    }
    *out_n = 0;
    if (te <= 0) return NULL;
    if (beam > 16) beam = 16;

    int jd = m->joiner_dim;
    const tv_linear *out_lin = &m->joiner.out[lang];
    const uint32_t *ids = m->joiner.out_ids[lang];
    int vn = m->joiner.out_len[lang];

    float *ep = (float *)tv_malloc((size_t)te * jd * sizeof(float));
    tv_hyp *hyps = (tv_hyp *)tv_calloc((size_t)beam, sizeof(tv_hyp));
    tv_hyp *next = (tv_hyp *)tv_calloc((size_t)beam, sizeof(tv_hyp));
    float *hrows = (float *)tv_malloc((size_t)beam * jd * sizeof(float));
    float *logits = (float *)tv_malloc((size_t)beam * vn * sizeof(float));
    if (!ep || !hyps || !next || !hrows || !logits) {
        free(ep);
        free(hyps);
        free(next);
        free(hrows);
        free(logits);
        return NULL;
    }
    tv_linear_apply(&m->joiner.enc, enc, te, ep, m->pool);

    int nh = 1;
    hyps[0].cap_toks = 64;
    hyps[0].toks = (tv_token *)tv_malloc(64 * sizeof(tv_token));
    hyps[0].n_toks = 0;
    hyps[0].logp = 0.0f;
    tv_dec_init(m, &hyps[0].dec, lang);
    if (!hyps[0].toks || !hyps[0].dec.ctx || !hyps[0].dec.out) {
        hyp_free(&hyps[0]);
        free(ep);
        free(hyps);
        free(next);
        free(hrows);
        free(logits);
        return NULL;
    }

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
        for (int hi = 0; hi < nh; hi++) hyp_free(&hyps[hi]);
        for (int ni = 0; ni < n_next; ni++) {
            if (next[ni].pending) {
                dec_advance(m, &next[ni].dec, next[ni].toks[next[ni].n_toks - 1].id);
                next[ni].pending = 0;
            }
            hyps[ni] = next[ni];
        }
        nh = n_next;
        if (nh <= 0) {
            free(hyps);
            free(next);
            free(hrows);
            free(logits);
            free(ep);
            *out_n = 0;
            return NULL;
        }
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

/* ---------- Text assembly, timestamps, formatting, JSON ---------- */
static int str_append(char **buf, size_t *len, size_t *cap, const char *s, size_t slen) {
    if (*len + slen + 1 > *cap) {
        size_t nc = *cap ? *cap * 2 : 128;
        while (nc < *len + slen + 1) nc *= 2;
        char *grown = (char *)tv_realloc(*buf, nc);
        if (!grown) return 0;
        *buf = grown;
        *cap = nc;
    }
    memcpy(*buf + *len, s, slen);
    *len += slen;
    (*buf)[*len] = '\0';
    return 1;
}

static int is_sentence_end_utf8(const char *s, const tv_lang_info *li) {
    if (!s) return 0;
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
    if (!ws || !wcap || !wlen) {
        free(ws);
        free(wcap);
        free(wlen);
        *out_n = 0;
        return NULL;
    }

    for (int i = 0; i < n_toks; i++) {
        if (toks[i].id == TV_EOU_TOKEN) continue;
        const char *p = (toks[i].id < (uint32_t)m->n_pieces) ? m->pieces[toks[i].id] : "";
        if (!p[0]) continue;
        float t = t0 + (float)toks[i].frame * 0.04f;
        int starts_word = (strncmp(p, "\xe2\x96\x81", 3) == 0); /* ▁ */
        const char *clean = starts_word ? p + 3 : p;

        if (!starts_word && n > 0) {
            if (!str_append(&ws[n - 1].text, &wlen[n - 1], &wcap[n - 1], clean, strlen(clean))) {
                free(wcap);
                free(wlen);
                tv_words_free(ws, n);
                *out_n = 0;
                return NULL;
            }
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
                tv_word *nws = (tv_word *)tv_realloc(ws, (size_t)nc * sizeof(tv_word));
                size_t *nwcap = (size_t *)tv_realloc(wcap, (size_t)nc * sizeof(size_t));
                size_t *nwlen = (size_t *)tv_realloc(wlen, (size_t)nc * sizeof(size_t));
                if (!nws || !nwcap || !nwlen) {
                    if (nws) ws = nws;
                    if (nwcap) wcap = nwcap;
                    if (nwlen) wlen = nwlen;
                    free(wcap);
                    free(wlen);
                    tv_words_free(ws, n);
                    *out_n = 0;
                    return NULL;
                }
                ws = nws;
                wcap = nwcap;
                wlen = nwlen;
                memset(ws + cap, 0, (size_t)(nc - cap) * sizeof(tv_word));
                memset(wcap + cap, 0, (size_t)(nc - cap) * sizeof(size_t));
                memset(wlen + cap, 0, (size_t)(nc - cap) * sizeof(size_t));
                cap = nc;
            }
            if (!str_append(&ws[n].text, &wlen[n], &wcap[n], clean, strlen(clean))) {
                free(wcap);
                free(wlen);
                tv_words_free(ws, n);
                *out_n = 0;
                return NULL;
            }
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
    if (force_end_stop && n > 0 && ws[n - 1].text && !is_sentence_end_utf8(ws[n - 1].text, li)) {
        const char *stop = (li && li->full_stop && li->full_stop[0]) ? li->full_stop : ".";
        size_t sl = strlen(ws[n - 1].text);
        size_t fl = strlen(stop);
        char *grown = (char *)tv_realloc(ws[n - 1].text, sl + fl + 1);
        if (grown) {
            ws[n - 1].text = grown;
            memcpy(ws[n - 1].text + sl, stop, fl + 1);
        }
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
    if (!str_append(buf, len, cap, "\"", 1)) return;
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*p == '"' || *p == '\\') {
                char esc[2] = {'\\', (char)*p};
                if (!str_append(buf, len, cap, esc, 2)) return;
            } else if (*p == '\n') {
                if (!str_append(buf, len, cap, "\\n", 2)) return;
            } else if (*p == '\r') {
                if (!str_append(buf, len, cap, "\\r", 2)) return;
            } else if (*p == '\t') {
                if (!str_append(buf, len, cap, "\\t", 2)) return;
            } else if (*p < 0x20) {
                char u[8];
                snprintf(u, sizeof(u), "\\u%04x", *p);
                if (!str_append(buf, len, cap, u, 6)) return;
            } else {
                char ch = (char)*p;
                if (!str_append(buf, len, cap, &ch, 1)) return;
            }
        }
    }
    (void)str_append(buf, len, cap, "\"", 1);
}

char *tv_words_to_json_array(const tv_word *ws, int n) {
    char *buf = NULL;
    size_t len = 0, cap = 0;
    if (!str_append(&buf, &len, &cap, "[", 1)) return NULL;
    for (int i = 0; i < n; i++) {
        if (i > 0 && !str_append(&buf, &len, &cap, ",", 1)) {
            free(buf);
            return NULL;
        }
        if (!str_append(&buf, &len, &cap, "{\"text\":", 8)) {
            free(buf);
            return NULL;
        }
        tv_json_append_escaped(&buf, &len, &cap, ws[i].text);
        char num[64];
        int nl = snprintf(num, sizeof(num), ",\"start\":%.2f,\"end\":%.2f}", ws[i].start, ws[i].end);
        if (nl < 0 || !str_append(&buf, &len, &cap, num, (size_t)nl)) {
            free(buf);
            return NULL;
        }
    }
    if (!str_append(&buf, &len, &cap, "]", 1)) {
        free(buf);
        return NULL;
    }
    return buf;
}
