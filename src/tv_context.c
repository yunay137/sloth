#include "tv_internal.h"
#include <ctype.h>

#define TV_CTX_MAX_PHRASES 32
#define TV_CTX_DEFAULT_SCORE 1.3f
#define TV_CTX_MAX_SEQ 32768

typedef struct {
    uint32_t tok;
    uint16_t next;
} tv_ctx_edge;

typedef struct {
    tv_ctx_edge *edges;
    int n_edges;
    int cap_edges;
    uint16_t fail;
    float pending;
    float output;
    float score;
} tv_ctx_node;

struct tv_ctx_graph {
    tv_ctx_node *nodes;
    int n_nodes;
    uint16_t *root;
    int vocab;
};

static int utf8_next(const char *s, size_t *i, uint32_t *cp) {
    const unsigned char *u = (const unsigned char *)s;
    if (!u[*i]) return 0;
    unsigned char c = u[*i];
    if (c < 0x80) {
        *cp = c;
        *i += 1;
        return 1;
    }
    if ((c & 0xe0) == 0xc0 && u[*i + 1]) {
        *cp = ((c & 0x1f) << 6) | (u[*i + 1] & 0x3f);
        *i += 2;
        return 1;
    }
    if ((c & 0xf0) == 0xe0 && u[*i + 1] && u[*i + 2]) {
        *cp = ((c & 0x0f) << 12) | ((u[*i + 1] & 0x3f) << 6) | (u[*i + 2] & 0x3f);
        *i += 3;
        return 1;
    }
    if ((c & 0xf8) == 0xf0 && u[*i + 1] && u[*i + 2] && u[*i + 3]) {
        *cp = ((c & 0x07) << 18) | ((u[*i + 1] & 0x3f) << 12) | ((u[*i + 2] & 0x3f) << 6) | (u[*i + 3] & 0x3f);
        *i += 4;
        return 1;
    }
    *cp = c;
    *i += 1;
    return 1;
}

static int piece_allowed(const tinyasr_models *m, int lang, uint32_t id) {
    if (id == 0 || id == TV_EOU_TOKEN || id >= (uint32_t)m->n_pieces) return 0;
    const char *p = m->pieces[id];
    if (!p || !p[0] || p[0] == '<') return 0;
    int n = m->joiner.out_len[lang];
    const uint32_t *ids = m->joiner.out_ids[lang];
    for (int i = 0; i < n; i++)
        if (ids[i] == id) return 1;
    return 0;
}

typedef struct {
    uint32_t id;
    int len;
    const char *text;
} tv_piece_ref;

typedef struct {
    tv_piece_ref *refs;
    int n;
    int head[256];
    int *next;
} tv_piece_index;

static void piece_index_free(tv_piece_index *ix) {
    if (!ix) return;
    free(ix->refs);
    free(ix->next);
    memset(ix, 0, sizeof(*ix));
}

static int piece_index_build(tv_piece_index *ix, const tinyasr_models *m, int lang) {
    memset(ix, 0, sizeof(*ix));
    for (int i = 0; i < 256; i++) ix->head[i] = -1;
    int cap = 0;
    for (int id = 1; id < m->n_pieces; id++) {
        if (!piece_allowed(m, lang, (uint32_t)id)) continue;
        const char *p = m->pieces[id];
        if (!p || !p[0]) continue;
        if (ix->n >= cap) {
            cap = cap ? cap * 2 : 256;
            ix->refs = (tv_piece_ref *)tv_xrealloc(ix->refs, (size_t)cap * sizeof(tv_piece_ref));
            ix->next = (int *)tv_xrealloc(ix->next, (size_t)cap * sizeof(int));
        }
        ix->refs[ix->n].id = (uint32_t)id;
        ix->refs[ix->n].text = p;
        ix->refs[ix->n].len = (int)strlen(p);
        ix->n++;
    }
    for (int i = 0; i < ix->n; i++) {
        unsigned char b = (unsigned char)ix->refs[i].text[0];
        ix->next[i] = ix->head[b];
        ix->head[b] = i;
    }
    return ix->n > 0;
}

/* DP BPE: min pieces, then min id sum. Word is prefixed with U+2581. */
static int encode_word_ix(const tv_piece_index *ix, const char *word, uint32_t *out, int cap) {
    char buf[160];
    size_t wl = strlen(word);
    if (wl == 0 || wl > 140) return 0;
    buf[0] = (char)0xe2;
    buf[1] = (char)0x96;
    buf[2] = (char)0x81;
    memcpy(buf + 3, word, wl + 1);
    int n = (int)strlen(buf);
    int *cnt = (int *)tv_malloc((size_t)(n + 1) * sizeof(int));
    int *sum = (int *)tv_malloc((size_t)(n + 1) * sizeof(int));
    int *prev = (int *)tv_malloc((size_t)(n + 1) * sizeof(int));
    int *pid = (int *)tv_malloc((size_t)(n + 1) * sizeof(int));
    for (int i = 0; i <= n; i++) {
        cnt[i] = 1 << 20;
        sum[i] = 1 << 20;
        prev[i] = -1;
        pid[i] = 0;
    }
    cnt[0] = 0;
    sum[0] = 0;
    for (int pos = 0; pos < n; pos++) {
        if (cnt[pos] >= (1 << 20)) continue;
        unsigned char b = (unsigned char)buf[pos];
        for (int ri = ix->head[b]; ri >= 0; ri = ix->next[ri]) {
            const tv_piece_ref *pr = &ix->refs[ri];
            if (pr->len <= 0 || pos + pr->len > n) continue;
            if (memcmp(buf + pos, pr->text, (size_t)pr->len) != 0) continue;
            int next = pos + pr->len;
            int ncnt = cnt[pos] + 1;
            int nsum = sum[pos] + (int)pr->id;
            if (ncnt < cnt[next] || (ncnt == cnt[next] && nsum < sum[next])) {
                cnt[next] = ncnt;
                sum[next] = nsum;
                prev[next] = pos;
                pid[next] = (int)pr->id;
            }
        }
    }
    int ntok = 0;
    if (cnt[n] < (1 << 20) && cnt[n] <= cap) {
        int cur = n;
        uint32_t tmp[32];
        int k = 0;
        while (cur > 0 && k < 32) {
            tmp[k++] = (uint32_t)pid[cur];
            cur = prev[cur];
        }
        ntok = k;
        for (int i = 0; i < k; i++) out[i] = tmp[k - 1 - i];
    }
    free(cnt);
    free(sum);
    free(prev);
    free(pid);
    return ntok;
}

static int encode_phrase(const tv_piece_index *ix, const char *phrase, uint32_t *out, int cap) {
    int n = 0;
    const char *p = phrase;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        char word[128];
        int w = 0;
        while (*p && !isspace((unsigned char)*p) && w < 120) word[w++] = *p++;
        word[w] = 0;
        uint32_t ids[16];
        int k = encode_word_ix(ix, word, ids, 16);
        if (k <= 0) return 0;
        if (n + k > cap) return 0;
        memcpy(out + n, ids, (size_t)k * sizeof(uint32_t));
        n += k;
    }
    return n;
}

static void node_add_edge(tv_ctx_node *n, uint32_t tok, uint16_t next) {
    if (n->n_edges >= n->cap_edges) {
        n->cap_edges = n->cap_edges ? n->cap_edges * 2 : 4;
        n->edges = (tv_ctx_edge *)tv_xrealloc(n->edges, (size_t)n->cap_edges * sizeof(tv_ctx_edge));
    }
    n->edges[n->n_edges].tok = tok;
    n->edges[n->n_edges].next = next;
    n->n_edges++;
}

static int find_edge(const tv_ctx_node *n, uint32_t tok) {
    for (int i = 0; i < n->n_edges; i++)
        if (n->edges[i].tok == tok) return n->edges[i].next;
    return -1;
}

static tv_ctx_graph *graph_from_seqs(uint32_t seqs[][16], int nseq, int seqlen[], float scores[], int vocab,
                                     float score) {
    tv_ctx_graph *g = (tv_ctx_graph *)tv_calloc(1, sizeof(*g));
    g->vocab = vocab > 0 ? vocab : 1;
    g->nodes = (tv_ctx_node *)tv_calloc(256, sizeof(tv_ctx_node));
    g->n_nodes = 1;
    int *is_end = (int *)tv_calloc(256, sizeof(int));
    int cap_nodes = 256;
    for (int s = 0; s < nseq; s++) {
        int cur = 0;
        for (int i = 0; i < seqlen[s]; i++) {
            int nxt = find_edge(&g->nodes[cur], seqs[s][i]);
            if (nxt < 0) {
                if (g->n_nodes >= 65535) break;
                if (g->n_nodes >= cap_nodes) {
                    cap_nodes *= 2;
                    g->nodes = (tv_ctx_node *)tv_xrealloc(g->nodes, (size_t)cap_nodes * sizeof(tv_ctx_node));
                    is_end = (int *)tv_xrealloc(is_end, (size_t)cap_nodes * sizeof(int));
                    memset(g->nodes + g->n_nodes, 0, (size_t)(cap_nodes - g->n_nodes) * sizeof(tv_ctx_node));
                    memset(is_end + g->n_nodes, 0, (size_t)(cap_nodes - g->n_nodes) * sizeof(int));
                }
                nxt = g->n_nodes++;
                node_add_edge(&g->nodes[cur], seqs[s][i], (uint16_t)nxt);
            }
            cur = nxt;
        }
        is_end[cur] = 1;
        float ps = (scores && scores[s] > 0.0f) ? scores[s] : score;
        if (ps > g->nodes[cur].score) g->nodes[cur].score = ps;
        /* Carry the phrase boost along the prefix so partial matches use it. */
        {
            int walk = 0;
            for (int i = 0; i < seqlen[s]; i++) {
                int nxt = find_edge(&g->nodes[walk], seqs[s][i]);
                if (nxt < 0) break;
                if (ps > g->nodes[nxt].score) g->nodes[nxt].score = ps;
                walk = nxt;
            }
        }
    }
    /* BFS failure links */
    int *q = (int *)tv_malloc((size_t)g->n_nodes * sizeof(int));
    int qh = 0, qt = 0;
    for (int e = 0; e < g->nodes[0].n_edges; e++) {
        int c = g->nodes[0].edges[e].next;
        g->nodes[c].fail = 0;
        float cs = g->nodes[c].score > 0.0f ? g->nodes[c].score : score;
        if (is_end[c]) {
            g->nodes[c].output = cs;
            g->nodes[c].pending = 0;
        } else {
            g->nodes[c].pending = cs;
        }
        q[qt++] = c;
    }
    while (qh < qt) {
        int u = q[qh++];
        float up = g->nodes[u].pending;
        for (int e = 0; e < g->nodes[u].n_edges; e++) {
            uint32_t tok = g->nodes[u].edges[e].tok;
            int c = g->nodes[u].edges[e].next;
            float cs = g->nodes[c].score > 0.0f ? g->nodes[c].score : score;
            if (is_end[c]) {
                g->nodes[c].output = up + cs;
                g->nodes[c].pending = 0;
            } else g->nodes[c].pending = up + cs;
            int f = g->nodes[u].fail;
            int ft = -1;
            while (f != 0 && (ft = find_edge(&g->nodes[f], tok)) < 0) f = g->nodes[f].fail;
            if (ft < 0) ft = find_edge(&g->nodes[0], tok);
            g->nodes[c].fail = (uint16_t)(ft < 0 ? 0 : ft);
            q[qt++] = c;
        }
    }
    free(q);
    g->root = (uint16_t *)tv_calloc((size_t)g->vocab, sizeof(uint16_t));
    for (int e = 0; e < g->nodes[0].n_edges; e++) {
        uint32_t tok = g->nodes[0].edges[e].tok;
        if ((int)tok < g->vocab) g->root[tok] = g->nodes[0].edges[e].next;
    }
    free(is_end);
    return g;
}

static int char_len_approx(const char *s) {
    int n = 0;
    size_t i = 0;
    uint32_t cp;
    while (utf8_next(s, &i, &cp)) n++;
    return n;
}

tv_ctx_graph *tv_ctx_from_sources(const tinyasr_models *m, int lang, const char *title, const char *description,
                                  const char *caption, float score) {
    if (!m || lang < 0 || lang >= m->n_langs) return NULL;
    if (score <= 0.0f || !isfinite(score)) score = TV_CTX_DEFAULT_SCORE;
    const char *srcs[3] = {title, description, caption};
    float wts[3] = {2.0f, 1.0f, 1.0f};
    char phrases[TV_CTX_MAX_PHRASES][96];
    int np = 0;
    tv_piece_index ix;
    if (!piece_index_build(&ix, m, lang)) return NULL;
    for (int s = 0; s < 3; s++) {
        if (!srcs[s] || !srcs[s][0]) continue;
        const char *p = srcs[s];
        while (*p && np < TV_CTX_MAX_PHRASES) {
            while (*p && (isspace((unsigned char)*p) || *p == ',' || *p == '.')) p++;
            if (!*p) break;
            char word[96];
            int w = 0;
            while (*p && !isspace((unsigned char)*p) && *p != ',' && w < 90) word[w++] = *p++;
            word[w] = 0;
            if (char_len_approx(word) < 3) continue;
            uint32_t ids[16];
            int k = encode_word_ix(&ix, word, ids, 16);
            /* Keep rare / multi-piece words; title also keeps longer names. */
            if (k >= 2 || (wts[s] >= 1.8f && k >= 1 && char_len_approx(word) >= 4)) {
                snprintf(phrases[np], sizeof(phrases[np]), "%s", word);
                np++;
            }
        }
    }
    if (np == 0) {
        piece_index_free(&ix);
        return NULL;
    }
    uint32_t seqs[TV_CTX_MAX_PHRASES * 2][16];
    int seqlen[TV_CTX_MAX_PHRASES * 2];
    float scores[TV_CTX_MAX_PHRASES * 2];
    int ns = 0;
    for (int i = 0; i < np; i++) {
        int k = encode_phrase(&ix, phrases[i], seqs[ns], 16);
        if (k >= 1 && k <= 12) {
            seqlen[ns] = k;
            scores[ns] = score;
            ns++;
        }
        /* lowercase ASCII variant */
        char low[96];
        size_t plen = phrases[i] ? strlen(phrases[i]) : 0;
        if (plen >= sizeof(low)) plen = sizeof(low) - 1;
        if (phrases[i]) memcpy(low, phrases[i], plen);
        low[plen] = 0;
        for (char *q = low; *q; q++)
            if (*q >= 'A' && *q <= 'Z') *q = (char)(*q - 'A' + 'a');
        if (strcmp(low, phrases[i]) != 0) {
            k = encode_phrase(&ix, low, seqs[ns], 16);
            if (k >= 1 && k <= 12) {
                seqlen[ns] = k;
                scores[ns] = score;
                ns++;
            }
        }
    }
    piece_index_free(&ix);
    if (ns == 0) return NULL;
    int vocab = m->n_pieces;
    return graph_from_seqs(seqs, ns, seqlen, scores, vocab, score);
}

tv_ctx_graph *tv_ctx_from_phrase_list(const tinyasr_models *m, int lang, const char **phrases, const float *boosts,
                                      int n, float default_score) {
    if (!m || !phrases || n <= 0 || lang < 0 || lang >= m->n_langs) return NULL;
    if (default_score <= 0.0f || !isfinite(default_score)) default_score = TV_CTX_DEFAULT_SCORE;
    uint32_t (*seqs)[16] = (uint32_t (*)[16])tv_calloc((size_t)TV_CTX_MAX_SEQ, sizeof(*seqs));
    int *seqlen = (int *)tv_calloc((size_t)TV_CTX_MAX_SEQ, sizeof(int));
    float *scores = (float *)tv_calloc((size_t)TV_CTX_MAX_SEQ, sizeof(float));
    int ns = 0;
    tv_piece_index ix;
    if (!piece_index_build(&ix, m, lang)) {
        free(seqs);
        free(seqlen);
        free(scores);
        return NULL;
    }
    for (int i = 0; i < n && ns < TV_CTX_MAX_SEQ; i++) {
        if (!phrases[i] || !phrases[i][0]) continue;
        float sc = (boosts && boosts[i] > 0.0f) ? boosts[i] : default_score;
        char low[128];
        size_t plen = strlen(phrases[i]);
        if (plen >= sizeof(low)) plen = sizeof(low) - 1;
        memcpy(low, phrases[i], plen);
        low[plen] = 0;
        for (char *q = low; *q; q++)
            if (*q >= 'A' && *q <= 'Z') *q = (char)(*q - 'A' + 'a');
        const char *forms[2] = {phrases[i], low};
        int nf = strcmp(phrases[i], low) == 0 ? 1 : 2;
        for (int f = 0; f < nf && ns < TV_CTX_MAX_SEQ; f++) {
            int k = encode_phrase(&ix, forms[f], seqs[ns], 16);
            if (k >= 1 && k <= 12) {
                seqlen[ns] = k;
                scores[ns] = sc;
                ns++;
            }
        }
    }
    tv_ctx_graph *g = NULL;
    if (ns > 0) g = graph_from_seqs(seqs, ns, seqlen, scores, m->n_pieces, default_score);
    piece_index_free(&ix);
    free(seqs);
    free(seqlen);
    free(scores);
    return g;
}

void tv_ctx_free(tv_ctx_graph *g) {
    if (!g) return;
    for (int i = 0; i < g->n_nodes; i++) free(g->nodes[i].edges);
    free(g->nodes);
    free(g->root);
    free(g);
}

uint16_t tv_ctx_step(const tv_ctx_graph *g, uint16_t state, uint32_t token_id, float *delta) {
    if (delta) *delta = 0.0f;
    if (!g) return 0;
    if (state == 0) {
        uint16_t next = (token_id < (uint32_t)g->vocab) ? g->root[token_id] : 0;
        if (next == 0) return 0;
        if (delta) *delta = g->nodes[next].pending + g->nodes[next].output;
        return next;
    }
    if (state >= (uint16_t)g->n_nodes) return 0;
    float prev_pending = g->nodes[state].pending;
    uint16_t cur = state;
    int next = -1;
    for (;;) {
        next = find_edge(&g->nodes[cur], token_id);
        if (next >= 0) break;
        if (cur == 0) {
            next = (token_id < (uint32_t)g->vocab) ? g->root[token_id] : 0;
            break;
        }
        cur = g->nodes[cur].fail;
        if (cur == 0) {
            next = (token_id < (uint32_t)g->vocab) ? g->root[token_id] : 0;
            break;
        }
    }
    if (next <= 0) {
        if (delta) *delta = -prev_pending;
        return 0;
    }
    if (delta) *delta = g->nodes[next].pending + g->nodes[next].output - prev_pending;
    return (uint16_t)next;
}

float tv_ctx_delta(const tv_ctx_graph *g, uint16_t state, uint32_t token_id) {
    float d = 0.0f;
    tv_ctx_step(g, state, token_id, &d);
    return d;
}

float tv_ctx_finalize(const tv_ctx_graph *g, uint16_t state) {
    if (!g || state >= (uint16_t)g->n_nodes) return 0.0f;
    return -g->nodes[state].pending;
}
