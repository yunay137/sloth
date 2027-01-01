#include "tv_internal.h"
#include <ctype.h>

#define TV_VOCAB_MAX 32768
#define TV_CONTACT_BOOST 1.6f

typedef struct {
    char *output;
    char *spoken; /* one spoken form */
    char *langs;  /* "*" or comma list */
    float boost;
    int contact;
} tv_vocab_item;

struct tinyvoice_vocab {
    char version[64];
    char pack_id[64];
    tv_vocab_item *items;
    int n;
    int cap;
};

static int lang_ok(const char *langs, const char *lang) {
    if (!langs || !langs[0] || strcmp(langs, "*") == 0) return 1;
    if (!lang) return 1;
    const char *p = langs;
    size_t n = strlen(lang);
    while (*p) {
        while (*p == ',' || *p == ' ') p++;
        if (strncasecmp(p, lang, n) == 0 && (p[n] == 0 || p[n] == ',' || p[n] == ' ')) return 1;
        /* hi matches hi-Deva */
        if (strncasecmp(p, lang, strlen(p)) == 0) {
            size_t pl = strcspn(p, ", ");
            if (strncasecmp(lang, p, pl) == 0 && (lang[pl] == 0 || lang[pl] == '-')) return 1;
        }
        while (*p && *p != ',') p++;
    }
    return 0;
}

static void vocab_push(tinyvoice_vocab *v, const char *output, const char *spoken, const char *langs, float boost, int contact) {
    if (!output || !spoken || !spoken[0]) return;
    if (v->n >= TV_VOCAB_MAX) return;
    if (v->n >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 64;
        if (v->cap > TV_VOCAB_MAX) v->cap = TV_VOCAB_MAX;
        v->items = (tv_vocab_item *)tv_xrealloc(v->items, (size_t)v->cap * sizeof(tv_vocab_item));
    }
    tv_vocab_item *it = &v->items[v->n++];
    it->output = strdup(output);
    it->spoken = strdup(spoken);
    it->langs = strdup(langs && langs[0] ? langs : "*");
    it->boost = boost > 0.0f ? boost : 2.0f;
    it->contact = contact ? 1 : 0;
}

tinyvoice_vocab *tinyvoice_vocab_create(void) {
    tinyvoice_vocab *v = (tinyvoice_vocab *)tv_calloc(1, sizeof(*v));
    snprintf(v->version, sizeof v->version, "0");
    snprintf(v->pack_id, sizeof v->pack_id, "user");
    return v;
}

void tinyvoice_vocab_free(tinyvoice_vocab *v) {
    if (!v) return;
    for (int i = 0; i < v->n; i++) {
        free(v->items[i].output);
        free(v->items[i].spoken);
        free(v->items[i].langs);
    }
    free(v->items);
    free(v);
}

const char *tinyvoice_vocab_version(const tinyvoice_vocab *v) {
    return v ? v->version : NULL;
}

const char *tinyvoice_vocab_pack_id(const tinyvoice_vocab *v) {
    return v ? v->pack_id : NULL;
}

int tinyvoice_vocab_add(tinyvoice_vocab *v, const char *lang, const char *spoken,
                        const char *output, float boost) {
    if (!v || !spoken || !spoken[0]) return 0;
    vocab_push(v, output && output[0] ? output : spoken, spoken, lang && lang[0] ? lang : "*", boost, 0);
    return v->n > 0;
}

static int name_token_ok(const char *s) {
    int n = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == ' ' || *p == '\t') return 0;
        n++;
    }
    return n >= 3;
}

int tinyvoice_vocab_add_contact(tinyvoice_vocab *v, const char *display_name) {
    if (!v || !display_name) return 0;
    while (*display_name == ' ' || *display_name == '\t') display_name++;
    if (!display_name[0]) return 0;
    /* Full display name, plus each token of length >= 3, so "call Priya" still matches. */
    vocab_push(v, display_name, display_name, "*", TV_CONTACT_BOOST, 1);
    const char *p = display_name;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        if (!*p) break;
        char tok[96];
        int n = 0;
        while (*p && *p != ' ' && *p != '\t' && n < 90) tok[n++] = *p++;
        tok[n] = 0;
        if (name_token_ok(tok) && strcmp(tok, display_name) != 0) {
            vocab_push(v, tok, tok, "*", TV_CONTACT_BOOST, 1);
        }
    }
    return 1;
}

void tinyvoice_vocab_clear_contacts(tinyvoice_vocab *v) {
    if (!v) return;
    int out = 0;
    for (int i = 0; i < v->n; i++) {
        if (v->items[i].contact) {
            free(v->items[i].output);
            free(v->items[i].spoken);
            free(v->items[i].langs);
        } else {
            if (out != i) v->items[out] = v->items[i];
            out++;
        }
    }
    v->n = out;
}

int tinyvoice_vocab_load_mem(tinyvoice_vocab *v, const char *text, size_t len, char *err, size_t err_len) {
    if (!v || !text) { tv_set_err(err, err_len, "vocab text is NULL"); return 0; }
    char *buf = (char *)tv_malloc(len + 1);
    memcpy(buf, text, len);
    buf[len] = 0;
    int saw_header = 0;
    char *save = NULL;
    for (char *line = strtok_r(buf, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        while (*line == ' ' || *line == '\r') line++;
        if (!line[0]) continue;
        if (line[0] == '#') {
            if (strstr(line, "tinyvoice-vocab")) saw_header = 1;
            const char *ver = strstr(line, "version:");
            if (ver) {
                ver += 8;
                while (*ver == ' ') ver++;
                snprintf(v->version, sizeof v->version, "%s", ver);
                char *cr = strchr(v->version, '\r');
                if (cr) *cr = 0;
            }
            const char *pid = strstr(line, "pack-id:");
            if (pid) {
                pid += 8;
                while (*pid == ' ') pid++;
                snprintf(v->pack_id, sizeof v->pack_id, "%s", pid);
                char *cr = strchr(v->pack_id, '\r');
                if (cr) *cr = 0;
            }
            continue;
        }
        char *out = line;
        char *boost_s = strchr(out, '\t');
        if (!boost_s) continue;
        *boost_s++ = 0;
        char *spoken = strchr(boost_s, '\t');
        if (!spoken) continue;
        *spoken++ = 0;
        char *langs = strchr(spoken, '\t');
        if (langs) *langs++ = 0;
        float boost = (float)atof(boost_s);
        char *ss = NULL;
        for (char *sp = strtok_r(spoken, ",", &ss); sp; sp = strtok_r(NULL, ",", &ss)) {
            while (*sp == ' ') sp++;
            char *end = sp + strlen(sp);
            while (end > sp && (end[-1] == ' ' || end[-1] == '\r')) *--end = 0;
            vocab_push(v, out, sp, langs ? langs : "*", boost, 0);
        }
    }
    free(buf);
    if (!saw_header) { tv_set_err(err, err_len, "vocab pack missing tinyvoice-vocab header"); return 0; }
    return 1;
}

int tinyvoice_vocab_load_file(tinyvoice_vocab *v, const char *path, char *err, size_t err_len) {
    if (!path) { tv_set_err(err, err_len, "vocab path is NULL"); return 0; }
    FILE *fp = fopen(path, "rb");
    if (!fp) { tv_set_err(err, err_len, "cannot open vocab pack"); return 0; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 4 * 1024 * 1024) { fclose(fp); tv_set_err(err, err_len, "vocab pack size invalid"); return 0; }
    char *buf = (char *)tv_malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); tv_set_err(err, err_len, "vocab pack read failed"); return 0; }
    fclose(fp);
    int ok = tinyvoice_vocab_load_mem(v, buf, (size_t)sz, err, err_len);
    free(buf);
    return ok;
}

tv_ctx_graph *tv_vocab_build_graph(const tinyvoice_vocab *v, const tinyasr_models *m, int lang) {
    if (!v || !m || v->n <= 0) return NULL;
    const char *code = m->langs[lang].code;
    const char **phrases = (const char **)tv_calloc((size_t)v->n, sizeof(char *));
    float *boosts = (float *)tv_calloc((size_t)v->n, sizeof(float));
    int n = 0;
    for (int i = 0; i < v->n; i++) {
        if (!lang_ok(v->items[i].langs, code)) continue;
        phrases[n] = v->items[i].spoken;
        boosts[n] = v->items[i].boost;
        n++;
    }
    tv_ctx_graph *g = n ? tv_ctx_from_phrase_list(m, lang, phrases, boosts, n, 2.0f) : NULL;
    free(phrases);
    free(boosts);
    return g;
}

static void ascii_lower_copy(const char *in, char *out, size_t cap) {
    size_t n = 0;
    for (; in[n] && n + 1 < cap; n++) {
        unsigned char c = (unsigned char)in[n];
        out[n] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : (char)c;
    }
    out[n] = 0;
}

int tv_vocab_rewrite_words(const tinyvoice_vocab *v, const char *lang, tv_word *ws, int n) {
    if (!v || !ws || n <= 0) return n;
    /* Longest spoken form first so "Priya Sharma" wins over "Priya". */
    int *order = (int *)tv_malloc((size_t)v->n * sizeof(int));
    for (int i = 0; i < v->n; i++) order[i] = i;
    for (int a = 0; a < v->n; a++) {
        int best = a;
        for (int b = a + 1; b < v->n; b++) {
            if (strlen(v->items[order[b]].spoken) > strlen(v->items[order[best]].spoken)) best = b;
        }
        int tmp = order[a]; order[a] = order[best]; order[best] = tmp;
    }
    for (int oi = 0; oi < v->n; oi++) {
        int i = order[oi];
        if (!lang_ok(v->items[i].langs, lang)) continue;
        char spoken_l[160], joined_l[1024];
        ascii_lower_copy(v->items[i].spoken, spoken_l, sizeof spoken_l);
        /* Build lowercase join and map byte offsets back to word indexes. */
        char joined[1024];
        int wstart[128];
        int nw = n < 128 ? n : 128;
        joined[0] = 0;
        size_t jl = 0;
        for (int w = 0; w < nw; w++) {
            wstart[w] = (int)jl;
            const char *t = ws[w].text ? ws[w].text : "";
            size_t tl = strlen(t);
            if (jl + tl + 2 >= sizeof joined) break;
            if (w) joined[jl++] = ' ';
            memcpy(joined + jl, t, tl);
            jl += tl;
            joined[jl] = 0;
        }
        ascii_lower_copy(joined, joined_l, sizeof joined_l);
        /* Match on letters only so a trailing '.' or '?' does not hide the phrase. */
        char flat[1024], spoken_flat[160];
        int map_flat[1024];
        int fl = 0;
        for (int k = 0; joined_l[k] && fl < 1023; k++) {
            unsigned char c = (unsigned char)joined_l[k];
            if (c == '.' || c == ',' || c == '?' || c == '!' || c == ';' || c == ':') continue;
            map_flat[fl] = k;
            flat[fl++] = (char)c;
        }
        flat[fl] = 0;
        int sl = 0;
        for (int k = 0; spoken_l[k] && sl < 159; k++) {
            unsigned char c = (unsigned char)spoken_l[k];
            if (c == '.' || c == ',' || c == '?' || c == '!' || c == ';' || c == ':') continue;
            spoken_flat[sl++] = (char)c;
        }
        spoken_flat[sl] = 0;
        char *hit = strstr(flat, spoken_flat);
        if (!hit || sl == 0) continue;
        int f0 = (int)(hit - flat);
        int f1 = f0 + sl - 1;
        size_t off = (size_t)map_flat[f0];
        size_t end = (size_t)map_flat[f1] + 1;
        if (f0 > 0 && flat[f0 - 1] != ' ') continue;
        if (flat[f0 + sl] && flat[f0 + sl] != ' ') continue;
        int w0 = 0, w1 = 0;
        for (int w = 0; w < nw; w++) {
            if ((size_t)wstart[w] <= off) w0 = w;
            if ((size_t)wstart[w] < end) w1 = w;
        }
        free(ws[w0].text);
        ws[w0].text = strdup(v->items[i].output);
        ws[w0].end = ws[w1].end;
        for (int w = w0 + 1; w <= w1; w++) {
            free(ws[w].text);
            ws[w].text = strdup("");
        }
    }
    /* Caller JSON skips empty? Current JSON emits empty text. Compact empties by leaving them;
       CLI joins with spaces so empty words add extra spaces. Strip empties by shifting. */
    int out = 0;
    for (int i = 0; i < n; i++) {
        if (ws[i].text && ws[i].text[0]) {
            if (out != i) ws[out] = ws[i];
            out++;
        } else {
            free(ws[i].text);
        }
    }
    free(order);
    return out;
}
