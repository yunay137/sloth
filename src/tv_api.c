#include "tv_internal.h"

uint32_t tinyasr_version(void) {
    return 10u;
}

tinyasr_models *tinyasr_load(const uint8_t *asr, size_t asr_len,
                             const uint8_t *vad, size_t vad_len,
                             char *err, size_t err_len) {
    (void)vad; (void)vad_len;
    return tv_tzf_load_mem(asr, asr_len, err, err_len);
}

tinyasr_models *tinyasr_load_file(const char *asr_path, const char *vad_path,
                                  char *err, size_t err_len) {
    (void)vad_path;
    return tv_tzf_load_file(asr_path, err, err_len);
}

uint32_t tinyasr_chunk_ms(const tinyasr_models *m) {
    if (!m) return 0;
    return (uint32_t)(m->chunk * 20);
}

uint32_t tinyasr_lang_count(const tinyasr_models *m) {
    return m ? (uint32_t)m->n_langs : 0;
}

const char *tinyasr_lang(const tinyasr_models *m, uint32_t i) {
    if (!m || i >= (uint32_t)m->n_langs) return NULL;
    return m->langs[i].code;
}

void tinyasr_set_threads(tinyasr_models *m, uint32_t threads) {
    if (!m) return;
    tv_pool_set_threads(m->pool, threads);
}

void tinyasr_set_parallel_for(tinyasr_models *m, tinyasr_parallel_for parallel_for,
                              void *user, uint32_t threads) {
    if (!m) return;
    tv_pool_set_callback(m->pool, parallel_for, user, threads);
}

/* ---------- Live Streaming Session ---------- */
struct tinyasr_session {
    const tinyasr_models *m;
    int lang;
    uint32_t beam;
    double (*clock_fn)(void);
    tv_vad vad;

    float *audio;
    size_t audio_len;
    size_t audio_cap;
    size_t audio0;

    float *feats;
    size_t feat_frames;
    size_t feat_cap;
    size_t feat0;
    size_t nfeat;

    int chunks;
    float *embed_cache;
    tv_stack_state *states;
    int processed;
    tv_decoding dec;

    tv_token *open_toks;
    int n_open;
    int cap_open;

    char *last_json;
    int finished;
};

static void append_samples(float **buf, size_t *len, size_t *cap, const float *pcm, size_t n) {
    if (n == 0) return;
    if (*len + n > *cap) {
        size_t nc = *cap ? *cap * 2 : 16384;
        while (nc < *len + n) nc *= 2;
        *buf = (float *)realloc(*buf, nc * sizeof(float));
        *cap = nc;
    }
    memcpy(*buf + *len, pcm, n * sizeof(float));
    *len += n;
}

tinyasr_session *tinyasr_session_new(const tinyasr_models *m, const char *lang,
                                     double (*clock_fn)(void), uint32_t beam,
                                     int low_cpu, char *err, size_t err_len) {
    (void)low_cpu;
    if (!m) { tv_set_err(err, err_len, "models is NULL"); return NULL; }
    int li = tv_find_lang(m, lang, err, err_len);
    if (li < 0) return NULL;
    tinyasr_session *s = (tinyasr_session *)tv_calloc(1, sizeof(*s));
    s->m = m;
    s->lang = li;
    s->beam = beam > 0 ? beam : 4;
    s->clock_fn = clock_fn;
    tv_vad_init(&s->vad, m->vad_on, m->vad_off);
    s->embed_cache = (float *)tv_calloc((size_t)3 * TV_SUB_FW * TV_SUB_C3, sizeof(float));
    s->states = tv_stream_states_new(m);
    tv_dec_init(m, &s->dec, li);
    return s;
}

const char *tinyasr_session_lang(const tinyasr_session *s) {
    if (!s || !s->m) return NULL;
    return s->m->langs[s->lang].code;
}

void tinyasr_session_set_context(tinyasr_session *s, const char *title,
                                 const char *description, const char *caption,
                                 float score) {
    (void)s; (void)title; (void)description; (void)caption; (void)score;
}

static void session_add_open_toks(tinyasr_session *s, const tv_token *toks, int n) {
    if (n <= 0) return;
    if (s->n_open + n > s->cap_open) {
        int nc = s->cap_open ? s->cap_open * 2 : 64;
        while (nc < s->n_open + n) nc *= 2;
        s->open_toks = (tv_token *)realloc(s->open_toks, (size_t)nc * sizeof(tv_token));
        s->cap_open = nc;
    }
    memcpy(s->open_toks + s->n_open, toks, (size_t)n * sizeof(tv_token));
    s->n_open += n;
}

static const char *session_step(tinyasr_session *s, const float *pcm, size_t n, int is_finish) {
    const tinyasr_models *m = s->m;
    if (pcm && n > 0) {
        append_samples(&s->audio, &s->audio_len, &s->audio_cap, pcm, n);
        tv_vad_process(&s->vad, pcm, n);
    }
    size_t total_samples = s->audio0 + s->audio_len;
    size_t ready = is_finish ? tv_fbank_num_frames(total_samples) : tv_fbank_num_ready(total_samples);
    if (ready > s->nfeat) {
        size_t nf = ready - s->nfeat;
        if (s->feat_frames + nf > s->feat_cap) {
            size_t nc = s->feat_cap ? s->feat_cap * 2 : 512;
            while (nc < s->feat_frames + nf) nc *= 2;
            s->feats = (float *)realloc(s->feats, nc * TV_FBANK_BINS * sizeof(float));
            s->feat_cap = nc;
        }
        tv_fbank_frames(&m->fb, s->audio, s->audio_len, s->audio0, s->nfeat, ready,
                        s->feats + s->feat_frames * TV_FBANK_BINS, m->pool);
        s->feat_frames += nf;
        s->nfeat = ready;
    }

    int win = 2 * m->chunk + 13;
    int step = 2 * m->chunk;
    int got_new = 0;
    while ((size_t)(s->chunks * step + win) <= s->nfeat) {
        size_t off = (size_t)(s->chunks * step) - s->feat0;
        int te = 0;
        float *enc = tv_encode_chunk(m, s->feats + off * TV_FBANK_BINS, win, s->lang,
                                     s->embed_cache, s->states, &s->processed, &te);
        int nt = 0;
        uint32_t frame0 = (uint32_t)((s->chunks * step) / 2);
        tv_token *toks = tv_decode_greedy(m, enc, te, s->lang, &s->dec, frame0, &nt);
        free(enc);
        if (nt > 0) {
            session_add_open_toks(s, toks, nt);
            got_new = 1;
        }
        free(toks);
        s->chunks++;
    }

    /* Trim consumed features & audio so streaming RAM stays flat forever */
    size_t f0 = (size_t)(s->chunks * step);
    if (f0 > s->feat0) {
        size_t drop = f0 - s->feat0;
        if (drop >= s->feat_frames) {
            s->feat_frames = 0;
        } else {
            memmove(s->feats, s->feats + drop * TV_FBANK_BINS,
                    (s->feat_frames - drop) * TV_FBANK_BINS * sizeof(float));
            s->feat_frames -= drop;
        }
        s->feat0 = f0;
    }
    if (s->nfeat > 0) {
        size_t a0 = s->nfeat * TV_FBANK_SHIFT;
        a0 = a0 > 120 ? a0 - 120 : 0;
        if (a0 > s->audio0) {
            size_t drop = a0 - s->audio0;
            if (drop < s->audio_len) {
                memmove(s->audio, s->audio + drop, (s->audio_len - drop) * sizeof(float));
                s->audio_len -= drop;
                s->audio0 = a0;
            }
        }
    }

    free(s->last_json);
    s->last_json = NULL;

    if (is_finish && s->n_open > 0) {
        int nw = 0;
        tv_word *ws = tv_tokens_to_words(m, s->open_toks, s->n_open, s->lang, 0.0f, 1, 1, &nw);
        char *wjson = tv_words_to_json_array(ws, nw);
        tv_words_free(ws, nw);
        size_t sz = strlen(wjson) + 64;
        s->last_json = (char *)tv_malloc(sz);
        snprintf(s->last_json, sz, "[{\"type\":\"commit\",\"words\":%s}]", wjson);
        free(wjson);
        s->n_open = 0;
    } else if (got_new && s->n_open > 0) {
        int nw = 0;
        tv_word *ws = tv_tokens_to_words(m, s->open_toks, s->n_open, s->lang, 0.0f, 1, 0, &nw);
        char *wjson = tv_words_to_json_array(ws, nw);
        tv_words_free(ws, nw);
        size_t sz = strlen(wjson) + 64;
        s->last_json = (char *)tv_malloc(sz);
        snprintf(s->last_json, sz, "[{\"type\":\"partial\",\"open\":%s,\"tail\":[]}]", wjson);
        free(wjson);
    } else {
        s->last_json = (char *)tv_malloc(3);
        strcpy(s->last_json, "[]");
    }
    return s->last_json;
}

const char *tinyasr_session_push(tinyasr_session *s, const float *pcm, size_t n) {
    if (!s || s->finished) return NULL;
    return session_step(s, pcm, n, 0);
}

const char *tinyasr_session_finish(tinyasr_session *s) {
    if (!s) return NULL;
    if (s->finished) return "[]";
    s->finished = 1;
    /* Pad ~0.64s tail silence so final chunk flushes cleanly through Conv2d + ConvNeXt */
    float sil[10240];
    memset(sil, 0, sizeof(sil));
    return session_step(s, sil, 10240, 1);
}

void tinyasr_session_free(tinyasr_session *s) {
    if (!s) return;
    free(s->audio);
    free(s->feats);
    free(s->embed_cache);
    tv_stream_states_free(s->m, s->states);
    tv_dec_free(&s->dec);
    free(s->open_toks);
    free(s->last_json);
    free(s);
}

/* ---------- Full-Context File Transcriber ---------- */
struct tinyasr_file {
    const tinyasr_models *m;
    int lang;
    uint32_t beam;
    float *pcm;
    size_t len;
    size_t cap;
    size_t cursor;
    int finished;
    int emitted;
    char *last_json;
};

tinyasr_file *tinyasr_file_new(const tinyasr_models *m, const char *lang,
                               uint32_t beam, char *err, size_t err_len) {
    if (!m) { tv_set_err(err, err_len, "models is NULL"); return NULL; }
    int li = tv_find_lang(m, lang, err, err_len);
    if (li < 0) return NULL;
    tinyasr_file *f = (tinyasr_file *)tv_calloc(1, sizeof(*f));
    f->m = m;
    f->lang = li;
    f->beam = beam > 0 ? beam : 4;
    return f;
}

void tinyasr_file_set_context(tinyasr_file *f, const char *title,
                              const char *description, const char *caption, float score) {
    (void)f; (void)title; (void)description; (void)caption; (void)score;
}

void tinyasr_file_push(tinyasr_file *f, const float *pcm, size_t n) {
    if (!f || !pcm || n == 0 || f->finished) return;
    append_samples(&f->pcm, &f->len, &f->cap, pcm, n);
}

void tinyasr_file_finish(tinyasr_file *f) {
    if (!f) return;
    f->finished = 1;
}

const char *tinyasr_file_lang(const tinyasr_file *f) {
    if (!f || !f->m) return NULL;
    return f->m->langs[f->lang].code;
}

const char *tinyasr_file_next(tinyasr_file *f) {
    if (!f || f->emitted) return NULL;
    const size_t max_win = 25 * TV_SAMPLE_RATE; /* 25s bounded chunk for long recordings */
    size_t avail = f->len - f->cursor;
    if (!f->finished && avail < max_win) return NULL;
    if (avail == 0) { f->emitted = 1; return NULL; }

    size_t take = avail < max_win ? avail : max_win;
    float t0 = (float)f->cursor / (float)TV_SAMPLE_RATE;
    const tinyasr_models *m = f->m;

    size_t nf = tv_fbank_num_frames(take);
    if (nf < 16) {
        f->cursor += take;
        if (f->finished) f->emitted = 1;
        return NULL;
    }
    float *feats = (float *)tv_malloc(nf * TV_FBANK_BINS * sizeof(float));
    tv_fbank_frames(&m->fb, f->pcm + f->cursor, take, 0, 0, nf, feats, m->pool);
    int te = 0;
    float *enc = tv_encode_full(m, feats, (int)nf, f->lang, &te);
    free(feats);

    int nt = 0;
    tv_token *toks = tv_decode_beam(m, enc, te, f->lang, (int)f->beam, 0, &nt);
    free(enc);

    int nw = 0;
    tv_word *ws = tv_tokens_to_words(m, toks, nt, f->lang, t0, f->cursor == 0, f->finished && (f->cursor + take >= f->len), &nw);
    free(toks);

    free(f->last_json);
    f->last_json = tv_words_to_json_array(ws, nw);
    tv_words_free(ws, nw);

    f->cursor += take;
    if (f->finished && f->cursor >= f->len) f->emitted = 1;
    return f->last_json;
}

float tinyasr_file_progress(const tinyasr_file *f) {
    if (!f) return -1.0f;
    if (f->len == 0) return f->finished ? 1.0f : 0.0f;
    return (float)f->cursor / (float)f->len;
}

float tinyasr_file_position(const tinyasr_file *f) {
    if (!f) return -1.0f;
    return (float)f->cursor / (float)TV_SAMPLE_RATE;
}

void tinyasr_file_free(tinyasr_file *f) {
    if (!f) return;
    free(f->pcm);
    free(f->last_json);
    free(f);
}
