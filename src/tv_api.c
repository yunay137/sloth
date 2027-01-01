#include "tv_internal.h"

uint32_t tinyasr_version(void) { return 10u; }

tinyasr_models *tinyasr_load(const uint8_t *asr, size_t asr_len, const uint8_t *vad, size_t vad_len, char *err,
                             size_t err_len) {
    (void)vad;
    (void)vad_len;
    return tv_tzf_load_mem(asr, asr_len, err, err_len);
}

tinyasr_models *tinyasr_load_file(const char *asr_path, const char *vad_path, char *err, size_t err_len) {
    (void)vad_path;
    return tv_tzf_load_file(asr_path, err, err_len);
}

uint32_t tinyasr_chunk_ms(const tinyasr_models *m) {
    if (!m) return 0;
    return (uint32_t)(m->chunk * 20);
}

uint32_t tinyasr_lang_count(const tinyasr_models *m) { return m ? (uint32_t)m->n_langs : 0; }

const char *tinyasr_lang(const tinyasr_models *m, uint32_t i) {
    if (!m || i >= (uint32_t)m->n_langs) return NULL;
    return m->langs[i].code;
}

void tinyasr_set_threads(tinyasr_models *m, uint32_t threads) {
    if (!m) return;
    tv_pool_set_threads(m->pool, threads);
}

void tinyasr_set_parallel_for(tinyasr_models *m, tinyasr_parallel_for parallel_for, void *user, uint32_t threads) {
    if (!m) return;
    tv_pool_set_callback(m->pool, parallel_for, user, threads);
}

void tinyvoice_set_power_mode(tinyasr_models *m, int mode) {
    if (!m) return;
    tv_pool_set_power_mode(m->pool, mode);
}

int tinyvoice_get_power_mode(const tinyasr_models *m) {
    if (!m) return TV_POWER_BALANCED;
    return tv_pool_get_power_mode(m->pool);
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

    /* Qwen4-inspired zero-alloc arena + speculative instant lookahead + VAD silence skipping */
    tv_arena arena;
    uint32_t instant_hop_ms;
    size_t last_spec_feat;
    int vad_skip_enabled;
    int sil_chunks;
    uint32_t skipped_chunks;
    tv_token *tail_toks;
    int n_tail;
    /* LocalAgreement-inspired speculative token deduplication + hands-free auto-commit */
    tv_token *prev_tail_toks;
    int n_prev_tail;
    int auto_commit_enabled;
    int was_in_speech;
    int low_cpu;
    uint32_t max_utterance_ms;
    size_t open_start_sample;
};

static int append_samples(float **buf, size_t *len, size_t *cap, const float *pcm, size_t n) {
    if (n == 0) return 1;
    if (*len + n > *cap) {
        size_t nc = *cap ? *cap * 2 : 16384;
        while (nc < *len + n) nc *= 2;
        if (!tv_realloc((void **)buf, nc * sizeof(float))) return 0;
        *cap = nc;
    }
    memcpy(*buf + *len, pcm, n * sizeof(float));
    *len += n;
    return 1;
}

tinyasr_session *tinyasr_session_new(const tinyasr_models *m, const char *lang, double (*clock_fn)(void), uint32_t beam,
                                     int low_cpu, char *err, size_t err_len) {
    if (!m) {
        tv_set_err(err, err_len, "models is NULL");
        return NULL;
    }
    int li = tv_find_lang(m, lang, err, err_len);
    if (li < 0) return NULL;
    tinyasr_session *s = (tinyasr_session *)tv_calloc(1, sizeof(*s));
    if (!s) {
        tv_set_err(err, err_len, "out of memory");
        return NULL;
    }
    s->m = m;
    s->lang = li;
    s->low_cpu = low_cpu ? 1 : 0;
    s->beam = beam > 0 ? beam : (s->low_cpu ? 1u : 4u);
    if (s->low_cpu && s->beam > 1u) s->beam = 1u;
    s->clock_fn = clock_fn;
    tv_vad_init(&s->vad, m->vad_on, m->vad_off);
    if (s->low_cpu) tv_vad_set_aggressiveness(&s->vad, 2);
    s->embed_cache = (float *)tv_calloc((size_t)3 * TV_SUB_FW * TV_SUB_C3, sizeof(float));
    s->states = tv_stream_states_new(m);
    if (!s->embed_cache || !s->states) {
        tinyasr_session_free(s);
        tv_set_err(err, err_len, "out of memory");
        return NULL;
    }
    tv_dec_init(m, &s->dec, li);
    if (!s->dec.ctx || !s->dec.out) {
        tinyasr_session_free(s);
        tv_set_err(err, err_len, "out of memory");
        return NULL;
    }
    if (!tv_arena_init(&s->arena, s->low_cpu ? (2u * 1024u * 1024u) : (4u * 1024u * 1024u))) {
        tinyasr_session_free(s);
        tv_set_err(err, err_len, "out of memory");
        return NULL;
    }
    s->vad_skip_enabled = 1;
    return s;
}

void tinyvoice_session_set_instant(tinyasr_session *s, uint32_t hop_ms) {
    if (!s) return;
    s->instant_hop_ms = hop_ms;
    s->last_spec_feat = 0;
}

void tinyvoice_session_set_vad_skip(tinyasr_session *s, int enabled) {
    if (!s) return;
    s->vad_skip_enabled = enabled ? 1 : 0;
}

void tinyvoice_session_set_auto_commit(tinyasr_session *s, int enabled) {
    if (!s) return;
    s->auto_commit_enabled = enabled ? 1 : 0;
}

void tinyvoice_session_set_max_utterance_ms(tinyasr_session *s, uint32_t max_ms) {
    if (!s) return;
    s->max_utterance_ms = max_ms;
}

void tinyvoice_session_set_vad_aggressiveness(tinyasr_session *s, int level) {
    if (!s) return;
    tv_vad_set_aggressiveness(&s->vad, level);
}

const char *tinyasr_session_lang(const tinyasr_session *s) {
    if (!s || !s->m) return NULL;
    return s->m->langs[s->lang].code;
}

void tinyasr_session_set_context(tinyasr_session *s, const char *title, const char *description, const char *caption,
                                 float score) {
    (void)s;
    (void)title;
    (void)description;
    (void)caption;
    (void)score;
}

static int session_add_open_toks(tinyasr_session *s, const tv_token *toks, int n) {
    if (n <= 0) return 1;
    if (s->n_open + n > s->cap_open) {
        int nc = s->cap_open ? s->cap_open * 2 : 64;
        while (nc < s->n_open + n) nc *= 2;
        if (!tv_realloc((void **)&s->open_toks, (size_t)nc * sizeof(tv_token))) return 0;
        s->cap_open = nc;
    }
    memcpy(s->open_toks + s->n_open, toks, (size_t)n * sizeof(tv_token));
    s->n_open += n;
    return 1;
}

static const char *session_step(tinyasr_session *s, const float *pcm, size_t n, int is_finish) {
    const tinyasr_models *m = s->m;
    if (pcm && n > 0) {
        if (!append_samples(&s->audio, &s->audio_len, &s->audio_cap, pcm, n)) {
            return s->last_json ? s->last_json : "[]";
        }
        tv_vad_process(&s->vad, pcm, n);
    }
    size_t total_samples = s->audio0 + s->audio_len;
    size_t ready = is_finish ? tv_fbank_num_frames(total_samples) : tv_fbank_num_ready(total_samples);
    if (ready > s->nfeat) {
        size_t nf = ready - s->nfeat;
        if (s->feat_frames + nf > s->feat_cap) {
            size_t nc = s->feat_cap ? s->feat_cap * 2 : 512;
            while (nc < s->feat_frames + nf) nc *= 2;
            if (!tv_realloc((void **)&s->feats, nc * TV_FBANK_BINS * sizeof(float))) {
                return s->last_json ? s->last_json : "[]";
            }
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
    int got_tail = 0;
    free(s->tail_toks);
    s->tail_toks = NULL;
    s->n_tail = 0;

    int sil_skip_frames = s->low_cpu ? 10 : 16;
    while ((size_t)(s->chunks * step + win) <= s->nfeat) {
        size_t off = (size_t)(s->chunks * step) - s->feat0;
        /* VAD silence short-circuit (MoE/sparse compute skipping during sustained silence) */
        if (s->vad_skip_enabled && !is_finish && !s->vad.in_speech && s->vad.sil_frames > sil_skip_frames) {
            s->sil_chunks++;
            if (s->sil_chunks > 1) {
                s->skipped_chunks++;
                s->chunks++;
                continue;
            }
        } else {
            s->sil_chunks = 0;
        }
        tv_arena_reset(&s->arena, 0);
        int te = 0;
        float *enc = tv_encode_chunk(m, s->feats + off * TV_FBANK_BINS, win, s->lang, s->embed_cache, s->states,
                                     &s->processed, &s->arena, &te);
        int nt = 0;
        uint32_t frame0 = (uint32_t)((s->chunks * step) / 2);
        tv_token *toks = tv_decode_greedy(m, enc, te, s->lang, &s->dec, frame0, &nt);
        free(enc);
        if (nt > 0) {
            if (s->n_open == 0) s->open_start_sample = total_samples;
            if (!session_add_open_toks(s, toks, nt)) {
                free(toks);
                return NULL;
            }
            got_new = 1;
        }
        free(toks);
        s->chunks++;
        s->last_spec_feat = s->nfeat;
        s->n_prev_tail = 0;
    }

    /* DFlash2-style speculative instant lookahead:
     * Uses minimal unpadded sub-chunk window (win=21 -> tc=4, win=29 -> tc=8) so hops stay <= 5 ms!
     * Uses LocalAgreement-inspired deduplication to skip redundant JSON rebuilds. */
    if (!is_finish && s->instant_hop_ms > 0 && s->vad.in_speech) {
        size_t hop_frames = (size_t)(s->instant_hop_ms / 10);
        if (hop_frames < 4) hop_frames = 4;
        size_t start_feat = (size_t)(s->chunks * step);
        size_t avail = s->nfeat > start_feat ? (s->nfeat - start_feat) : 0;
        if (avail >= 20 && s->nfeat >= s->last_spec_feat + hop_frames) {
            /* Sub-chunk sizing avoids wasting compute on fake edge-replicated padding:
             *   avail 20..27 -> spec_win=21 (tc=4, 4x smaller!)
             *   avail 28..44 -> spec_win=29 (tc=8, 2x smaller, ultra-fast <=5 ms!) */
            int spec_win = (avail >= 28) ? 29 : 21;
            size_t off = start_feat - s->feat0;
            tv_arena_reset(&s->arena, 0);
            float *pad_feats = tv_arena_alloc_f32(&s->arena, (size_t)spec_win * TV_FBANK_BINS);
            size_t cp = avail < (size_t)spec_win ? avail : (size_t)spec_win;
            memcpy(pad_feats, s->feats + off * TV_FBANK_BINS, cp * TV_FBANK_BINS * sizeof(float));
            for (size_t r = cp; r < (size_t)spec_win; r++) {
                memcpy(pad_feats + r * TV_FBANK_BINS, pad_feats + (cp - 1) * TV_FBANK_BINS,
                       TV_FBANK_BINS * sizeof(float));
            }
            int te = 0;
            float *enc = tv_encode_chunk_speculative(m, pad_feats, spec_win, s->lang, s->embed_cache, s->states,
                                                     s->processed, &s->arena, &te);
            tv_arena_maybe_free(&s->arena, pad_feats);
            if (enc && te > 0) {
                tv_decoding spec_dec;
                tv_dec_copy(m, &s->dec, &spec_dec);
                uint32_t frame0 = (uint32_t)(start_feat / 2);
                int nt = 0;
                tv_token *toks = tv_decode_greedy(m, enc, te, s->lang, &spec_dec, frame0, &nt);
                tv_dec_free(&spec_dec);
                int same_as_prev = (nt == s->n_prev_tail && nt > 0 && s->prev_tail_toks);
                if (same_as_prev) {
                    for (int ti = 0; ti < nt; ti++) {
                        if (toks[ti].id != s->prev_tail_toks[ti].id) {
                            same_as_prev = 0;
                            break;
                        }
                    }
                }
                if (nt > 0 && !same_as_prev) {
                    s->tail_toks = toks;
                    s->n_tail = nt;
                    got_tail = 1;
                    if (!tv_realloc((void **)&s->prev_tail_toks, (size_t)nt * sizeof(tv_token))) {
                        free(toks);
                        free(enc);
                        return s->last_json ? s->last_json : "[]";
                    }
                    memcpy(s->prev_tail_toks, toks, (size_t)nt * sizeof(tv_token));
                    s->n_prev_tail = nt;
                } else {
                    free(toks);
                    if (nt == 0) s->n_prev_tail = 0;
                }
            }
            free(enc);
            s->last_spec_feat = s->nfeat;
        }
    }

    /* Trim consumed features & audio so streaming RAM stays flat forever */
    size_t f0 = (size_t)(s->chunks * step);
    if (f0 > s->feat0) {
        size_t drop = f0 - s->feat0;
        if (drop >= s->feat_frames) {
            s->feat_frames = 0;
        } else {
            memmove(s->feats, s->feats + drop * TV_FBANK_BINS, (s->feat_frames - drop) * TV_FBANK_BINS * sizeof(float));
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

    /* Hands-free auto-commit on speech pause or max utterance duration cap */
    int auto_committed = 0;
    if (!is_finish && s->auto_commit_enabled && s->was_in_speech && !s->vad.in_speech && s->n_open > 0) {
        auto_committed = 1;
    }
    if (!is_finish && !auto_committed && s->max_utterance_ms > 0 && s->n_open > 0 &&
        total_samples >= s->open_start_sample) {
        size_t open_samples = total_samples - s->open_start_sample;
        size_t max_samples = ((size_t)s->max_utterance_ms * TV_SAMPLE_RATE) / 1000u;
        if (open_samples >= max_samples) {
            auto_committed = 1;
        }
    }
    s->was_in_speech = s->vad.in_speech;

    if ((is_finish || auto_committed) && s->n_open > 0) {
        int nw = 0;
        tv_word *ws = tv_tokens_to_words(m, s->open_toks, s->n_open, s->lang, 0.0f, 1, 1, &nw);
        char *wjson = tv_words_to_json_array(ws, nw);
        tv_words_free(ws, nw);
        size_t sz = strlen(wjson) + 64;
        s->last_json = (char *)tv_malloc(sz);
        if (!s->last_json || !wjson) {
            free(wjson);
            s->n_open = 0;
            s->n_prev_tail = 0;
            return "[]";
        }
        snprintf(s->last_json, sz, "[{\"type\":\"commit\",\"words\":%s}]", wjson);
        free(wjson);
        s->n_open = 0;
        s->n_prev_tail = 0;
    } else if ((got_new && s->n_open > 0) || got_tail) {
        int nw = 0;
        char *wjson = NULL;
        if (s->n_open > 0) {
            tv_word *ws = tv_tokens_to_words(m, s->open_toks, s->n_open, s->lang, 0.0f, 1, 0, &nw);
            wjson = tv_words_to_json_array(ws, nw);
            tv_words_free(ws, nw);
        } else {
            wjson = (char *)tv_malloc(3);
            if (wjson) memcpy(wjson, "[]", 3);
        }
        char *tjson = NULL;
        if (s->n_tail > 0) {
            int ntw = 0;
            tv_word *tws = tv_tokens_to_words(m, s->tail_toks, s->n_tail, s->lang, 0.0f, s->n_open == 0, 0, &ntw);
            tjson = tv_words_to_json_array(tws, ntw);
            tv_words_free(tws, ntw);
        } else {
            tjson = (char *)tv_malloc(3);
            if (tjson) memcpy(tjson, "[]", 3);
        }
        if (!wjson || !tjson) {
            free(wjson);
            free(tjson);
            return NULL;
        }
        size_t sz = strlen(wjson) + strlen(tjson) + 64;
        s->last_json = (char *)tv_malloc(sz);
        if (!s->last_json) {
            free(wjson);
            free(tjson);
            return NULL;
        }
        snprintf(s->last_json, sz, "[{\"type\":\"partial\",\"open\":%s,\"tail\":%s}]", wjson, tjson);
        free(wjson);
        free(tjson);
    } else {
        s->last_json = (char *)tv_malloc(3);
        if (!s->last_json) return NULL;
        memcpy(s->last_json, "[]", 3);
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
    free(s->tail_toks);
    free(s->prev_tail_toks);
    free(s->last_json);
    tv_arena_free(&s->arena);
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

tinyasr_file *tinyasr_file_new(const tinyasr_models *m, const char *lang, uint32_t beam, char *err, size_t err_len) {
    if (!m) {
        tv_set_err(err, err_len, "models is NULL");
        return NULL;
    }
    int li = tv_find_lang(m, lang, err, err_len);
    if (li < 0) return NULL;
    tinyasr_file *f = (tinyasr_file *)tv_calloc(1, sizeof(*f));
    if (!f) {
        tv_set_err(err, err_len, "out of memory");
        return NULL;
    }
    f->m = m;
    f->lang = li;
    f->beam = beam > 0 ? beam : 4;
    return f;
}

void tinyasr_file_set_context(tinyasr_file *f, const char *title, const char *description, const char *caption,
                              float score) {
    (void)f;
    (void)title;
    (void)description;
    (void)caption;
    (void)score;
}

void tinyasr_file_push(tinyasr_file *f, const float *pcm, size_t n) {
    if (!f || !pcm || n == 0 || f->finished) return;
    (void)append_samples(&f->pcm, &f->len, &f->cap, pcm, n);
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
    if (avail == 0) {
        f->emitted = 1;
        return NULL;
    }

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
    if (!feats) return NULL;
    tv_fbank_frames(&m->fb, f->pcm + f->cursor, take, 0, 0, nf, feats, m->pool);
    int te = 0;
    float *enc = tv_encode_full(m, feats, (int)nf, f->lang, &te);
    free(feats);

    int nt = 0;
    tv_token *toks = tv_decode_beam(m, enc, te, f->lang, (int)f->beam, 0, &nt);
    free(enc);

    int nw = 0;
    tv_word *ws =
        tv_tokens_to_words(m, toks, nt, f->lang, t0, f->cursor == 0, f->finished && (f->cursor + take >= f->len), &nw);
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
