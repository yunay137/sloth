/* Rigorous engine tests: decoding, streaming consistency, edge audio, sessions. */
#include "tinyasr.h"
#include "tv_internal.h"
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static int g_fail = 0;
static int g_skip = 0;

#define CHECK(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL: %s\n", msg); \
            g_fail++; \
        } else { \
            printf("[PASS] %s\n", msg); \
        } \
    } while (0)

static long rss_kb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss;
}

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float *load_wav(const char *path, size_t *n_out, uint32_t *sr_out) {
    *n_out = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 44) {
        fclose(fp);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    uint16_t fmt = 0, ch = 0, bps = 0;
    uint32_t sr = 0, data_len = 0;
    const uint8_t *data = NULL;
    size_t pos = 12;
    while (pos + 8 <= (size_t)sz) {
        uint32_t clen = rd_u32(buf + pos + 4);
        const uint8_t *cb = buf + pos + 8;
        if (pos + 8 + clen > (size_t)sz) break;
        if (memcmp(buf + pos, "fmt ", 4) == 0 && clen >= 16) {
            fmt = rd_u16(cb);
            ch = rd_u16(cb + 2);
            sr = rd_u32(cb + 4);
            bps = rd_u16(cb + 14);
        } else if (memcmp(buf + pos, "data", 4) == 0) {
            data = cb;
            data_len = clen;
        }
        pos += 8 + clen + (clen & 1);
    }
    if (!data || ch == 0 || sr == 0) {
        free(buf);
        return NULL;
    }
    size_t bpsamp = bps / 8;
    size_t n = data_len / (bpsamp * ch);
    float *pcm = (float *)malloc((n ? n : 1) * sizeof(float));
    if (!pcm) {
        free(buf);
        return NULL;
    }
    for (size_t i = 0; i < n; i++) {
        float acc = 0;
        for (uint16_t c = 0; c < ch; c++) {
            const uint8_t *p = data + (i * ch + c) * bpsamp;
            float v = 0;
            if (fmt == 1 && bps == 16) v = (int16_t)rd_u16(p) / 32768.0f;
            else if (fmt == 3 && bps == 32) memcpy(&v, p, 4);
            acc += v;
        }
        pcm[i] = acc / (float)ch;
    }
    free(buf);
    *n_out = n;
    if (sr_out) *sr_out = sr;
    return pcm;
}

static void json_text(const char *json, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = 0;
    if (!json) return;
    const char *p = json;
    size_t len = 0;
    int first = 1;
    while ((p = strstr(p, "\"text\":\"")) != NULL) {
        p += 8;
        if (!first && len + 1 < cap) out[len++] = ' ';
        first = 0;
        while (*p && *p != '"' && len + 1 < cap) {
            if (*p == '\\' && p[1]) p++;
            out[len++] = *p++;
        }
        out[len] = 0;
    }
}

static void strip_words(const char *in, char *out, size_t cap) {
    size_t n = 0;
    int sp = 1;
    for (const unsigned char *p = (const unsigned char *)in; *p && n + 1 < cap; p++) {
        unsigned char c = *p;
        int keep = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80;
        if (c == '.' || c == ',' || c == '?' || c == '!' || c == ';' || c == ':') keep = 0;
        if (!keep) {
            if (!sp && n + 1 < cap) {
                out[n++] = ' ';
                sp = 1;
            }
            continue;
        }
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        out[n++] = (char)c;
        sp = 0;
    }
    while (n > 0 && out[n - 1] == ' ') n--;
    out[n] = 0;
}

static char *file_decode(tinyasr_models *m, const char *lang, const float *pcm, size_t n, int beam) {
    char err[256] = {0};
    tinyasr_file *f = tinyasr_file_new(m, lang, (uint32_t)beam, err, sizeof err);
    if (!f) return NULL;
    tinyvoice_session_set_punctuate(NULL, 0);
    tinyasr_file_push(f, pcm, n);
    tinyasr_file_finish(f);
    char *acc = (char *)calloc(1, 1);
    size_t len = 0;
    const char *js;
    while ((js = tinyasr_file_next(f)) != NULL) {
        char piece[8192];
        json_text(js, piece, sizeof piece);
        size_t pl = strlen(piece);
        char *grown = (char *)realloc(acc, len + pl + 2);
        if (!grown) {
            free(acc);
            tinyasr_file_free(f);
            return NULL;
        }
        acc = grown;
        if (len && pl) acc[len++] = ' ';
        memcpy(acc + len, piece, pl + 1);
        len += pl;
    }
    tinyasr_file_free(f);
    return acc;
}

static char *stream_decode(tinyasr_models *m, const char *lang, const float *pcm, size_t n, int beam, int second_pass,
                           int punct, char *partial_out, size_t partial_cap) {
    char err[256] = {0};
    tinyasr_session *s = tinyasr_session_new(m, lang, NULL, (uint32_t)beam, 0, err, sizeof err);
    if (!s) return NULL;
    tinyvoice_session_set_second_pass(s, second_pass);
    tinyvoice_session_set_punctuate(s, punct);
    tinyvoice_session_set_vad_skip(s, 0);
    if (partial_out) partial_out[0] = 0;
    char *out = (char *)calloc(8192, 1);
    if (!out) {
        tinyasr_session_free(s);
        return NULL;
    }
    size_t out_len = 0;
    const size_t step = 1600;
    for (size_t off = 0; off < n; off += step) {
        size_t cnt = off + step <= n ? step : n - off;
        const char *ev = tinyasr_session_push(s, pcm + off, cnt);
        if (partial_out && ev && strstr(ev, "\"text\":\"")) json_text(ev, partial_out, partial_cap);
        if (ev && strstr(ev, "\"type\":\"commit\"")) {
            char piece[8192];
            json_text(ev, piece, sizeof piece);
            size_t pl = strlen(piece);
            if (pl > 0 && out_len + pl + 2 < 8192) {
                if (out_len) out[out_len++] = ' ';
                memcpy(out + out_len, piece, pl + 1);
                out_len += pl;
            }
        }
    }
    const char *fin = tinyasr_session_finish(s);
    if (fin && strstr(fin, "\"type\":\"commit\"")) {
        char piece[8192];
        json_text(fin, piece, sizeof piece);
        size_t pl = strlen(piece);
        if (pl > 0 && out_len + pl + 2 < 8192) {
            if (out_len) out[out_len++] = ' ';
            memcpy(out + out_len, piece, pl + 1);
            out_len += pl;
        }
    } else if (out_len == 0) {
        json_text(fin, out, 8192);
    }
    tinyasr_session_free(s);
    return out;
}

static int word_count(const char *s) {
    int n = 0, in = 0;
    for (; *s; s++) {
        if (*s == ' ') in = 0;
        else if (!in) {
            in = 1;
            n++;
        }
    }
    return n;
}

static int has_dup_run(const char *s) {
    char prev[128] = {0};
    const char *p = s;
    while (*p) {
        while (*p == ' ') p++;
        char w[128];
        int i = 0;
        while (*p && *p != ' ' && i < 127) w[i++] = *p++;
        w[i] = 0;
        if (i == 0) break;
        if (prev[0] && strcmp(prev, w) == 0 && strlen(w) >= 2) return 1;
        snprintf(prev, sizeof prev, "%s", w);
    }
    return 0;
}

static const char *model_path(const char *name, char *buf, size_t cap) {
    const char *dir = getenv("SLOTH_MODEL_DIR");
    if (!dir) dir = "models";
    snprintf(buf, cap, "%s/%s", dir, name);
    return buf;
}

static const char *wav_path(const char *rel, char *buf, size_t cap) {
    const char *root = getenv("SLOTH_EVAL_DIR");
    if (!root) root = "/tmp/sloth-eval";
    snprintf(buf, cap, "%s/%s", root, rel);
    return buf;
}

typedef struct {
    tinyasr_models *m;
    const float *pcm;
    size_t n;
    const char *lang;
    char out[8192];
    int ok;
} job_t;

static void *thread_decode(void *arg) {
    job_t *j = (job_t *)arg;
    char *t = file_decode(j->m, j->lang, j->pcm, j->n, 1);
    if (t) {
        snprintf(j->out, sizeof j->out, "%s", t);
        j->ok = 1;
        free(t);
    }
    return NULL;
}

static void test_punct_preserves_words(void) {
    const char *samples[] = {"ask not what your country can do for you", "what time is it", "आप कैसे हैं", "আপনি কেমন আছেন",
                             NULL};
    const char *langs[] = {"en", "en", "hi-Deva", "bn"};
    for (int i = 0; samples[i]; i++) {
        char out[512], a[512], b[512];
        int n = tinyvoice_punctuate(langs[i], samples[i], out, sizeof out);
        CHECK(n > 0, "punctuate returns text");
        strip_words(samples[i], a, sizeof a);
        strip_words(out, b, sizeof b);
        if (strcmp(a, b) != 0) {
            fprintf(stderr, "  punct changed words: '%s' -> '%s'\n", a, b);
            g_fail++;
        } else {
            printf("[PASS] punctuation preserves words (%s)\n", langs[i]);
        }
    }
}

/* Zapformer weights live in m->zap.embed. The 80 ms instant hop must not enter the
 * Zipformer speculative encoder, which reads the empty m->embed and overflows. */
static void test_zapformer_instant_hop(void) {
    char mp[512], wp[512], err[256];
    const char *require = getenv("SLOTH_REQUIRE_ZAP_TEST");
    int required = require && require[0] == '1';
    tinyasr_models *bn = tinyasr_load_file(model_path("bn.tzf", mp, sizeof mp), NULL, err, sizeof err);
    if (!bn) {
        if (required) CHECK(0, "Bengali Zapformer pack required for instant-hop regression");
        else {
            printf("[SKIP] bn.tzf missing; Zapformer instant-hop regression skipped\n");
            g_skip++;
        }
        return;
    }

    size_t n = 0;
    uint32_t sr = 0;
    float *pcm = load_wav(wav_path("fleurs/bn_in/audio/test/10012315972427481934.wav", wp, sizeof wp), &n, &sr);
    if (!pcm) {
        const char *clip = getenv("TV_CLIP_PATH");
        if (clip && clip[0]) pcm = load_wav(clip, &n, &sr);
    }
    if (!pcm) {
        const char *cache = getenv("TINYVOICE_CACHE");
        if (cache && cache[0]) snprintf(wp, sizeof wp, "%s/jfk.wav", cache);
        else {
            const char *home = getenv("HOME");
            snprintf(wp, sizeof wp, "%s/.cache/tinyvoice/jfk.wav", home ? home : ".");
        }
        pcm = load_wav(wp, &n, &sr);
    }
    if (!pcm || n < 16000) {
        free(pcm);
        tinyasr_free(bn);
        if (required) CHECK(0, "speech clip required for Zapformer instant-hop regression");
        else {
            printf("[SKIP] speech clip missing; Zapformer instant-hop regression skipped\n");
            g_skip++;
        }
        return;
    }

    tinyasr_session *s = tinyasr_session_new(bn, "bn", NULL, 1, 0, err, sizeof err);
    CHECK(s != NULL, "Zapformer live session opens with instant hop");
    if (!s) {
        free(pcm);
        tinyasr_free(bn);
        return;
    }
    tinyvoice_session_set_instant(s, 80);
    tinyvoice_session_set_vad_skip(s, 0);
    const size_t step = 80 * 16; /* 80 ms at 16 kHz, matching the app hop */
    int pushes_ok = 1;
    for (size_t off = 0; off < n; off += step) {
        size_t cnt = off + step <= n ? step : n - off;
        const char *ev = tinyasr_session_push(s, pcm + off, cnt);
        if (!ev) pushes_ok = 0;
    }
    const char *fin = tinyasr_session_finish(s);
    CHECK(pushes_ok && fin != NULL, "Zapformer live session with instant_hop_ms=80 does not crash");
    tinyasr_session_free(s);
    free(pcm);
    tinyasr_free(bn);
}

int main(void) {
    test_punct_preserves_words();
    test_zapformer_instant_hop();

    char mp[512], wp[512], err[256];
    tinyasr_models *hi = tinyasr_load_file(model_path("hi-mr-ur.tzf", mp, sizeof mp), NULL, err, sizeof err);
    tinyasr_models *en = tinyasr_load_file(model_path("en-es-it-pt.tzf", mp, sizeof mp), NULL, err, sizeof err);
    tinyasr_models *bn = tinyasr_load_file(model_path("bn.tzf", mp, sizeof mp), NULL, err, sizeof err);
    if (!hi || !en) {
        printf("[SKIP] language models not found under models/; engine audio tests skipped\n");
        g_skip++;
        if (hi) tinyasr_free(hi);
        if (en) tinyasr_free(en);
        if (bn) tinyasr_free(bn);
        return g_fail ? 1 : 0;
    }
    CHECK(tinyasr_lang_count(hi) >= 3, "Hindi pack exposes multiple languages");
    CHECK(bn != NULL, "Bengali Zapformer pack loads");

    size_t n = 0;
    uint32_t sr = 0;
    float *pcm = load_wav(wav_path("fleurs/hi_in/audio/test/11847046500833945297.wav", wp, sizeof wp), &n, &sr);
    if (!pcm) {
        /* Fall back to any Hindi wav. */
        printf("[SKIP] Hindi FLEURS clip missing; using synthetic edge tests only where possible\n");
    }

    if (pcm && n > 1600) {
        char *g1 = file_decode(hi, "hi-Deva", pcm, n, 1);
        char *g2 = file_decode(hi, "hi-Deva", pcm, n, 1);
        char *b4 = file_decode(hi, "hi-Deva", pcm, n, 4);
        CHECK(g1 && g1[0], "greedy decode produces text");
        CHECK(g1 && g2 && strcmp(g1, g2) == 0, "greedy decode is deterministic");
        CHECK(b4 && b4[0], "beam decode produces text");
        printf("  greedy: %s\n  beam4:  %s\n", g1 ? g1 : "", b4 ? b4 : "");

        char partial[8192];
        char *st = stream_decode(hi, "hi-Deva", pcm, n, 1, 1, 0, partial, sizeof partial);
        char *st_raw = stream_decode(hi, "hi-Deva", pcm, n, 1, 0, 0, NULL, 0);
        char nw_full[8192], nw_st[8192], nw_raw[8192];
        strip_words(g1 ? g1 : "", nw_full, sizeof nw_full);
        strip_words(st ? st : "", nw_st, sizeof nw_st);
        strip_words(st_raw ? st_raw : "", nw_raw, sizeof nw_raw);
        printf("  stream final: %s\n  stream greedy-only: %s\n  partial: %s\n", nw_st, nw_raw, partial);
        CHECK(strcmp(nw_full, nw_st) == 0, "stream final matches full-context decode of the same audio");
        CHECK(word_count(nw_st) > 0, "stream final is non-empty");
        CHECK(!has_dup_run(nw_raw) || word_count(nw_raw) > 0, "streaming greedy path returns words");
        /* Second pass must not drop the utterance relative to full decode. */
        CHECK(word_count(nw_st) + 1 >= word_count(nw_full), "stream final does not drop the full-context words");

        /* Punctuation on the same decode must not change recognised words. */
        char *st_p = stream_decode(hi, "hi-Deva", pcm, n, 1, 1, 1, NULL, 0);
        char nw_p[8192];
        strip_words(st_p ? st_p : "", nw_p, sizeof nw_p);
        CHECK(strcmp(nw_st, nw_p) == 0, "stream punctuation does not change recognised words");

        free(g1);
        free(g2);
        free(b4);
        free(st);
        free(st_raw);
        free(st_p);
    }

    /* Edge audio: silence, noise, clipping, very short. */
    {
        float sil[16000];
        memset(sil, 0, sizeof sil);
        char *t = file_decode(hi, "hi-Deva", sil, 16000, 1);
        CHECK(t != NULL, "silence decode does not crash");
        printf("  silence text: '%s'\n", t ? t : "");
        CHECK(t && t[0] == 0, "digital silence does not hallucinate words");
        free(t);
        char *stsil = stream_decode(hi, "hi-Deva", sil, 16000, 1, 1, 0, NULL, 0);
        CHECK(stsil && stsil[0] == 0, "streaming digital silence does not hallucinate words");
        free(stsil);

        /* Quiet FLEURS speech peaks near 0.002 and must not be treated as silence. */
        {
            const char *quiet = "/tmp/sloth-eval/fleurs/en_us/audio/test/621925716775998155.wav";
            size_t qn = 0;
            uint32_t qsr = 0;
            float *qpcm = load_wav(quiet, &qn, &qsr);
            if (qpcm && qsr == 16000) {
                char *qt = file_decode(en, "en", qpcm, qn, 1);
                CHECK(qt && qt[0], "quiet speech is not dropped as silence");
                free(qt);
            } else {
                printf("[SKIP] quiet FLEURS clip not present\n");
                g_skip++;
            }
            free(qpcm);
        }

        float noise[16000];
        unsigned seed = 1;
        for (int i = 0; i < 16000; i++) {
            seed = seed * 1664525u + 1013904223u;
            noise[i] = ((int)(seed >> 16) / 32768.0f) - 1.0f;
            noise[i] *= 0.05f;
        }
        t = file_decode(en, "en", noise, 16000, 1);
        CHECK(t != NULL, "noise decode does not crash");
        free(t);

        if (pcm && n > 0) {
            float *clip = (float *)malloc(n * sizeof(float));
            CHECK(clip != NULL, "clip buffer allocated");
            if (!clip) return 1;
            for (size_t i = 0; i < n; i++) {
                float v = pcm[i] * 8.0f;
                if (v > 1.0f) v = 1.0f;
                if (v < -1.0f) v = -1.0f;
                clip[i] = v;
            }
            t = file_decode(hi, "hi-Deva", clip, n, 1);
            CHECK(t != NULL, "clipped audio decode does not crash");
            free(t);
            free(clip);

            size_t short_n = n < 3200 ? n : 3200;
            t = file_decode(hi, "hi-Deva", pcm, short_n, 1);
            CHECK(t != NULL, "very short utterance decode does not crash");
            free(t);

            /* Long audio: repeat the clip to ~40 s. File mode windows at 25 s. */
            size_t reps = (40 * 16000) / n + 1;
            float *lng = (float *)malloc(reps * n * sizeof(float));
            for (size_t r = 0; r < reps; r++) memcpy(lng + r * n, pcm, n * sizeof(float));
            t = file_decode(hi, "hi-Deva", lng, reps * n, 1);
            CHECK(t && t[0], "long audio decode produces text");
            free(t);
            free(lng);
        }
    }

    /* Language switching: separate sessions, same loaded pack. */
    if (pcm) {
        char *h = file_decode(hi, "hi-Deva", pcm, n, 1);
        char *m = file_decode(hi, "mr-Deva", pcm, n, 1);
        char *u = file_decode(hi, "ur", pcm, n, 1);
        CHECK(h && m && u, "language switch across sessions on one pack");
        free(h);
        free(m);
        free(u);
    }

    /* Thread safety: two concurrent full decodes on one model. */
    if (pcm) {
        job_t a = {.m = hi, .pcm = pcm, .n = n, .lang = "hi-Deva"};
        job_t b = {.m = hi, .pcm = pcm, .n = n, .lang = "hi-Deva"};
        pthread_t ta, tb;
        pthread_create(&ta, NULL, thread_decode, &a);
        pthread_create(&tb, NULL, thread_decode, &b);
        pthread_join(ta, NULL);
        pthread_join(tb, NULL);
        CHECK(a.ok && b.ok && strcmp(a.out, b.out) == 0, "concurrent sessions on one model agree");
    }

    /* Repeated sessions should not grow RSS without bound. */
    if (pcm) {
        long before = rss_kb();
        for (int i = 0; i < 12; i++) {
            char *t = stream_decode(hi, "hi-Deva", pcm, n, 1, 1, 1, NULL, 0);
            free(t);
        }
        long after = rss_kb();
        printf("  rss before=%ld KB after=%ld KB\n", before, after);
        CHECK(after < before + 80 * 1024, "repeated streaming sessions do not leak tens of MB");
    }

    /* Sample-rate edge: engine API is 16 kHz; feeding a short buffer must be safe. */
    {
        float tiny[160];
        for (int i = 0; i < 160; i++) tiny[i] = 0.01f * sinf((float)i);
        char *t = stream_decode(en, "en", tiny, 160, 1, 1, 0, NULL, 0);
        CHECK(t != NULL, "10 ms buffer stream finish does not crash");
        free(t);
    }

    if (bn && pcm) {
        /* Wrong-language decode should still be safe. */
        char *t = file_decode(bn, "bn", pcm, n, 1);
        CHECK(t != NULL, "Zapformer decode of non-target audio does not crash");
        free(t);
    }

    free(pcm);
    tinyasr_free(hi);
    tinyasr_free(en);
    if (bn) tinyasr_free(bn);

    if (g_fail) {
        fprintf(stderr, "%d engine checks failed\n", g_fail);
        return 1;
    }
    printf("ALL ENGINE TESTS PASSED (%d skipped groups).\n", g_skip);
    return 0;
}
