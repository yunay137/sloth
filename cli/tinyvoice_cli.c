#include "tinyasr.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static long peak_rss_kb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return ru.ru_maxrss;
}

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Minimal dependency-free WAV loader -> mono 16 kHz float32 [-1, 1] */
static float *load_wav_16k(const char *path, size_t *out_n) {
    *out_n = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "error: cannot open audio '%s'\n", path); return NULL; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 44) { fclose(fp); fprintf(stderr, "error: wav too small\n"); return NULL; }

    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); return NULL;
    }
    fclose(fp);
    if (memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) {
        free(buf); fprintf(stderr, "error: not a RIFF/WAVE file\n"); return NULL;
    }

    uint16_t fmt = 0, ch = 0, bps = 0;
    uint32_t sr = 0;
    const uint8_t *data = NULL;
    uint32_t data_len = 0;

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
    if (!data || ch == 0 || sr == 0 || (fmt != 1 && fmt != 3)) {
        free(buf);
        fprintf(stderr, "error: unsupported WAV format (fmt=%u ch=%u sr=%u bps=%u)\n", fmt, ch, sr, bps);
        return NULL;
    }

    size_t bytes_per_sample = (size_t)(bps / 8);
    size_t n_frames = data_len / (bytes_per_sample * ch);
    float *mono = (float *)malloc((n_frames ? n_frames : 1) * sizeof(float));
    for (size_t i = 0; i < n_frames; i++) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < ch; c++) {
            const uint8_t *p = data + (i * ch + c) * bytes_per_sample;
            float v = 0.0f;
            if (fmt == 1 && bps == 16) {
                int16_t s = (int16_t)rd_u16(p);
                v = (float)s / 32768.0f;
            } else if (fmt == 1 && bps == 32) {
                int32_t s = (int32_t)rd_u32(p);
                v = (float)((double)s / 2147483648.0);
            } else if (fmt == 3 && bps == 32) {
                memcpy(&v, p, 4);
            } else if (fmt == 1 && bps == 8) {
                v = ((float)p[0] - 128.0f) / 128.0f;
            }
            acc += v;
        }
        mono[i] = acc / (float)ch;
    }
    free(buf);

    if (sr == 16000) {
        *out_n = n_frames;
        return mono;
    }
    /* Fast linear resample to 16 kHz */
    size_t out_len = (size_t)((double)n_frames * 16000.0 / (double)sr);
    float *res = (float *)malloc((out_len ? out_len : 1) * sizeof(float));
    double ratio = (double)sr / 16000.0;
    for (size_t i = 0; i < out_len; i++) {
        double src = (double)i * ratio;
        size_t i0 = (size_t)src;
        double frac = src - (double)i0;
        if (i0 + 1 < n_frames) {
            res[i] = (float)((1.0 - frac) * mono[i0] + frac * mono[i0 + 1]);
        } else {
            res[i] = mono[n_frames - 1];
        }
    }
    free(mono);
    *out_n = out_len;
    return res;
}

static void print_words_text(const char *json, int add_space_prefix) {
    if (!json) return;
    const char *p = json;
    int first = !add_space_prefix;
    while ((p = strstr(p, "\"text\":\"")) != NULL) {
        p += 8;
        if (!first) putchar(' ');
        first = 0;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) {
                p++;
                if (*p == 'n') putchar('\n');
                else if (*p == 't') putchar('\t');
                else putchar(*p);
            } else {
                putchar(*p);
            }
            p++;
        }
    }
    fflush(stdout);
}

static void usage(const char *prog) {
    fprintf(stderr,
        "tinyvoice - ultra-fast lightweight Telegram TinyASR C11 engine\n"
        "backend: %s | api v%u\n\n"
        "Usage: %s --model <path.tzf> --lang <code> --audio <path.wav> [options]\n"
        "  --stream          Use real-time chunk streaming mode\n"
        "  --instant <ms>    Enable DFlash2-style speculative live typing hop (e.g. 80)\n"
        "  --no-vad-skip     Disable silence-chunk skipping\n"
        "  --no-second-pass  Disable full-context re-decode on stream finish\n"
        "  --no-punct        Disable smart punctuation / casing\n"
        "  --vocab <pack>    Load a versioned vocabulary pack (.tvocab); repeatable\n"
        "  --contacts <file> On-device contact names, one display name per line\n"
        "  --beam <N>        Beam width for full-context pass (default: 4, 1=greedy)\n"
        "  --threads <N>     Worker threads (default: 1; use big-core count on phone)\n"
        "  --json            Print raw JSON events/words with timestamps\n"
        "  --bench           Report load time, inference ms, RTFx, and peak RSS\n",
        tinyvoice_backend_name(), tinyasr_version(), prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *audio_path = NULL;
    const char *lang = "en";
    int stream = 0, beam = 4, threads = 1, json_out = 0, bench = 0, instant_ms = 0, vad_skip = 1;
    int second_pass = 1, punct = 1;
    const char *vocab_paths[8];
    int n_vocab = 0;
    const char *contacts_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--audio") == 0 && i + 1 < argc) audio_path = argv[++i];
        else if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc) lang = argv[++i];
        else if (strcmp(argv[i], "--beam") == 0 && i + 1 < argc) beam = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--stream") == 0) stream = 1;
        else if (strcmp(argv[i], "--instant") == 0 && i + 1 < argc) { stream = 1; instant_ms = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--no-vad-skip") == 0) vad_skip = 0;
        else if (strcmp(argv[i], "--no-second-pass") == 0) second_pass = 0;
        else if (strcmp(argv[i], "--no-punct") == 0) punct = 0;
        else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) {
            if (n_vocab < 8) vocab_paths[n_vocab++] = argv[++i];
            else i++;
        }
        else if (strcmp(argv[i], "--contacts") == 0 && i + 1 < argc) contacts_path = argv[++i];
        else if (strcmp(argv[i], "--json") == 0) json_out = 1;
        else if (strcmp(argv[i], "--bench") == 0) bench = 1;
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); usage(argv[0]); return 1; }
    }
    if (!model_path || !audio_path) {
        usage(argv[0]);
        return 1;
    }

    char err[512] = {0};
    double t0 = now_sec();
    tinyasr_models *m = tinyasr_load_file(model_path, NULL, err, sizeof(err));
    double load_ms = (now_sec() - t0) * 1000.0;
    if (!m) {
        fprintf(stderr, "error loading model: %s\n", err);
        return 1;
    }
    if (threads > 1) tinyasr_set_threads(m, (uint32_t)threads);

    size_t n_samples = 0;
    float *pcm = load_wav_16k(audio_path, &n_samples);
    if (!pcm) { tinyasr_free(m); return 1; }

    tinyvoice_vocab *vocab = NULL;
    if (n_vocab > 0 || contacts_path) {
        vocab = tinyvoice_vocab_create();
        char verr[256] = {0};
        for (int vi = 0; vi < n_vocab; vi++) {
            if (!tinyvoice_vocab_load_file(vocab, vocab_paths[vi], verr, sizeof verr)) {
                fprintf(stderr, "error loading vocab: %s\n", verr);
                tinyvoice_vocab_free(vocab);
                free(pcm);
                tinyasr_free(m);
                return 1;
            }
        }
        if (contacts_path) {
            FILE *cf = fopen(contacts_path, "rb");
            if (!cf) {
                fprintf(stderr, "error: cannot open contacts\n");
                tinyvoice_vocab_free(vocab);
                free(pcm);
                tinyasr_free(m);
                return 1;
            }
            char line[256];
            while (fgets(line, sizeof line, cf)) {
                size_t L = strlen(line);
                while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = 0;
                if (L) tinyvoice_vocab_add_contact(vocab, line);
            }
            fclose(cf);
        }
    }
    double audio_sec = (double)n_samples / 16000.0;

    double ti0 = now_sec();
    double ttfw_ms = -1.0;
    double hop_ms[4096];
    int n_hops = 0;
    if (stream) {
        tinyasr_session *s = tinyasr_session_new(m, lang, now_sec, (uint32_t)beam, 0, err, sizeof(err));
        if (!s) { fprintf(stderr, "error: %s\n", err); free(pcm); tinyasr_free(m); return 1; }
        if (instant_ms > 0) tinyvoice_session_set_instant(s, (uint32_t)instant_ms);
        tinyvoice_session_set_vad_skip(s, vad_skip);
        tinyvoice_session_set_second_pass(s, second_pass);
        tinyvoice_session_set_punctuate(s, punct);
        if (vocab) tinyvoice_session_set_vocab(s, vocab);
        const size_t step = instant_ms > 0 ? (size_t)(instant_ms * 16) : 1600;
        for (size_t off = 0; off < n_samples; off += step) {
            size_t cnt = (off + step <= n_samples) ? step : (n_samples - off);
            double th0 = now_sec();
            const char *ev = tinyasr_session_push(s, pcm + off, cnt);
            double hdt = (now_sec() - th0) * 1000.0;
            if (n_hops < 4096) hop_ms[n_hops++] = hdt;
            if (ev && strcmp(ev, "[]") != 0) {
                if (ttfw_ms < 0.0 && strstr(ev, "\"text\":\"")) {
                    ttfw_ms = ((double)(off + cnt) / 16.0) + hdt;
                }
                if (json_out) printf("%s\n", ev);
            }
        }
        const char *fin = tinyasr_session_finish(s);
        if (json_out) printf("%s\n", fin ? fin : "[]");
        else { print_words_text(fin, 0); putchar('\n'); }
        tinyasr_session_free(s);
    } else {
        tinyasr_file *f = tinyasr_file_new(m, lang, (uint32_t)beam, err, sizeof(err));
        if (!f) { fprintf(stderr, "error: %s\n", err); free(pcm); tinyasr_free(m); return 1; }
        if (vocab) tinyvoice_file_set_vocab(f, vocab);
        tinyvoice_file_set_punctuate(f, punct);
        tinyasr_file_push(f, pcm, n_samples);
        tinyasr_file_finish(f);
        int piece_idx = 0;
        const char *res;
        while ((res = tinyasr_file_next(f)) != NULL) {
            if (json_out) printf("%s\n", res);
            else print_words_text(res, piece_idx > 0);
            piece_idx++;
        }
        if (!json_out) putchar('\n');
        tinyasr_file_free(f);
    }
    double infer_sec = now_sec() - ti0;
    double rtfx = infer_sec > 1e-6 ? audio_sec / infer_sec : 0.0;

    if (bench) {
        double p50 = 0.0, p95 = 0.0;
        if (n_hops > 0) {
            for (int i = 0; i < n_hops; i++)
                for (int j = i + 1; j < n_hops; j++)
                    if (hop_ms[j] < hop_ms[i]) { double t = hop_ms[i]; hop_ms[i] = hop_ms[j]; hop_ms[j] = t; }
            p50 = hop_ms[n_hops / 2];
            p95 = hop_ms[(n_hops * 95) / 100];
        }
        fprintf(stderr,
            "[tinyvoice] backend=%s threads=%d beam=%d mode=%s instant=%dms chunk=%ums\n"
            "[tinyvoice] audio=%.2fs load=%.1fms infer=%.1fms RTFx=%.1fx peak_rss=%.1fMB",
            tinyvoice_backend_name(), threads, beam, stream ? "stream" : "full", instant_ms,
            tinyasr_chunk_ms(m), audio_sec, load_ms, infer_sec * 1000.0,
            rtfx, (double)peak_rss_kb() / 1024.0);
        if (stream) {
            fprintf(stderr, " ttfw=%.1fms hop_p50=%.2fms hop_p95=%.2fms", ttfw_ms, p50, p95);
        }
        fputc('\n', stderr);
    }

#ifdef TV_PROFILE
extern double g_prof_emb_conv, g_prof_cnext, g_prof_emb_out, g_prof_stacks, g_prof_cnt;
extern double g_prof_ff, g_prof_attn, g_prof_nonlin, g_prof_sa, g_prof_cm;
#endif
    free(pcm);
    tinyvoice_vocab_free(vocab);
    tinyasr_free(m);
#ifdef TV_PROFILE
    if (g_prof_cnt > 0) {
        fprintf(stderr,
            "[PROF per-hop avg over %.0f spec hops]\n"
            "  emb_conv=%.2fms cnext=%.2fms emb_out=%.2fms stacks=%.2fms TOTAL=%.2fms\n"
            "  stacks: ff=%.2fms attn=%.2fms nonlin=%.2fms sa=%.2fms cm=%.2fms\n",
            g_prof_cnt,
            g_prof_emb_conv/g_prof_cnt, g_prof_cnext/g_prof_cnt, g_prof_emb_out/g_prof_cnt, g_prof_stacks/g_prof_cnt,
            (g_prof_emb_conv+g_prof_cnext+g_prof_emb_out+g_prof_stacks)/g_prof_cnt,
            g_prof_ff/g_prof_cnt, g_prof_attn/g_prof_cnt, g_prof_nonlin/g_prof_cnt, g_prof_sa/g_prof_cnt, g_prof_cm/g_prof_cnt);
    }
#endif
    return 0;
}
