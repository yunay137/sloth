/* tinyasr / tinyvoice: ultra-fast, lightweight on-device speech recognition engine
 * Drop-in C11 ABI compatible with Telegram's TinyASR (.tzf INT4 Zipformer models).
 *
 * Audio: mono float32, 16 kHz, range [-1.0, 1.0].
 * Returned strings are UTF-8 JSON owned by the object, valid until its next call.
 */
#ifndef TINYASR_H
#define TINYASR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tinyasr_models tinyasr_models;
typedef struct tinyasr_session tinyasr_session;
typedef struct tinyasr_file tinyasr_file;

/* Library API version (matches tinyasr 10 ABI contract). */
uint32_t tinyasr_version(void);

/* Active SIMD kernel backend name (e.g. "arm64-neon-dotprod", "arm64-neon", "x86_64-avx2-fma", "scalar-c11"). */
const char *tinyvoice_backend_name(void);

/* Runtime processor & SIMD capability detection for automatic device adaptation. */
#define TV_SIMD_NEON    (1u << 0)
#define TV_SIMD_DOTPROD (1u << 1)
#define TV_SIMD_FP16    (1u << 2)
#define TV_SIMD_I8MM    (1u << 3)
#define TV_SIMD_AVX2    (1u << 4)
#define TV_SIMD_FMA     (1u << 5)

typedef enum {
    TV_TIER_ULTRA_LOW = 0,
    TV_TIER_LOW       = 1,
    TV_TIER_MID       = 2,
    TV_TIER_HIGH      = 3
} tinyvoice_device_tier;

typedef enum {
    TV_POWER_PERFORMANCE   = 0,
    TV_POWER_BALANCED      = 1,
    TV_POWER_BATTERY_SAVER = 2
} tinyvoice_power_mode;

typedef struct {
    uint32_t cpu_cores;
    uint32_t big_cores;
    uint32_t max_khz;
    uint32_t simd_flags;
    uint32_t recommended_threads;
    uint32_t recommended_beam;
    uint32_t recommended_instant_ms;
    int recommended_tier; /* tinyvoice_device_tier */
    char arch[24];
} tinyvoice_cpu_info;

void tinyvoice_detect_cpu(tinyvoice_cpu_info *out);

/* Power mode control for mobile battery & thermal compatibility (default: TV_POWER_BALANCED).
 * TV_POWER_BATTERY_SAVER disables worker busy-spinning and avoids prime-core affinity pinning. */
void tinyvoice_set_power_mode(tinyasr_models *m, int mode);
int tinyvoice_get_power_mode(const tinyasr_models *m);

/* Load model from memory buffer (.tzf uncompressed INT4 Zipformer). vad may be NULL (uses built-in lightweight VAD). */
tinyasr_models *tinyasr_load(const uint8_t *asr, size_t asr_len, const uint8_t *vad, size_t vad_len, char *err,
                             size_t err_len);

/* Stream-load .tzf directly from disk (never holds raw file buffer alongside packed weights). */
tinyasr_models *tinyasr_load_file(const char *asr_path, const char *vad_path, char *err, size_t err_len);

void tinyasr_free(tinyasr_models *m);
uint32_t tinyasr_chunk_ms(const tinyasr_models *m);
uint32_t tinyasr_lang_count(const tinyasr_models *m);
const char *tinyasr_lang(const tinyasr_models *m, uint32_t i);

/* Parallelism control. Call after tinyasr_load while no session/file is active. */
typedef void (*tinyasr_task)(void *ctx, size_t i);
typedef void (*tinyasr_parallel_for)(void *user, size_t n, tinyasr_task task, void *ctx);
void tinyasr_set_threads(tinyasr_models *m, uint32_t threads);
void tinyasr_set_parallel_for(tinyasr_models *m, tinyasr_parallel_for parallel_for, void *user, uint32_t threads);

/* Streaming live recognition session (one language per session).
 * push / finish return UTF-8 JSON array of events:
 *   [{"type":"partial","open":[{"text":"...","start":0.12,"end":0.48}],"tail":[]}]
 *   [{"type":"commit","words":[{"text":"Hello,","start":0.12,"end":0.48}]}]
 *   [{"type":"eou","at":1.20,"p":0.91}]
 */
tinyasr_session *tinyasr_session_new(const tinyasr_models *m, const char *lang, double (*clock)(void), uint32_t beam,
                                     int low_cpu, char *err, size_t err_len);
const char *tinyasr_session_push(tinyasr_session *s, const float *pcm, size_t n);
const char *tinyasr_session_finish(tinyasr_session *s);
const char *tinyasr_session_lang(const tinyasr_session *s);
void tinyasr_session_set_context(tinyasr_session *s, const char *title, const char *description, const char *caption,
                                 float score);
/* tinyvoice Qwen4-inspired instant typing controls (100% optional, ABI-safe extension):
 *   hop_ms > 0 (e.g. 80): enables DFlash2-style speculative lookahead emitting live words in `tail`
 *     every hop_ms using a zero-copy read-only snapshot of the ring state, verified on each full chunk.
 *   hop_ms == 0: disables speculative lookahead (standard full-chunk mode). */
void tinyvoice_session_set_instant(tinyasr_session *s, uint32_t hop_ms);
/* Skip running Zipformer2 encoder layers during sustained silence (saves battery/thermals on phone). */
void tinyvoice_session_set_vad_skip(tinyasr_session *s, int enabled);
/* Auto-commit finalized sentences on speech pause so live voice typing never needs a Stop button. */
void tinyvoice_session_set_auto_commit(tinyasr_session *s, int enabled);
/* Force a soft commit after max_ms of continuous open speech to bound RAM/latency (0 = unlimited). */
void tinyvoice_session_set_max_utterance_ms(tinyasr_session *s, uint32_t max_ms);
/* VAD aggressiveness: 0=sensitive (quiet voices), 1=balanced (default), 2=aggressive (battery saver). */
void tinyvoice_session_set_vad_aggressiveness(tinyasr_session *s, int level);
void tinyasr_session_free(tinyasr_session *s);

/* Lightweight on-device Inverse Text Normalization (numbers, currency, time, percent, voice commands).
 * Writes UTF-8 into out. Returns bytes written, or -1 on error. */
int tinyvoice_itn(const char *lang, const char *text, char *out, size_t out_len);
/* Full-context second pass over the open utterance (default on). beam on the session is used here. */
void tinyvoice_session_set_second_pass(tinyasr_session *s, int enabled);
/* Smart punctuation and casing on committed / partial words (default on). */
void tinyvoice_session_set_punctuate(tinyasr_session *s, int enabled);

/* On-device punctuation and capitalisation. Writes UTF-8 into out. Returns bytes written, or -1. */
int tinyvoice_punctuate(const char *lang, const char *text, char *out, size_t out_len);

/* Versioned vocabulary pack, independent of the acoustic model.
 * File format (UTF-8):
 *   # tinyvoice-vocab 1
 *   # pack-id: apps-tech
 *   # version: 2027.01.01
 *   Output <TAB> boost <TAB> spoken1,spoken2 <TAB> langs
 * Load a newer pack at runtime; no model reload is required. */
typedef struct tinyvoice_vocab tinyvoice_vocab;
tinyvoice_vocab *tinyvoice_vocab_create(void);
void tinyvoice_vocab_free(tinyvoice_vocab *v);
int tinyvoice_vocab_load_file(tinyvoice_vocab *v, const char *path, char *err, size_t err_len);
int tinyvoice_vocab_load_mem(tinyvoice_vocab *v, const char *text, size_t len, char *err, size_t err_len);
const char *tinyvoice_vocab_version(const tinyvoice_vocab *v);
const char *tinyvoice_vocab_pack_id(const tinyvoice_vocab *v);
/* User dictionary entry. lang NULL or "*" applies to every language. */
int tinyvoice_vocab_add(tinyvoice_vocab *v, const char *lang, const char *spoken,
                        const char *output, float boost);
/* On-device personal names. The engine never writes these to disk and never
 * sends them anywhere. Call only after the user has granted contact access.
 * Passing a display name boosts the full name and each token of 3+ characters. */
int tinyvoice_vocab_add_contact(tinyvoice_vocab *v, const char *display_name);
void tinyvoice_vocab_clear_contacts(tinyvoice_vocab *v);
void tinyvoice_session_set_vocab(tinyasr_session *s, const tinyvoice_vocab *v);
void tinyvoice_file_set_vocab(tinyasr_file *f, const tinyvoice_vocab *v);
void tinyvoice_file_set_punctuate(tinyasr_file *f, int enabled);

/* Full-context file transcription (bounded sliding window for long audio).
 * tinyasr_file_next returns JSON array of {"text","start","end"} or NULL when more audio is needed.
 */
tinyasr_file *tinyasr_file_new(const tinyasr_models *m, const char *lang, uint32_t beam, char *err, size_t err_len);
void tinyasr_file_set_context(tinyasr_file *f, const char *title, const char *description, const char *caption,
                              float score);
void tinyasr_file_push(tinyasr_file *f, const float *pcm, size_t n);
void tinyasr_file_finish(tinyasr_file *f);
const char *tinyasr_file_lang(const tinyasr_file *f);
const char *tinyasr_file_next(tinyasr_file *f);
float tinyasr_file_progress(const tinyasr_file *f);
float tinyasr_file_position(const tinyasr_file *f);
void tinyasr_file_free(tinyasr_file *f);

/* Language packs (sloth-langpack v1). A pack is a directory with pack.json plus payload files.
 * Validation checks required fields, safe relative paths, sizes, SHA-256, and TZF/TLID magic
 * before any model bytes are handed to the ASR loader. */
#define TINYVOICE_PACK_MAX_LANGS 32

typedef struct {
    char id[64];
    char version[32];
    char license[64];
    char kind[16];
    char backend[32];
    char arch[16];
    char source[160];
    char dir[512];
    char asr_path[768];
    char asr_sha256[65];
    uint64_t asr_size;
    char lid_path[768];
    char lid_sha256[65];
    uint64_t lid_size;
    int tzf_version;
    int n_langs;
    char langs[TINYVOICE_PACK_MAX_LANGS][16];
    char scripts[TINYVOICE_PACK_MAX_LANGS][8];
} tinyvoice_pack_info;

typedef struct {
    int tzf_version;
    char arch[16];
    int n_langs;
    char langs[TINYVOICE_PACK_MAX_LANGS][16];
} tinyvoice_tzf_info;

typedef struct {
    uint32_t n_mels;
    uint32_t dim;
    uint32_t heads;
    uint32_t n_layers;
    int n_langs;
    char langs[128][16];
    size_t bytes;
} tinyvoice_lid_info;

int tinyvoice_tzf_probe(const char *path, tinyvoice_tzf_info *out, char *err, size_t err_len);
int tinyvoice_pack_validate(const char *pack_path, tinyvoice_pack_info *out, char *err, size_t err_len);
int tinyvoice_pack_list(const char *root, tinyvoice_pack_info *out, int cap, char *err, size_t err_len);
tinyasr_models *tinyvoice_pack_load(const char *pack_path, char *err, size_t err_len);

int tinyvoice_lid_probe(const uint8_t *buf, size_t len, tinyvoice_lid_info *out, char *err, size_t err_len);
int tinyvoice_lid_probe_file(const char *path, tinyvoice_lid_info *out, char *err, size_t err_len);
int tinyvoice_lid_has_lang(const tinyvoice_lid_info *info, const char *code);

#ifdef __cplusplus
}
#endif

#endif /* TINYASR_H */
