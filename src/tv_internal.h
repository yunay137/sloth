#ifndef TV_INTERNAL_H
#define TV_INTERNAL_H

#include "tinyasr.h"
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TV_FBANK_BINS 80
#define TV_FBANK_LEN 400
#define TV_FBANK_SHIFT 160
#define TV_FBANK_FFT 512
#define TV_SAMPLE_RATE 16000
#define TV_SUB_FW 19
#define TV_SUB_C3 128
#define TV_HEAD_K 50
#define TV_EOU_TOKEN 12
#define TV_MAX_SYM 3

/* ---------- Math helpers ---------- */
static inline float tv_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15);
    uint32_t e = (uint32_t)((h >> 10) & 0x1f);
    uint32_t m = (uint32_t)(h & 0x3ff);
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s << 31;
        } else {
            e = 127 - 15 + 1;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                e--;
            }
            bits = (s << 31) | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = (s << 31) | (0xffu << 23) | (m << 13);
    } else {
        bits = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float tv_fast_exp(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 3.4e38f;
    return expf(x);
}

static inline float tv_sigmoid(float x) { return 1.0f / (1.0f + tv_fast_exp(-x)); }

static inline float tv_softplus(float x) {
    float ax = x < 0.0f ? -x : x;
    float mx = x > 0.0f ? x : 0.0f;
    return mx + log1pf(tv_fast_exp(-ax));
}

static inline float tv_erf_approx(float x) {
    float ax = x < 0.0f ? -x : x;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - p * expf(-x * x);
    return x < 0.0f ? -y : y;
}

static inline void tv_set_err(char *err, size_t err_len, const char *msg) {
    if (err && err_len > 0) {
        snprintf(err, err_len, "%s", msg ? msg : "unknown error");
    }
}

static inline void *tv_malloc(size_t n) { return malloc(n ? n : 1); }

static inline void *tv_calloc(size_t count, size_t size) { return calloc(count ? count : 1, size ? size : 1); }

/* Resize *ptr to n bytes. On failure the original pointer is left unchanged. */
static inline int tv_realloc(void **ptr, size_t n) {
    void *p;
    if (!ptr) return 0;
    p = realloc(*ptr, n ? n : 1);
    if (!p) return 0;
    *ptr = p;
    return 1;
}

/* realloc that aborts on OOM so a failed grow cannot be used as a dangling pointer. */
static inline void *tv_xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) {
        fprintf(stderr, "tinyvoice: out of memory\n");
        abort();
    }
    return q;
}

/* ---------- Reusable bump arena (zero malloc/free inside hot inference loops) ---------- */
typedef struct {
    uint8_t *base;
    size_t cap;
    size_t off;
} tv_arena;

static inline int tv_arena_init(tv_arena *a, size_t cap) {
    a->base = (uint8_t *)tv_malloc(cap);
    a->cap = a->base ? cap : 0;
    a->off = 0;
    return a->base != NULL;
}

static inline void tv_arena_free(tv_arena *a) {
    free(a->base);
    a->base = NULL;
    a->cap = 0;
    a->off = 0;
}

static inline size_t tv_arena_mark(const tv_arena *a) { return a->off; }
static inline void tv_arena_reset(tv_arena *a, size_t mark) { a->off = mark; }

static inline float *tv_arena_alloc_f32(tv_arena *a, size_t count) {
    size_t bytes = count * sizeof(float);
    if (a && a->base) {
        size_t aligned = (a->off + 31u) & ~(size_t)31u;
        if (aligned + bytes <= a->cap) {
            float *p = (float *)(a->base + aligned);
            a->off = aligned + bytes;
            return p;
        }
    }
    return (float *)tv_malloc(bytes ? bytes : sizeof(float));
}

static inline int tv_arena_owns(const tv_arena *a, const void *ptr) {
    if (!a || !a->base || !ptr) return 0;
    const uint8_t *p = (const uint8_t *)ptr;
    return p >= a->base && p < a->base + a->cap;
}

static inline void tv_arena_maybe_free(const tv_arena *a, void *ptr) {
    if (ptr && !tv_arena_owns(a, ptr)) free(ptr);
}

/* ---------- Runtime CPU feature probes ---------- */
int tv_cpu_has_dotprod(void);
int tv_cpu_has_i8mm(void);

/* ---------- Thread pool ---------- */
typedef struct tv_pool tv_pool;

tv_pool *tv_pool_create(uint32_t threads);
void tv_pool_destroy(tv_pool *p);
void tv_pool_set_threads(tv_pool *p, uint32_t threads);
void tv_pool_set_callback(tv_pool *p, tinyasr_parallel_for fn, void *user, uint32_t threads);
void tv_pool_set_power_mode(tv_pool *p, int mode);
int tv_pool_get_power_mode(const tv_pool *p);
uint32_t tv_pool_threads(const tv_pool *p);
void tv_pool_run(tv_pool *p, size_t count, size_t work, tinyasr_task task, void *ctx);

/* ---------- Quantized matrix / Linear layer ---------- */
typedef enum {
    TV_W_F32 = 0,
    TV_W_I8 = 1, /* int8 codes [rows * k_pad], f32 scales [rows * (k_pad / group)] */
    TV_W_I4 = 2 /* packed uint8 nibbles [rows * (k_pad / 2)] (lo = c+8), f32 scales [rows * (k_pad / group)] */
} tv_wkind;

typedef struct {
    tv_wkind kind;
    int rows; /* out features (N) */
    int cols; /* in features (K) */
    int k_pad; /* padded K (multiple of group for quantized) */
    int group; /* group size (64 for i4g64, cols for per-row i8) */
    int n_groups; /* k_pad / group */
    uint8_t *q; /* raw packed int4 or int8 codes (stays quantized in RAM!) */
    float *
        s; /* scales (converted from f16 to f32? Wait: f16 saves half RAM, or f32 avoids conv in inner loop; 60M/64*2 = 1.8MB f16 vs 3.6MB f32) */
    uint16_t *s16; /* optional f16 scales for minimal RAM */
    float *f32; /* used only when TV_W_F32 */
    float *bias; /* length rows, or NULL */
    uint8_t q_borrowed; /* 1 if q points into model mmap */
} tv_linear;

void tv_linear_free(tv_linear *l);
void tv_linear_apply(const tv_linear *l, const float *x, int m, float *y, tv_pool *pool);
void tv_linear_apply_single_thread(const tv_linear *l, const float *x, int m, float *y);
int tv_compiled_dotprod_available(void);
int32_t tv_dot_i4g64_neon_dotprod(const uint8_t *wp, const int8_t *xq, int32_t xsum);
void tv_linear_i4g64_neon_dotprod(const tv_linear *l, const int8_t *xq, const float *xs, const int32_t *xsum, float *y,
                                  int m, int n0, int n1);

/* Vectorized kernels */
void tv_swoosh_l(float *x, size_t n);
void tv_swoosh_r(float *x, size_t n);
void tv_gelu(float *x, size_t n);
void tv_silu(float *x, size_t n);
void tv_swash(float *x, size_t n);
void tv_sigmoid_inplace(float *x, size_t n);
void tv_tanh_inplace(float *x, size_t n);
void tv_sigmoid_mul_inplace(const float *z, int d, float *out);
void tv_softmax_inplace(float *x, size_t n);
float tv_log_sum_exp(const float *x, size_t n, float max_val);
float tv_sum_diff_sq(const float *x, const float *b, size_t n);
void tv_dec_conv_g4(const float *w_packed, const float *rows, int d, int c, float *out);
void tv_gemm_attn_qk(const float *qh, int t, const float *k, int tk, int qd, int k_stride, int k_off, float *out);
void tv_gemm_attn_wv(const float *w, int t, int tk, const float *v, int vd_head, int v_stride, int v_off, float *out);

/* ---------- Fbank ---------- */
typedef struct {
    float window[TV_FBANK_LEN];
    int mel_first[TV_FBANK_BINS];
    int mel_len[TV_FBANK_BINS];
    float *mel_w[TV_FBANK_BINS];
    float tw_re[TV_FBANK_FFT / 2];
    float tw_im[TV_FBANK_FFT / 2];
} tv_fbank;

void tv_fbank_init(tv_fbank *fb);
void tv_fbank_free(tv_fbank *fb);
size_t tv_fbank_num_frames(size_t n_samples);
size_t tv_fbank_num_ready(size_t n_samples);
void tv_fbank_frame(const tv_fbank *fb, const float *x, size_t len, size_t off, size_t frame_idx, float *out80);
void tv_fbank_frames(const tv_fbank *fb, const float *x, size_t len, size_t off, size_t lo, size_t hi, float *out,
                     tv_pool *pool);

/* ---------- Lightweight Streaming VAD ---------- */
typedef struct {
    float noise_floor;
    float smooth_energy;
    float on_thresh;
    float off_thresh;
    int speech_frames;
    int sil_frames;
    int in_speech;
    int aggressiveness; /* 0=sensitive, 1=balanced, 2=aggressive */
} tv_vad;

void tv_vad_init(tv_vad *v, float on_thresh, float off_thresh);
void tv_vad_set_aggressiveness(tv_vad *v, int level);
/* Feed 16 kHz mono chunk; returns probability [0..1] and updates in_speech. */
float tv_vad_process(tv_vad *v, const float *pcm, size_t n);

/* ---------- Model Structures ---------- */
typedef struct {
    char *code;
    char *full_stop;
    char *quote_open;
    char *quote_close;
    char *own;
    char *ends;
    char *trim;
    int units_mode; /* 0 = word, 1 = char, 2 = khmer */
} tv_lang_info;

typedef struct {
    float *bias;
    float scale;
    int dim;
} tv_bias_norm;

typedef struct {
    tv_linear inp;
    tv_linear out;
} tv_ff;

typedef struct {
    tv_linear in_proj;
    tv_linear pos;
    int heads;
    int qd;
    int pd;
} tv_attn_wts;

typedef struct {
    tv_linear inp;
    tv_linear out;
    int heads;
} tv_self_attn;

typedef struct {
    tv_linear inp;
    tv_linear out;
    int hid;
} tv_nonlin_attn;

typedef struct {
    tv_linear inp;
    float *causal_w; /* half x dim */
    float *causal_b; /* dim */
    float *chunk_w; /* kernel x dim */
    float *chunk_b; /* dim */
    float *scale; /* 2 x kernel x dim */
    tv_linear out;
    int dim;
    int kernel;
    int half;
} tv_conv_mod;

typedef struct {
    tv_attn_wts attn;
    tv_ff ff1, ff2, ff3;
    tv_nonlin_attn nonlin;
    tv_self_attn sa1, sa2;
    tv_conv_mod conv1, conv2;
    tv_bias_norm norm;
    float *bypass;
    float *bypass_mid;
} tv_layer;

typedef struct {
    tv_layer *layers;
    int n_layers;
    int dim;
    int ds;
    float *down; /* len ds */
    float *combine; /* len dim */
} tv_stack;

typedef struct {
    tv_linear c0; /* 1->8, 3x3 */
    tv_linear c1; /* 8->32, 3x3 s2 */
    tv_linear c2; /* 32->128, 3x3 s(1,2) */
    float *dw_w; /* 49 x 128 */
    float *dw_b; /* 128 */
    tv_linear pw1;
    tv_linear pw2;
    tv_linear out; /* 19*128 -> d0 (permuted) */
    tv_bias_norm norm;
} tv_embed;

typedef struct {
    tv_linear e;
    float *pos; /* HEAD_K * hd */
    tv_linear att;
    tv_linear d;
    tv_linear out0;
    tv_linear out2;
    int hd;
    int dd;
} tv_eou_head;

typedef struct {
    tv_linear ih; /* 4H x D, bias = b_ih + b_hh */
    tv_linear hh; /* 4H x H */
    tv_linear proj; /* D x H */
    float gate;
    int hidden;
} tv_lstm;

typedef struct {
    int k2;
    float *dw_w; /* dec_dim * k2, row-major [o * k2 + t] */
    float *dw_b;
    tv_linear lin_in;
    tv_linear lin_out;
    float gate;
} tv_dec_conv2;

/* Compact Aho-Corasick context graph over BPE token IDs. */
typedef struct tv_ctx_graph tv_ctx_graph;

/* ---------- Zapformer encoder ---------- */
typedef struct {
    float scale;
    float eps2;
} tv_rms_norm;

typedef struct {
    float scale;
    float offset;
    float ballast_frames;
    float ballast_sum;
} tv_cseq_norm;

typedef struct {
    tv_linear in_proj;
    tv_linear out_proj;
} tv_zap_ffn;

typedef struct {
    tv_linear in_proj;
    float *dw_w; /* kernel x dim, tap-major */
    float *wm_w;
    tv_linear out_proj;
    int dim;
    int kernel;
} tv_zap_conv;

typedef struct {
    tv_rms_norm in_norm;
    tv_linear qkp_in_proj;
    float *rel_w; /* heads * pd * 128 */
    tv_linear vg_in_proj;
    float *wm_w; /* heads * vd */
    tv_linear out_proj;
    int heads, qd, pd, vd;
} tv_zap_attn;

typedef struct {
    tv_zap_ffn ff1;
    tv_zap_attn attn;
    tv_zap_conv conv;
    tv_zap_ffn ff2;
    int has_conv;
    tv_cseq_norm norm;
} tv_zap_layer;

typedef struct {
    int ds;
    int dim;
    tv_linear proj;
    tv_linear proj_t;
    float input_scale;
    float *residual_scales; /* n_layers + 1 */
    tv_zap_layer *layers;
    int n_layers;
} tv_zap_stack;

typedef struct {
    tv_linear c0, c1, c2;
    float *dw_w; /* 49 x 128 tap-major */
    float *dw_b;
    tv_linear pw1, pw2, out;
} tv_zap_embed;

typedef struct {
    tv_zap_embed embed;
    tv_zap_stack *stacks;
    int n_stacks;
    tv_rms_norm out_norm;
    int d0;
    int enc_dim;
    int ds_max;
    int out_ds;
} tv_zapformer;

typedef struct {
    tv_linear enc;
    tv_linear dec;
    tv_linear *out; /* per lang */
    uint32_t **out_ids; /* per lang: maps local idx -> global vocab id */
    int *out_len; /* per lang */
} tv_joiner;

typedef struct {
    uint8_t *q; /* [vocab * dec_dim] if i8 */
    float *s; /* [vocab] if i8 */
    float *f32; /* [vocab * dec_dim] if f32 */
    int vocab;
    int dim;
    int is_i8;
} tv_emb;

typedef struct {
    float *key; /* left * heads * qd */
    float *nonlin; /* left * hid */
    float *val1; /* left * vdim1 */
    float *val2; /* left * vdim2 */
    float *conv1; /* (k/2) * dim */
    float *conv2; /* (k/2) * dim */
    /* Cached relative positional projection (invariant for fixed chunk left+t) */
    float *pos_pt; /* heads * pd * np (pre-transposed for fast dot product) */
    int pos_left;
    int pos_t;
    /* Secondary 2-slot cache for speculative sub-chunk windows (tc=4 and tc=8, zero thrash!) */
    float *spec_pos_pt[2];
    int spec_pos_left[2];
    int spec_pos_t[2];
} tv_layer_state;

typedef struct {
    tv_layer_state *layers;
    int n_layers;
    /* Cached relative positional encoding table for this stack */
    float *pe;
    int pe_left;
    int pe_t;
    float *spec_pe[2];
    int spec_pe_left[2];
    int spec_pe_t[2];
} tv_stack_state;

struct tinyasr_models {
    tv_embed embed;
    tv_stack *stacks;
    int n_stacks;
    int d0;
    int enc_dim;
    int pos_dim;
    int left;
    int chunk;
    int context;
    int dec_dim;
    int joiner_dim;
    float *out_down;
    int out_down_len;

    float **lang_vec; /* [n_langs][d0] */
    float **lang_dec; /* optional [n_langs][dec_dim] */
    int has_lang_dec;

    tv_emb dec_emb;
    float *dec_conv_packed; /* grouped conv weights packed for 4x4 kernel */
    int dec_conv_dim;
    int dec_conv_k;

    tv_joiner joiner;
    tv_linear dur; /* TDT duration head; rows==0 if absent */
    int has_dur;
    tv_lstm lstm;
    int has_lstm;
    tv_dec_conv2 conv2;
    int has_conv2;

    int is_zap;
    tv_zapformer zap;

    int has_head;
    tv_eou_head head;

    char **pieces;
    int n_pieces;

    tv_lang_info *langs;
    int n_langs;

    float vad_on;
    float vad_off;

    tv_fbank fb;
    tv_pool *pool;
    void *mmap_base;
    size_t mmap_len;
};

typedef struct {
    uint32_t id;
    uint32_t frame;
    float logp;
} tv_token;

typedef struct {
    char *text;
    float start;
    float end;
    float t_last_alnum;
    float logp;
    int join;
} tv_word;

typedef struct {
    uint32_t *ctx;
    int ctx_len;
    int ctx_cap;
    float *out; /* joiner_dim */
    float *h; /* LSTM hidden, or NULL */
    float *c; /* LSTM cell, or NULL */
    int lang;
    int skip; /* TDT: frames of the next chunk already jumped over */
    int run; /* TDT: zero-duration tokens in a row */
    uint16_t ctx_state;
} tv_decoding;

/* TZF loader */
tinyasr_models *tv_tzf_load_file(const char *path, char *err, size_t err_len);
tinyasr_models *tv_tzf_load_mem(const uint8_t *buf, size_t len, char *err, size_t err_len);
int tv_find_lang(const tinyasr_models *m, const char *lang, char *err, size_t err_len);

/* WAV loader: mono 16 kHz float32 in [-1, 1]. Errors go to stderr. */
float *tv_load_wav_16k(const char *path, size_t *out_n);

/* Zipformer2 / Zapformer encoder */
float *tv_encode_full(const tinyasr_models *m, const float *feats, int t, int lang, int *out_te);
float *tv_zap_encode(const tinyasr_models *m, const float *feats, int t, int lang, int chunk_size, int left_frames,
                     int *out_te);
void tv_zap_free(tv_zapformer *z);
int tv_zap_chunk_slice(int te, int out_step, int *start, int *end);
typedef struct tv_zap_stream_state tv_zap_stream_state;
tv_zap_stream_state *tv_zap_stream_state_new(const tinyasr_models *m);
void tv_zap_stream_state_free(const tinyasr_models *m, tv_zap_stream_state *st);
float *tv_zap_encode_chunk(const tinyasr_models *m, const float *feats, int win_t, int lang, tv_zap_stream_state *st,
                           int *out_te);
tv_stack_state *tv_stream_states_new(const tinyasr_models *m);
void tv_stream_states_free(const tinyasr_models *m, tv_stack_state *states);
float *tv_encode_chunk(const tinyasr_models *m, const float *feats, int win_t, int lang, float *embed_cache,
                       tv_stack_state *states, int *processed, tv_arena *arena, int *out_te);
/* Zero-copy speculative lookahead: reads committed ring caches WITHOUT mutating state! */
float *tv_encode_chunk_speculative(const tinyasr_models *m, const float *feats, int win_t, int lang,
                                   const float *embed_cache, const tv_stack_state *states, int processed,
                                   tv_arena *arena, int *out_te);

/* EOU head */
float tv_head_prob(const tinyasr_models *m, const float *enc, int te, const tv_token *toks, int n_toks);

/* Decoder + Beam Search */
void tv_dec_init(const tinyasr_models *m, tv_decoding *d, int lang);
void tv_dec_copy(const tinyasr_models *m, const tv_decoding *src, tv_decoding *dst);
void tv_dec_free(tv_decoding *d);
tv_token *tv_decode_greedy(const tinyasr_models *m, const float *enc, int te, int lang, tv_decoding *dec,
                           uint32_t frame0, int *out_n);
tv_token *tv_decode_greedy_ctx(const tinyasr_models *m, const float *enc, int te, int lang, tv_decoding *dec,
                               uint32_t frame0, const tv_ctx_graph *cg, int *out_n);
tv_token *tv_decode_beam(const tinyasr_models *m, const float *enc, int te, int lang, int beam, uint32_t frame0,
                         int *out_n);
/* Decode with optional context graph. beam<=1 uses greedy (TDT or RNN-T). */
tv_token *tv_decode_search(const tinyasr_models *m, const float *enc, int te, int lang, tv_decoding *dec, int beam,
                           uint32_t frame0, const tv_ctx_graph *cg, int *out_n);

/* Context biasing */
tv_ctx_graph *tv_ctx_from_sources(const tinyasr_models *m, int lang, const char *title, const char *description,
                                  const char *caption, float score);
tv_ctx_graph *tv_ctx_from_phrase_list(const tinyasr_models *m, int lang, const char **phrases, const float *boosts,
                                      int n, float default_score);
void tv_ctx_free(tv_ctx_graph *g);
float tv_ctx_delta(const tv_ctx_graph *g, uint16_t state, uint32_t token_id);
uint16_t tv_ctx_step(const tv_ctx_graph *g, uint16_t state, uint32_t token_id, float *delta);
float tv_ctx_finalize(const tv_ctx_graph *g, uint16_t state);

struct tinyvoice_vocab;
tv_ctx_graph *tv_vocab_build_graph(const struct tinyvoice_vocab *v, const tinyasr_models *m, int lang);
int tv_vocab_rewrite_words(const struct tinyvoice_vocab *v, const char *lang, tv_word *ws, int n);

/* Punctuation / casing */
int tv_punctuate_text(const char *lang, const char *full_stop, const char *text, char *out, size_t out_len);
void tv_punctuate_words(const tinyasr_models *m, int lang, tv_word *ws, int n, int capitalize_first);

/* Text & JSON formatting */
tv_word *tv_tokens_to_words(const tinyasr_models *m, const tv_token *toks, int n_toks, int lang, float t0,
                            int capitalize_first, int force_end_stop, int *out_n);
void tv_words_free(tv_word *ws, int n);
char *tv_words_to_json_array(const tv_word *ws, int n);
void tv_json_append_escaped(char **buf, size_t *len, size_t *cap, const char *s);

#endif /* TV_INTERNAL_H */
