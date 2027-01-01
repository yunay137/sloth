#include "tv_internal.h"
#include "tv_sha256.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

/* Always-on checks: assert() disappears under NDEBUG and would silently skip tests. */
#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
            exit(1); \
        } \
    } while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Match the engine's group-64 INT8 activation quantizer (even/odd packed). */
static void quant_act_ref_group64(const float *x, int cols, int k_pad, int8_t *xq, float *xs) {
    int n_groups = k_pad / 64;
    for (int g = 0; g < n_groups; g++) {
        int off = g * 64;
        int end = off + 64 <= cols ? off + 64 : cols;
        float mx = 0.0f;
        for (int j = off; j < end; j++) {
            float a = fabsf(x[j]);
            if (a > mx) mx = a;
        }
        float sc = mx > 1e-12f ? mx * (1.0f / 127.0f) : 0.0f;
        float inv = mx > 1e-12f ? 127.0f / mx : 0.0f;
        xs[g] = sc;
        for (int j = off; j < end; j++) {
            int v = (int)lrintf(x[j] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            int local = j - off;
            int dst = (local & 1) ? (32 + (local >> 1)) : (local >> 1);
            xq[off + dst] = (int8_t)v;
        }
        for (int j = end; j < off + 64; j++) {
            int local = j - off;
            int dst = (local & 1) ? (32 + (local >> 1)) : (local >> 1);
            xq[off + dst] = 0;
        }
    }
}

static void dequant_act_group64(const int8_t *xq, const float *xs, int k_pad, float *out) {
    int n_groups = k_pad / 64;
    for (int g = 0; g < n_groups; g++) {
        for (int j = 0; j < 64; j++) {
            int src = (j & 1) ? (32 + (j >> 1)) : (j >> 1);
            out[g * 64 + j] = (float)xq[g * 64 + src] * xs[g];
        }
    }
}

static void fill_i4_linear(tv_linear *l, float *w_ref, int N, int K, uint32_t *seed) {
    memset(l, 0, sizeof(*l));
    l->kind = TV_W_I4;
    l->rows = N;
    l->cols = K;
    l->k_pad = K;
    l->group = 64;
    l->n_groups = K / 64;
    l->q = (uint8_t *)tv_malloc((size_t)N * (K / 2));
    l->s = (float *)tv_malloc((size_t)N * l->n_groups * sizeof(float));
    l->bias = (float *)tv_malloc((size_t)N * sizeof(float));
    CHECK(l->q && l->s && l->bias);
    for (int r = 0; r < N; r++) {
        *seed = *seed * 1664525u + 1013904223u;
        l->bias[r] = ((float)((int)(*seed & 255) - 128)) / 256.0f;
        for (int g = 0; g < l->n_groups; g++) {
            *seed = *seed * 1664525u + 1013904223u;
            float sc = 0.01f + ((float)(*seed & 1023) / 1024.0f) * 0.05f;
            l->s[r * l->n_groups + g] = sc;
            for (int j = 0; j < 64; j += 2) {
                *seed = *seed * 1664525u + 1013904223u;
                int c0 = (int)(*seed % 15) - 7;
                *seed = *seed * 1664525u + 1013904223u;
                int c1 = (int)(*seed % 15) - 7;
                l->q[r * (K / 2) + (g * 64 + j) / 2] = (uint8_t)(((c0 + 8) & 0x0f) | (((c1 + 8) & 0x0f) << 4));
                w_ref[r * K + g * 64 + j] = (float)c0 * sc;
                w_ref[r * K + g * 64 + j + 1] = (float)c1 * sc;
            }
        }
    }
}

static void check_matmul_against_refs(const tv_linear *l, const float *w_ref, const float *x, const float *y, int M,
                                      int N, int K, float *max_kernel_abs, float *max_quant_rel,
                                      float *max_quant_bound_ratio) {
    int8_t *xq = (int8_t *)tv_malloc((size_t)K);
    float *xs = (float *)tv_malloc((size_t)l->n_groups * sizeof(float));
    float *x_deq = (float *)tv_malloc((size_t)K * sizeof(float));
    CHECK(xq && xs && x_deq);

    for (int i = 0; i < M; i++) {
        quant_act_ref_group64(x + (size_t)i * K, K, K, xq, xs);
        dequant_act_group64(xq, xs, K, x_deq);
        for (int r = 0; r < N; r++) {
            float ref_f32 = l->bias[r];
            float ref_q = l->bias[r];
            float bound = 0.0f;
            for (int k = 0; k < K; k++) {
                float w = w_ref[r * K + k];
                ref_f32 += w * x[i * K + k];
                ref_q += w * x_deq[k];
                /* INT8 rounding is at most half a quantization step. */
                bound += fabsf(w) * (0.5f * xs[k / 64] + 1e-6f);
            }
            float kernel_abs = fabsf(y[i * N + r] - ref_q);
            float quant_abs = fabsf(y[i * N + r] - ref_f32);
            float quant_rel = quant_abs / (fabsf(ref_f32) + 1.0f);
            float ratio = bound > 0.0f ? quant_abs / bound : 0.0f;
            if (kernel_abs > *max_kernel_abs) *max_kernel_abs = kernel_abs;
            if (quant_rel > *max_quant_rel) *max_quant_rel = quant_rel;
            if (ratio > *max_quant_bound_ratio) *max_quant_bound_ratio = ratio;
            /* Kernel arithmetic must match the INT8-activation reference. */
            CHECK(kernel_abs < 1e-4f);
            /* Quantization error must stay inside the analytic INT8 bound. */
            CHECK(quant_abs <= bound + 1e-4f);
        }
    }
    free(xq);
    free(xs);
    free(x_deq);
}

static void test_i4g64_accuracy(void) {
    const int M = 13, N = 128, K = 256; /* K=256 => 4 groups of 64 */
    tv_linear l;
    float *w_ref = (float *)tv_malloc((size_t)N * K * sizeof(float));
    CHECK(w_ref);
    uint32_t seed = 12345;
    fill_i4_linear(&l, w_ref, N, K, &seed);

    float *x = (float *)tv_malloc((size_t)M * K * sizeof(float));
    CHECK(x);
    for (int i = 0; i < M * K; i++) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = ((float)((int)(seed % 2001) - 1000)) / 500.0f;
    }

    float *y = (float *)tv_malloc((size_t)M * N * sizeof(float));
    CHECK(y);
    tv_linear_apply_single_thread(&l, x, M, y);

    float max_kernel_abs = 0.0f, max_quant_rel = 0.0f, max_bound_ratio = 0.0f;
    check_matmul_against_refs(&l, w_ref, x, y, M, N, K, &max_kernel_abs, &max_quant_rel, &max_bound_ratio);
    printf("[PASS] i4g64 matmul (%s): kernel_abs=%.3e quant_rel=%.5f bound_ratio=%.3f\n", tinyvoice_backend_name(),
           max_kernel_abs, max_quant_rel, max_bound_ratio);

    /* Also test M=1, M=2, M=3, M=4, M=7 */
    int test_ms[] = {1, 2, 3, 4, 7};
    for (size_t mi = 0; mi < sizeof(test_ms) / sizeof(test_ms[0]); mi++) {
        int tm = test_ms[mi];
        tv_linear_apply_single_thread(&l, x, tm, y);
        float kabs = 0.0f, qrel = 0.0f, br = 0.0f;
        check_matmul_against_refs(&l, w_ref, x, y, tm, N, K, &kabs, &qrel, &br);
        CHECK(kabs < 1e-4f);
    }
    printf("[PASS] i4g64 edge shapes (M=1,2,3,4,7)\n");

    free(w_ref);
    free(x);
    free(y);
    tv_linear_free(&l);

    /* Microbenchmarks across realistic Zipformer streaming & decoder shapes */
    tv_pool *pool = tv_pool_create(1);
    CHECK(pool);
    struct {
        int m, k, n, iters;
        const char *name;
    } shapes[] = {
        {1, 512, 500, 1000, "joiner M=1 (1x512x500)"},
        {8, 512, 1536, 400, "chunk  M=8 (8x512x1536)"},
        {16, 512, 1536, 300, "chunk  M=16 (16x512x1536)"},
        {64, 512, 1536, 200, "full   M=64 (64x512x1536)"},
    };
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        int BM = shapes[si].m, BK = shapes[si].k, BN = shapes[si].n, iters = shapes[si].iters;
        l.kind = TV_W_I4;
        l.rows = BN;
        l.cols = BK;
        l.k_pad = BK;
        l.group = 64;
        l.n_groups = BK / 64;
        l.q = (uint8_t *)tv_calloc((size_t)BN * (BK / 2), 1);
        l.s = (float *)tv_calloc((size_t)BN * l.n_groups, sizeof(float));
        x = (float *)tv_calloc((size_t)BM * BK, sizeof(float));
        y = (float *)tv_calloc((size_t)BM * BN, sizeof(float));
        CHECK(l.q && l.s && x && y);
        for (int i = 0; i < BN * (BK / 2); i++) l.q[i] = (uint8_t)(i * 37 + 0x55);
        for (int i = 0; i < BN * l.n_groups; i++) l.s[i] = 0.02f;
        for (int i = 0; i < BM * BK; i++) x[i] = ((float)((i % 19) - 9)) * 0.1f;
        tv_linear_apply(&l, x, BM, y, pool); /* warmup */
        double t0 = now_sec();
        for (int it = 0; it < iters; it++) tv_linear_apply(&l, x, BM, y, pool);
        double dt = now_sec() - t0;
        double gops = (2.0 * BM * BN * BK * iters) / (dt * 1e9);
        printf("[BENCH] i4g64 %-26s: %.3f ms/call (%.1f GOP/s)\n", shapes[si].name, (dt * 1000.0) / iters, gops);
        free(x);
        free(y);
        tv_linear_free(&l);
    }
    tv_pool_destroy(pool);
}

static void test_extra_kernels(void) {
    /* Verify and bench tv_gemm_attn_wv, tv_softmax_inplace, tv_swoosh_r */
    const int T = 16, TK = 80, VD = 64, N_ACT = 16 * 1536;
    float *w = (float *)tv_malloc((size_t)T * TK * sizeof(float));
    float *v = (float *)tv_malloc((size_t)TK * VD * sizeof(float));
    float *out = (float *)tv_malloc((size_t)T * VD * sizeof(float));
    float *ref = (float *)tv_calloc((size_t)T * VD, sizeof(float));
    CHECK(w && v && out && ref);
    for (int i = 0; i < T * TK; i++) w[i] = (float)(i % 17) * 0.01f;
    for (int i = 0; i < TK * VD; i++) v[i] = ((float)((i % 23) - 11)) * 0.05f;
    tv_gemm_attn_wv(w, T, TK, v, VD, VD, 0, out);
    for (int i = 0; i < T; i++) {
        for (int j = 0; j < TK; j++) {
            for (int c = 0; c < VD; c++) ref[i * VD + c] += w[i * TK + j] * v[j * VD + c];
        }
    }
    float max_err = 0.0f;
    for (int i = 0; i < T * VD; i++) {
        float e = fabsf(out[i] - ref[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-4f);
    double t0 = now_sec();
    for (int it = 0; it < 2000; it++) tv_gemm_attn_wv(w, T, TK, v, VD, VD, 0, out);
    double dt_wv = (now_sec() - t0) * 1000.0 / 2000.0;
    printf("[PASS/BENCH] tv_gemm_attn_wv (16x80x64)   : %.4f ms/call (err=%.2e)\n", dt_wv, max_err);
    free(w);
    free(v);
    free(out);
    free(ref);

    float *act = (float *)tv_malloc((size_t)N_ACT * sizeof(float));
    CHECK(act);
    for (int i = 0; i < N_ACT; i++) act[i] = ((float)(i % 201) - 100.0f) * 0.05f;
    t0 = now_sec();
    for (int it = 0; it < 200; it++) {
        act[0] = 0.1f;
        tv_swoosh_r(act, (size_t)N_ACT);
    }
    double dt_sw = (now_sec() - t0) * 1000.0 / 200.0;
    printf("[BENCH] tv_swoosh_r (24576)               : %.4f ms/call\n", dt_sw);

    float sm[128];
    for (int i = 0; i < 128; i++) sm[i] = ((float)(i % 19) - 9.0f) * 0.3f;
    tv_softmax_inplace(sm, 128);
    float sm_sum = 0.0f;
    for (int i = 0; i < 128; i++) sm_sum += sm[i];
    CHECK(fabsf(sm_sum - 1.0f) < 1e-4f);
    t0 = now_sec();
    for (int it = 0; it < 20000; it++) {
        sm[0] = 0.2f;
        tv_softmax_inplace(sm, 128);
    }
    double dt_sm = (now_sec() - t0) * 1000.0 / 20000.0;
    printf("[PASS/BENCH] tv_softmax_inplace (128)     : %.5f ms/call (sum=%.5f)\n", dt_sm, sm_sum);

    /* Verify tv_tanh_inplace and tv_sigmoid_mul_inplace */
    float th[64];
    float th_err = 0.0f;
    for (int i = 0; i < 64; i++) th[i] = ((float)i - 32.0f) * 0.15f;
    tv_tanh_inplace(th, 64);
    for (int i = 0; i < 64; i++) {
        float r = tanhf(((float)i - 32.0f) * 0.15f);
        float e = fabsf(th[i] - r);
        if (e > th_err) th_err = e;
    }
    CHECK(th_err < 1e-4f);
    float zbuf[128], gout[64];
    for (int i = 0; i < 128; i++) zbuf[i] = ((float)(i % 29) - 14.0f) * 0.25f;
    tv_sigmoid_mul_inplace(zbuf, 64, gout);
    float sg_err = 0.0f;
    for (int i = 0; i < 64; i++) {
        float r = zbuf[i] * tv_sigmoid(zbuf[64 + i]);
        float e = fabsf(gout[i] - r);
        if (e > sg_err) sg_err = e;
    }
    CHECK(sg_err < 1e-4f);
    printf("[PASS] tv_tanh_inplace (err=%.2e) & tv_sigmoid_mul_inplace (err=%.2e)\n", th_err, sg_err);
    free(act);
}

static void test_fbank_and_vad(void) {
    tv_fbank fb;
    tv_fbank_init(&fb);
    float pcm[16000];
    for (int i = 0; i < 16000; i++) pcm[i] = 0.2f * sinf(2.0f * 3.14159265f * 440.0f * (float)i / 16000.0f);
    size_t nf = tv_fbank_num_frames(16000);
    CHECK(nf == 100);
    float *feats = (float *)tv_malloc(nf * TV_FBANK_BINS * sizeof(float));
    CHECK(feats);
    tv_fbank_frames(&fb, pcm, 16000, 0, 0, nf, feats, NULL);
    for (size_t i = 0; i < nf * TV_FBANK_BINS; i++) CHECK(isfinite(feats[i]));
    printf("[PASS] fbank 100 frames finite (sample[0]=%.2f, peak=%.2f)\n", feats[0], feats[50 * 80 + 18]);

    tv_vad vad;
    tv_vad_init(&vad, 0.45f, 0.25f);
    float sil[1600] = {0};
    float p_sil = tv_vad_process(&vad, sil, 1600);
    float p_tone = tv_vad_process(&vad, pcm, 1600);
    printf("[PASS] vad p_sil=%.3f p_tone=%.3f\n", p_sil, p_tone);
    CHECK(p_sil < p_tone);

    free(feats);
    tv_fbank_free(&fb);
}

static void test_punctuate(void) {
    char out[256];
    int n = tinyvoice_punctuate("en", "ask not what your country can do for you", out, sizeof out);
    CHECK(n > 0);
    CHECK(out[0] == 'A');
    CHECK(out[strlen(out) - 1] == '.');
    n = tinyvoice_punctuate("en", "what time is it", out, sizeof out);
    CHECK(n > 0 && out[strlen(out) - 1] == '?');
    n = tinyvoice_punctuate("hi-Deva", "आप कैसे हैं", out, sizeof out);
    CHECK(n > 0);
    CHECK(strstr(out, "?") || strstr(out, "\xe0\xa5\xa4"));
    n = tinyvoice_punctuate("bn", "আপনি কেমন আছেন", out, sizeof out);
    CHECK(n > 0);
    n = tinyvoice_punctuate("ur", "آپ کیسے ہیں", out, sizeof out);
    CHECK(n > 0);
    printf("[PASS] punctuation / casing / Indic danda helpers\n");
}

static void test_api_null_safety(void) {
    CHECK(tinyasr_version() == 10u);
    CHECK(tinyasr_chunk_ms(NULL) == 0u);
    CHECK(tinyasr_lang_count(NULL) == 0u);
    CHECK(tinyasr_lang(NULL, 0) == NULL);
    CHECK(tinyasr_file_progress(NULL) == -1.0f);
    char err[128] = {0};
    CHECK(tinyasr_load_file("/nonexistent.tzf", NULL, err, sizeof(err)) == NULL);
    CHECK(strlen(err) > 0);
    printf("[PASS] API null-safety & error handling\n");
}

typedef struct {
    uint8_t *p;
    size_t n;
    size_t cap;
} tzf_buf;

static void tzf_buf_grow(tzf_buf *b, size_t add) {
    if (b->n + add <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + add) cap *= 2;
    uint8_t *p = (uint8_t *)realloc(b->p, cap);
    CHECK(p);
    b->p = p;
    b->cap = cap;
}

static void tzf_put(tzf_buf *b, const void *src, size_t n) {
    tzf_buf_grow(b, n);
    memcpy(b->p + b->n, src, n);
    b->n += n;
}

static void tzf_u8(tzf_buf *b, uint8_t v) { tzf_put(b, &v, 1); }
static void tzf_u16(tzf_buf *b, uint16_t v) {
    uint8_t d[2] = { (uint8_t)v, (uint8_t)(v >> 8) };
    tzf_put(b, d, 2);
}
static void tzf_u32(tzf_buf *b, uint32_t v) {
    uint8_t d[4] = { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    tzf_put(b, d, 4);
}
static void tzf_i32(tzf_buf *b, int32_t v) { tzf_u32(b, (uint32_t)v); }
static void tzf_str(tzf_buf *b, const char *s) {
    size_t n = strlen(s);
    CHECK(n <= 65535);
    tzf_u16(b, (uint16_t)n);
    tzf_put(b, s, n);
}
static void tzf_align4(tzf_buf *b) {
    while (b->n & 3) tzf_u8(b, 0);
}

static void tzf_cfg(tzf_buf *b, const char *key, int32_t val) {
    tzf_str(b, key);
    tzf_i32(b, val);
}

static void tzf_write_valid_cfg(tzf_buf *b, int32_t chunk, int32_t ds, int32_t shared, int32_t lang_size) {
    tzf_put(b, "TZF1", 4);
    tzf_u32(b, 15);
    tzf_cfg(b, "n_stacks", 1);
    tzf_cfg(b, "pos_dim", 48);
    tzf_cfg(b, "left_context", 128);
    tzf_cfg(b, "chunk", chunk);
    tzf_cfg(b, "context", 2);
    tzf_cfg(b, "n_langs", 1);
    tzf_cfg(b, "shared", shared);
    tzf_cfg(b, "lang_size", lang_size);
    tzf_cfg(b, "encoder_dim.0", 192);
    tzf_cfg(b, "num_encoder_layers.0", 2);
    tzf_cfg(b, "downsampling_factor.0", ds);
    tzf_cfg(b, "num_heads.0", 4);
    tzf_cfg(b, "query_head_dim.0", 32);
    tzf_cfg(b, "pos_head_dim.0", 4);
    tzf_cfg(b, "cnn_module_kernel.0", 31);
}

static tinyasr_models *tzf_load_buf(const tzf_buf *b, char *err, size_t err_len) {
    return tinyasr_load(b->p, b->n, NULL, 0, err, err_len);
}

static void expect_reject(const tzf_buf *b, const char *label) {
    char err[160] = {0};
    tinyasr_models *m = tzf_load_buf(b, err, sizeof(err));
    if (m) {
        tinyasr_free(m);
        fprintf(stderr, "expected reject for %s\n", label);
        abort();
    }
    CHECK(err[0] != '\0');
    printf("[PASS] reject %s (%s)\n", label, err);
}

static void test_malformed_tzf_models(void) {
    /* Overflowing f32 dims: 65536^4 wraps size_t to 0 and used to skip bounds checks. */
    {
        tzf_buf b = {0};
        tzf_put(&b, "TZF1", 4);
        tzf_u32(&b, 0);
        tzf_u32(&b, 1);
        tzf_str(&b, "overflow");
        tzf_u8(&b, 0);
        tzf_u8(&b, 4);
        tzf_u32(&b, 65536);
        tzf_u32(&b, 65536);
        tzf_u32(&b, 65536);
        tzf_u32(&b, 65536);
        tzf_align4(&b);
        tzf_u32(&b, 0);
        expect_reject(&b, "overflowing tensor dims");
        free(b.p);
    }

    /* Empty output vocabulary: shared and lang_size both zero. */
    {
        tzf_buf b = {0};
        tzf_write_valid_cfg(&b, 16, 1, 0, 0);
        tzf_u32(&b, 0);
        tzf_u32(&b, 1);
        tzf_str(&b, "<blk>");
        expect_reject(&b, "empty vocabulary");
        free(b.p);
    }

    /* Empty piece table. */
    {
        tzf_buf b = {0};
        tzf_write_valid_cfg(&b, 16, 1, 32, 1024);
        tzf_u32(&b, 0);
        tzf_u32(&b, 0);
        expect_reject(&b, "empty piece table");
        free(b.p);
    }

    /* Zero chunk size used to hang streaming with a zero step. */
    {
        tzf_buf b = {0};
        tzf_write_valid_cfg(&b, 0, 1, 32, 1024);
        tzf_u32(&b, 0);
        tzf_u32(&b, 1);
        tzf_str(&b, "<blk>");
        expect_reject(&b, "zero chunk size");
        free(b.p);
    }

    /* Zero downsampling factor used to divide by zero while building stream state. */
    {
        tzf_buf b = {0};
        tzf_write_valid_cfg(&b, 16, 0, 32, 1024);
        tzf_u32(&b, 0);
        tzf_u32(&b, 1);
        tzf_str(&b, "<blk>");
        expect_reject(&b, "zero downsampling factor");
        free(b.p);
    }
}

static void write_u16le(FILE *fp, uint16_t v) {
    uint8_t b[2] = { (uint8_t)v, (uint8_t)(v >> 8) };
    fwrite(b, 1, 2, fp);
}

static void write_u32le(FILE *fp, uint32_t v) {
    uint8_t b[4] = { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    fwrite(b, 1, 4, fp);
}

static int write_wav(const char *path, uint16_t fmt, uint16_t ch, uint32_t sr, uint16_t bps,
                     const void *data, uint32_t data_len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    uint32_t byte_rate = sr * ch * (bps / 8 ? bps / 8 : 1);
    uint16_t block_align = (uint16_t)(ch * (bps / 8 ? bps / 8 : 1));
    fwrite("RIFF", 1, 4, fp);
    write_u32le(fp, 36 + data_len);
    fwrite("WAVE", 1, 4, fp);
    fwrite("fmt ", 1, 4, fp);
    write_u32le(fp, 16);
    write_u16le(fp, fmt);
    write_u16le(fp, ch);
    write_u32le(fp, sr);
    write_u32le(fp, byte_rate);
    write_u16le(fp, block_align);
    write_u16le(fp, bps);
    fwrite("data", 1, 4, fp);
    write_u32le(fp, data_len);
    if (data_len) fwrite(data, 1, data_len, fp);
    fclose(fp);
    return 1;
}

static void test_wav_loader(void) {
    const char *ok_path = "/tmp/tinyvoice_ok16.wav";
    const char *bad0_path = "/tmp/tinyvoice_bps0.wav";
    const char *bad4_path = "/tmp/tinyvoice_bps4.wav";
    const char *bad24_path = "/tmp/tinyvoice_bps24.wav";
    int16_t samples[8] = { 0, 1000, -1000, 2000, -2000, 0, 123, -123 };
    CHECK(write_wav(ok_path, 1, 1, 16000, 16, samples, sizeof(samples)));
    CHECK(write_wav(bad0_path, 1, 1, 16000, 0, samples, sizeof(samples)));
    CHECK(write_wav(bad4_path, 1, 1, 16000, 4, samples, sizeof(samples)));
    CHECK(write_wav(bad24_path, 1, 1, 16000, 24, samples, 6));

    size_t n = 0;
    float *pcm = tv_load_wav_16k(ok_path, &n);
    CHECK(pcm && n == 8);
    CHECK(pcm[1] > 0.0f && pcm[2] < 0.0f);
    free(pcm);

    CHECK(tv_load_wav_16k(bad0_path, &n) == NULL);
    CHECK(tv_load_wav_16k(bad4_path, &n) == NULL);
    CHECK(tv_load_wav_16k(bad24_path, &n) == NULL);
    printf("[PASS] WAV loader accepts PCM16 and rejects bps=0/4/24\n");
}

static void test_realloc_helper(void) {
    int *p = (int *)tv_malloc(4 * sizeof(int));
    CHECK(p);
    p[0] = 42;
    CHECK(tv_realloc((void **)&p, 8 * sizeof(int)));
    CHECK(p[0] == 42);
    int *saved = p;
    CHECK(!tv_realloc(NULL, 16));
    CHECK(p == saved);
    free(p);
    printf("[PASS] tv_realloc keeps the original pointer on misuse/failure paths\n");
}

static void write_file(const char *path, const void *data, size_t n) {
    FILE *fp = fopen(path, "wb");
    CHECK(fp);
    CHECK(fwrite(data, 1, n, fp) == n);
    fclose(fp);
}

static void test_sha256_and_packs(void) {
    /* SHA-256("abc") from FIPS 180-4. */
    tv_sha256_ctx ctx;
    uint8_t hash[32];
    char hex[65];
    tv_sha256_init(&ctx);
    tv_sha256_update(&ctx, "abc", 3);
    tv_sha256_final(&ctx, hash);
    tv_sha256_hex(hash, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    printf("[PASS] sha256 abc\n");

    char dir[] = "/tmp/sloth-pack-test-XXXXXX";
    CHECK(mkdtemp(dir));
    char model_path[256], manifest[256];
    snprintf(model_path, sizeof(model_path), "%s/toy.tzf", dir);
    snprintf(manifest, sizeof(manifest), "%s/pack.json", dir);

    /* Minimal TZF6-like header: magic, empty config, empty text, empty tensors, one piece. */
    tzf_buf b = {0};
    tzf_put(&b, "TZF3", 4);
    tzf_u32(&b, 1);
    tzf_cfg(&b, "n_langs", 1);
    tzf_u32(&b, 1);
    tzf_str(&b, "lang.0");
    tzf_str(&b, "hi");
    tzf_u32(&b, 0);
    tzf_u32(&b, 1);
    tzf_str(&b, "<blk>");
    write_file(model_path, b.p, b.n);

    uint8_t mh[32];
    uint64_t msz = 0;
    CHECK(tv_sha256_file(model_path, mh, &msz));
    char mhex[65];
    tv_sha256_hex(mh, mhex);

    char json[1024];
    snprintf(json, sizeof(json),
             "{\n"
             "  \"format\": \"sloth-langpack\",\n"
             "  \"format_version\": 1,\n"
             "  \"id\": \"toy-hi\",\n"
             "  \"version\": \"1.0.0\",\n"
             "  \"license\": \"Apache-2.0\",\n"
             "  \"kind\": \"asr\",\n"
             "  \"arch\": \"zipformer\",\n"
             "  \"languages\": [{\"code\": \"hi\", \"script\": \"Deva\"}],\n"
             "  \"files\": [{\"role\": \"asr\", \"path\": \"toy.tzf\", \"sha256\": \"%s\", \"size\": %llu}]\n"
             "}\n",
             mhex, (unsigned long long)msz);
    write_file(manifest, json, strlen(json));

    tinyvoice_pack_info info;
    char err[160] = {0};
    CHECK(tinyvoice_pack_validate(dir, &info, err, sizeof(err)));
    CHECK(strcmp(info.id, "toy-hi") == 0);
    CHECK(info.n_langs == 1 && strcmp(info.langs[0], "hi") == 0);
    printf("[PASS] pack validate toy-hi\n");

    tinyvoice_pack_info listed[4];
    int n = tinyvoice_pack_list(dir, listed, 4, err, sizeof(err));
    CHECK(n == 1);
    printf("[PASS] pack list finds toy pack\n");

    /* Checksum mismatch. */
    snprintf(json, sizeof(json),
             "{\"format\":\"sloth-langpack\",\"format_version\":1,\"id\":\"toy-hi\",\"version\":\"1.0.0\","
             "\"license\":\"Apache-2.0\",\"kind\":\"asr\",\"files\":[{\"role\":\"asr\",\"path\":\"toy.tzf\","
             "\"sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"size\":%llu}]}\n",
             (unsigned long long)msz);
    write_file(manifest, json, strlen(json));
    CHECK(!tinyvoice_pack_validate(dir, &info, err, sizeof(err)));
    printf("[PASS] pack reject checksum mismatch (%s)\n", err);

    /* Path traversal. */
    snprintf(json, sizeof(json),
             "{\"format\":\"sloth-langpack\",\"format_version\":1,\"id\":\"toy-hi\",\"version\":\"1.0.0\","
             "\"license\":\"Apache-2.0\",\"kind\":\"asr\",\"files\":[{\"role\":\"asr\",\"path\":\"../toy.tzf\","
             "\"sha256\":\"%s\",\"size\":%llu}]}\n",
             mhex, (unsigned long long)msz);
    write_file(manifest, json, strlen(json));
    CHECK(!tinyvoice_pack_validate(dir, &info, err, sizeof(err)));
    printf("[PASS] pack reject path traversal (%s)\n", err);

    free(b.p);
    unlink(model_path);
    unlink(manifest);
    rmdir(dir);
}

static void test_lid_probe(void) {
    /* Minimal TLID v1 header with one language "hi". Weights omitted: probe only reads the table. */
    uint8_t buf[64];
    memset(buf, 0, sizeof(buf));
    memcpy(buf, "TLID", 4);
    buf[4] = 1;
    buf[8] = 80;          /* n_mels */
    buf[12] = 0x80; buf[13] = 0x01; /* dim 384 */
    buf[16] = 6;          /* heads */
    buf[20] = 1;          /* n_layers */
    buf[24] = 1;          /* n_langs */
    buf[28] = 16; buf[29] = 0; buf[30] = 0; buf[31] = 0; /* ffn */
    buf[32] = 2;          /* code length */
    buf[33] = 'h';
    buf[34] = 'i';
    tinyvoice_lid_info info;
    char err[80] = {0};
    CHECK(tinyvoice_lid_probe(buf, 35, &info, err, sizeof(err)));
    CHECK(info.n_langs == 1 && tinyvoice_lid_has_lang(&info, "hi"));
    printf("[PASS] tinylid header probe\n");
}


int main(void) {
    test_i4g64_accuracy();
    test_extra_kernels();
    test_fbank_and_vad();
    test_punctuate();
    test_api_null_safety();
    test_malformed_tzf_models();
    test_wav_loader();
    test_realloc_helper();
    test_sha256_and_packs();
    test_lid_probe();
    printf("ALL UNIT TESTS PASSED.\n");
    return 0;
}
