#include "tv_internal.h"
#include <assert.h>
#include <stdio.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void test_i4g64_accuracy(void) {
    const int M = 13, N = 128, K = 256; /* K=256 => 4 groups of 64 */
    tv_linear l;
    memset(&l, 0, sizeof(l));
    l.kind = TV_W_I4;
    l.rows = N; l.cols = K; l.k_pad = K; l.group = 64; l.n_groups = K / 64;
    l.q = (uint8_t *)tv_malloc((size_t)N * (K / 2));
    l.s = (float *)tv_malloc((size_t)N * l.n_groups * sizeof(float));
    l.bias = (float *)tv_malloc((size_t)N * sizeof(float));

    float *w_ref = (float *)tv_malloc((size_t)N * K * sizeof(float));
    uint32_t seed = 12345;
    for (int r = 0; r < N; r++) {
        seed = seed * 1664525u + 1013904223u;
        l.bias[r] = ((float)((int)(seed & 255) - 128)) / 256.0f;
        for (int g = 0; g < l.n_groups; g++) {
            seed = seed * 1664525u + 1013904223u;
            float sc = 0.01f + ((float)(seed & 1023) / 1024.0f) * 0.05f;
            l.s[r * l.n_groups + g] = sc;
            for (int j = 0; j < 64; j += 2) {
                seed = seed * 1664525u + 1013904223u;
                int c0 = (int)(seed % 15) - 7;
                seed = seed * 1664525u + 1013904223u;
                int c1 = (int)(seed % 15) - 7;
                l.q[r * (K / 2) + (g * 64 + j) / 2] = (uint8_t)(((c0 + 8) & 0x0f) | (((c1 + 8) & 0x0f) << 4));
                w_ref[r * K + g * 64 + j] = (float)c0 * sc;
                w_ref[r * K + g * 64 + j + 1] = (float)c1 * sc;
            }
        }
    }

    float *x = (float *)tv_malloc((size_t)M * K * sizeof(float));
    for (int i = 0; i < M * K; i++) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = ((float)((int)(seed % 2001) - 1000)) / 500.0f;
    }

    float *y = (float *)tv_malloc((size_t)M * N * sizeof(float));
    tv_linear_apply_single_thread(&l, x, M, y);

    float max_rel = 0.0f;
    for (int i = 0; i < M; i++) {
        for (int r = 0; r < N; r++) {
            float ref = l.bias[r];
            for (int k = 0; k < K; k++) ref += w_ref[r * K + k] * x[i * K + k];
            float err = fabsf(y[i * N + r] - ref);
            float rel = err / (fabsf(ref) + 1.0f);
            if (rel > max_rel) max_rel = rel;
        }
    }
    printf("[PASS] i4g64 matmul (%s): max_rel_err=%.5f\n", tinyvoice_backend_name(), max_rel);
    assert(max_rel < 0.03f);

    /* Microbenchmark: typical Zipformer FF matmul (M=64, K=512, N=1536) */
    free(w_ref); free(x); free(y); tv_linear_free(&l);

    const int BM = 64, BK = 512, BN = 1536;
    l.kind = TV_W_I4; l.rows = BN; l.cols = BK; l.k_pad = BK; l.group = 64; l.n_groups = BK / 64;
    l.q = (uint8_t *)tv_calloc((size_t)BN * (BK / 2), 1);
    l.s = (float *)tv_calloc((size_t)BN * l.n_groups, sizeof(float));
    x = (float *)tv_calloc((size_t)BM * BK, sizeof(float));
    y = (float *)tv_calloc((size_t)BM * BN, sizeof(float));
    tv_pool *pool = tv_pool_create(1);
    int iters = 200;
    double t0 = now_sec();
    for (int it = 0; it < iters; it++) tv_linear_apply(&l, x, BM, y, pool);
    double dt = now_sec() - t0;
    double gops = (2.0 * BM * BN * BK * iters) / (dt * 1e9);
    printf("[BENCH] i4g64 1-thread (64x512x1536): %.2f ms/call (%.1f GOP/s)\n", (dt * 1000.0) / iters, gops);
    tv_pool_destroy(pool);
    free(x); free(y); tv_linear_free(&l);
}

static void test_fbank_and_vad(void) {
    tv_fbank fb;
    tv_fbank_init(&fb);
    float pcm[16000];
    for (int i = 0; i < 16000; i++) pcm[i] = 0.2f * sinf(2.0f * 3.14159265f * 440.0f * (float)i / 16000.0f);
    size_t nf = tv_fbank_num_frames(16000);
    assert(nf == 100);
    float *feats = (float *)tv_malloc(nf * TV_FBANK_BINS * sizeof(float));
    tv_fbank_frames(&fb, pcm, 16000, 0, 0, nf, feats, NULL);
    for (size_t i = 0; i < nf * TV_FBANK_BINS; i++) assert(isfinite(feats[i]));
    printf("[PASS] fbank 100 frames finite (sample[0]=%.2f, peak=%.2f)\n", feats[0], feats[50 * 80 + 18]);

    tv_vad vad;
    tv_vad_init(&vad, 0.45f, 0.25f);
    float sil[1600] = {0};
    float p_sil = tv_vad_process(&vad, sil, 1600);
    float p_tone = tv_vad_process(&vad, pcm, 1600);
    printf("[PASS] vad p_sil=%.3f p_tone=%.3f\n", p_sil, p_tone);
    assert(p_sil < p_tone);

    free(feats);
    tv_fbank_free(&fb);
}

static void test_api_null_safety(void) {
    assert(tinyasr_version() == 10u);
    assert(tinyasr_chunk_ms(NULL) == 0u);
    assert(tinyasr_lang_count(NULL) == 0u);
    assert(tinyasr_lang(NULL, 0) == NULL);
    assert(tinyasr_file_progress(NULL) == -1.0f);
    char err[128] = {0};
    assert(tinyasr_load_file("/nonexistent.tzf", NULL, err, sizeof(err)) == NULL);
    assert(strlen(err) > 0);
    printf("[PASS] API null-safety & error handling\n");
}

int main(void) {
    test_i4g64_accuracy();
    test_fbank_and_vad();
    test_api_null_safety();
    printf("ALL UNIT TESTS PASSED.\n");
    return 0;
}
