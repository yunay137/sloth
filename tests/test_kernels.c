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

    /* Also test M=1, M=2, M=3, M=4, M=7 exactness */
    int test_ms[] = {1, 2, 3, 4, 7};
    for (size_t mi = 0; mi < sizeof(test_ms)/sizeof(test_ms[0]); mi++) {
        int tm = test_ms[mi];
        tv_linear_apply_single_thread(&l, x, tm, y);
        float mr = 0.0f;
        for (int i = 0; i < tm; i++) {
            for (int r = 0; r < N; r++) {
                float ref = l.bias[r];
                for (int k = 0; k < K; k++) ref += w_ref[r * K + k] * x[i * K + k];
                float rel = fabsf(y[i * N + r] - ref) / (fabsf(ref) + 1.0f);
                if (rel > mr) mr = rel;
            }
        }
        assert(mr < 0.03f);
    }
    printf("[PASS] i4g64 edge shapes (M=1,2,3,4,7)\n");

    free(w_ref); free(x); free(y); tv_linear_free(&l);

    /* Microbenchmarks across realistic Zipformer streaming & decoder shapes */
    tv_pool *pool = tv_pool_create(1);
    struct { int m, k, n, iters; const char *name; } shapes[] = {
        { 1,  512,  500, 1000, "joiner M=1 (1x512x500)" },
        { 8,  512, 1536,  400, "chunk  M=8 (8x512x1536)" },
        { 16, 512, 1536,  300, "chunk  M=16 (16x512x1536)" },
        { 64, 512, 1536,  200, "full   M=64 (64x512x1536)" },
    };
    for (size_t si = 0; si < sizeof(shapes)/sizeof(shapes[0]); si++) {
        int BM = shapes[si].m, BK = shapes[si].k, BN = shapes[si].n, iters = shapes[si].iters;
        l.kind = TV_W_I4; l.rows = BN; l.cols = BK; l.k_pad = BK; l.group = 64; l.n_groups = BK / 64;
        l.q = (uint8_t *)tv_calloc((size_t)BN * (BK / 2), 1);
        l.s = (float *)tv_calloc((size_t)BN * l.n_groups, sizeof(float));
        x = (float *)tv_calloc((size_t)BM * BK, sizeof(float));
        y = (float *)tv_calloc((size_t)BM * BN, sizeof(float));
        for (int i = 0; i < BN * (BK / 2); i++) l.q[i] = (uint8_t)(i * 37 + 0x55);
        for (int i = 0; i < BN * l.n_groups; i++) l.s[i] = 0.02f;
        for (int i = 0; i < BM * BK; i++) x[i] = ((float)((i % 19) - 9)) * 0.1f;
        tv_linear_apply(&l, x, BM, y, pool); /* warmup */
        double t0 = now_sec();
        for (int it = 0; it < iters; it++) tv_linear_apply(&l, x, BM, y, pool);
        double dt = now_sec() - t0;
        double gops = (2.0 * BM * BN * BK * iters) / (dt * 1e9);
        printf("[BENCH] i4g64 %-26s: %.3f ms/call (%.1f GOP/s)\n", shapes[si].name, (dt * 1000.0) / iters, gops);
        free(x); free(y); tv_linear_free(&l);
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
    assert(max_err < 1e-4f);
    double t0 = now_sec();
    for (int it = 0; it < 2000; it++) tv_gemm_attn_wv(w, T, TK, v, VD, VD, 0, out);
    double dt_wv = (now_sec() - t0) * 1000.0 / 2000.0;
    printf("[PASS/BENCH] tv_gemm_attn_wv (16x80x64)   : %.4f ms/call (err=%.2e)\n", dt_wv, max_err);
    free(w); free(v); free(out); free(ref);

    float *act = (float *)tv_malloc((size_t)N_ACT * sizeof(float));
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
    assert(fabsf(sm_sum - 1.0f) < 1e-4f);
    t0 = now_sec();
    for (int it = 0; it < 20000; it++) { sm[0] = 0.2f; tv_softmax_inplace(sm, 128); }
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
    assert(th_err < 1e-4f);
    float zbuf[128], gout[64];
    for (int i = 0; i < 128; i++) zbuf[i] = ((float)(i % 29) - 14.0f) * 0.25f;
    tv_sigmoid_mul_inplace(zbuf, 64, gout);
    float sg_err = 0.0f;
    for (int i = 0; i < 64; i++) {
        float r = zbuf[i] * tv_sigmoid(zbuf[64 + i]);
        float e = fabsf(gout[i] - r);
        if (e > sg_err) sg_err = e;
    }
    assert(sg_err < 1e-4f);
    printf("[PASS] tv_tanh_inplace (err=%.2e) & tv_sigmoid_mul_inplace (err=%.2e)\n", th_err, sg_err);
    free(act);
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

static void test_punctuate(void) {
    char out[256];
    int n = tinyvoice_punctuate("en", "ask not what your country can do for you", out, sizeof out);
    assert(n > 0);
    assert(out[0] == 'A');
    assert(out[strlen(out) - 1] == '.');
    n = tinyvoice_punctuate("en", "what time is it", out, sizeof out);
    assert(n > 0 && out[strlen(out) - 1] == '?');
    n = tinyvoice_punctuate("hi-Deva", "आप कैसे हैं", out, sizeof out);
    assert(n > 0);
    assert(strstr(out, "?") || strstr(out, "\xe0\xa5\xa4"));
    n = tinyvoice_punctuate("bn", "আপনি কেমন আছেন", out, sizeof out);
    assert(n > 0);
    n = tinyvoice_punctuate("ur", "آپ کیسے ہیں", out, sizeof out);
    assert(n > 0);
    printf("[PASS] punctuation / casing / Indic danda helpers\n");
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
    test_extra_kernels();
    test_fbank_and_vad();
    test_punctuate();
    test_api_null_safety();
    printf("ALL UNIT TESTS PASSED.\n");
    return 0;
}
