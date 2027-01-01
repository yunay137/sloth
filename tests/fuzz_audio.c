/* libFuzzer target: arbitrary PCM into a loaded model must not crash.
 * Build with the Hindi or English pack available at models/. */
#include "tinyasr.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static tinyasr_models *g_model;

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    char err[256] = {0};
    g_model = tinyasr_load_file("models/hi-mr-ur.tzf", NULL, err, sizeof err);
    if (!g_model) g_model = tinyasr_load_file("models/en-es-it-pt.tzf", NULL, err, sizeof err);
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!g_model || size < 4) return 0;
    size_t n = size / sizeof(float);
    if (n > 16000) n = 16000;
    float *pcm = (float *)malloc(n * sizeof(float));
    if (!pcm) return 0;
    memcpy(pcm, data, n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        if (pcm[i] != pcm[i]) pcm[i] = 0; /* NaN */
        if (pcm[i] > 4.0f) pcm[i] = 4.0f;
        if (pcm[i] < -4.0f) pcm[i] = -4.0f;
    }
    char err[128] = {0};
    const char *lang = tinyasr_lang(g_model, 0);
    tinyasr_file *f = tinyasr_file_new(g_model, lang, 1, err, sizeof err);
    if (f) {
        tinyasr_file_push(f, pcm, n);
        tinyasr_file_finish(f);
        while (tinyasr_file_next(f) != NULL) {}
        tinyasr_file_free(f);
    }
    tinyasr_session *s = tinyasr_session_new(g_model, lang, NULL, 1, 0, err, sizeof err);
    if (s) {
        tinyvoice_session_set_second_pass(s, 0);
        tinyasr_session_push(s, pcm, n > 3200 ? 3200 : n);
        tinyasr_session_finish(s);
        tinyasr_session_free(s);
    }
    free(pcm);
    return 0;
}
