/* libFuzzer target: model loading must reject corrupt buffers without crashing. */
#include "tinyasr.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    char err[256];
    tinyasr_models *m = tinyasr_load(data, size, NULL, 0, err, sizeof err);
    if (m) {
        (void)tinyasr_lang_count(m);
        (void)tinyasr_chunk_ms(m);
        tinyasr_free(m);
    }
    if (size > 8) {
        m = tinyasr_load(data, size / 2, NULL, 0, err, sizeof err);
        if (m) tinyasr_free(m);
    }
    return 0;
}
