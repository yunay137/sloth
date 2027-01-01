#ifndef TV_SHA256_H
#define TV_SHA256_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t state[8];
    uint64_t bits;
    uint8_t buf[64];
    size_t nbuf;
} tv_sha256_ctx;

void tv_sha256_init(tv_sha256_ctx *c);
void tv_sha256_update(tv_sha256_ctx *c, const void *data, size_t len);
void tv_sha256_final(tv_sha256_ctx *c, uint8_t out[32]);
int tv_sha256_file(const char *path, uint8_t out[32], uint64_t *size_out);
void tv_sha256_hex(const uint8_t hash[32], char hex[65]);
int tv_sha256_hex_equal(const char *a, const char *b);

#endif
