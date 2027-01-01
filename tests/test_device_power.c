#include "tinyasr.h"
#include "tv_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Always-on checks: assert() disappears under NDEBUG and would skip these tests. */
#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
            exit(1); \
        } \
    } while (0)

static void test_cpu_detection(void) {
    tinyvoice_cpu_info info;
    memset(&info, 0xaa, sizeof(info));
    tinyvoice_detect_cpu(&info);

    CHECK(info.cpu_cores >= 1);
    CHECK(info.big_cores >= 1 && info.big_cores <= info.cpu_cores);
    CHECK(info.recommended_threads >= 1 && info.recommended_threads <= 4);
    CHECK(info.recommended_beam >= 1 && info.recommended_beam <= 4);
    CHECK(info.recommended_tier >= TV_TIER_ULTRA_LOW && info.recommended_tier <= TV_TIER_HIGH);
    CHECK(info.arch[0] != '\0');
    CHECK(tinyvoice_backend_name() != NULL);

    /* Second call should return identical cached info */
    tinyvoice_cpu_info info2;
    tinyvoice_detect_cpu(&info2);
    CHECK(memcmp(&info, &info2, sizeof(info)) == 0);

    printf("[PASS] test_cpu_detection (arch=%s backend=%s cores=%u big=%u khz=%u simd=0x%x tier=%d threads=%u)\n",
           info.arch, tinyvoice_backend_name(), info.cpu_cores, info.big_cores, info.max_khz, info.simd_flags,
           info.recommended_tier, info.recommended_threads);
}

typedef struct {
    float *arr;
} pool_test_ctx;

static void pool_square_task(void *ctx, size_t i) {
    pool_test_ctx *c = (pool_test_ctx *)ctx;
    c->arr[i] = (float)(i * i);
}

static void test_pool_power_modes(void) {
    tv_pool *p = tv_pool_create(4);
    CHECK(p != NULL);
    CHECK(tv_pool_get_power_mode(p) == TV_POWER_BALANCED);

    const size_t N = 512;
    float *ref = (float *)calloc(N, sizeof(float));
    float *out = (float *)calloc(N, sizeof(float));
    CHECK(ref && out);
    for (size_t i = 0; i < N; i++) ref[i] = (float)(i * i);

    int modes[3] = {TV_POWER_PERFORMANCE, TV_POWER_BALANCED, TV_POWER_BATTERY_SAVER};
    for (int mi = 0; mi < 3; mi++) {
        tv_pool_set_power_mode(p, modes[mi]);
        CHECK(tv_pool_get_power_mode(p) == modes[mi]);
        memset(out, 0, N * sizeof(float));
        pool_test_ctx ctx = {out};
        tv_pool_run(p, N, 1000000, pool_square_task, &ctx);
        for (size_t i = 0; i < N; i++) {
            CHECK(fabsf(out[i] - ref[i]) < 1e-5f);
        }
    }

    /* Clamping out-of-range power modes */
    tv_pool_set_power_mode(p, -99);
    CHECK(tv_pool_get_power_mode(p) == TV_POWER_PERFORMANCE);
    tv_pool_set_power_mode(p, 99);
    CHECK(tv_pool_get_power_mode(p) == TV_POWER_BATTERY_SAVER);

    free(ref);
    free(out);
    tv_pool_destroy(p);
    printf("[PASS] test_pool_power_modes\n");
}

static void test_vad_quiet_and_aggressiveness(void) {
    float sil[320];
    float quiet_voice[320];
    float loud_voice[320];
    for (int i = 0; i < 320; i++) {
        sil[i] = 0.00005f * sinf((float)i * 0.2f);
        /* Quiet real voice (~0.0025 peak, typical budget phone mic / soft speaker) */
        quiet_voice[i] = 0.0025f * sinf((float)i * 0.08f);
        loud_voice[i] = 0.08f * sinf((float)i * 0.1f);
    }

    /* Sensitive mode (0) and balanced mode (1) must detect quiet speech */
    for (int agg = 0; agg <= 1; agg++) {
        tv_vad v;
        tv_vad_init(&v, 0.45f, 0.25f);
        tv_vad_set_aggressiveness(&v, agg);
        for (int f = 0; f < 10; f++) tv_vad_process(&v, sil, 320);
        CHECK(v.in_speech == 0);
        for (int f = 0; f < 8; f++) tv_vad_process(&v, quiet_voice, 320);
        CHECK(v.in_speech == 1);
    }

    /* Aggressive mode (2) rejects silence quickly (shorter hangover) and detects normal voice */
    tv_vad va;
    tv_vad_init(&va, 0.45f, 0.25f);
    tv_vad_set_aggressiveness(&va, 2);
    for (int f = 0; f < 10; f++) tv_vad_process(&va, sil, 320);
    CHECK(va.in_speech == 0);
    for (int f = 0; f < 5; f++) tv_vad_process(&va, loud_voice, 320);
    CHECK(va.in_speech == 1);
    for (int f = 0; f < 10; f++) tv_vad_process(&va, sil, 320);
    CHECK(va.in_speech == 0);

    printf("[PASS] test_vad_quiet_and_aggressiveness\n");
}

static void assert_itn(const char *lang, const char *in, const char *expected) {
    char buf[512];
    int n = tinyvoice_itn(lang, in, buf, sizeof(buf));
    CHECK(n >= 0);
    if (strcmp(buf, expected) != 0) {
        fprintf(stderr, "ITN mismatch for \"%s\": got \"%s\", expected \"%s\"\n", in, buf, expected);
        CHECK(0);
    }
}

static void test_itn_formatting(void) {
    /* Indian & USD currency */
    assert_itn("en", "pay five hundred rupees today", "pay ₹500 today");
    assert_itn("en", "rupees twenty five", "₹25");
    assert_itn("en", "costs twenty dollars", "costs $20");
    /* Indian lakh / crore grouping */
    assert_itn("en", "five lakh twenty thousand rupees", "₹5,20,000");
    assert_itn("en", "two crore", "2,00,00,000");
    /* Percentages & decimals */
    assert_itn("en", "twenty five percent off", "25% off");
    assert_itn("en", "version two point five", "version 2.5");
    /* Times */
    assert_itn("en", "meet at six thirty pm", "meet at 6:30 PM");
    assert_itn("en", "wake up at nine am", "wake up at 9 AM");
    /* Spoken punctuation & formatting commands */
    assert_itn("en", "hello world full stop new line how are you question mark", "hello world.\nhow are you?");
    assert_itn("en", "first paragraph new paragraph second", "first paragraph\n\nsecond");
    /* Prose preservation: ordinary small numbers should remain words */
    assert_itn("en", "one day two friends went home", "one day two friends went home");
    /* Null / empty safety */
    char small[4];
    CHECK(tinyvoice_itn("en", "", small, sizeof(small)) == 0);
    CHECK(tinyvoice_itn("en", NULL, small, sizeof(small)) == -1);
    CHECK(tinyvoice_itn("en", "hello", NULL, 0) == -1);

    printf("[PASS] test_itn_formatting\n");
}

int main(void) {
    test_cpu_detection();
    test_pool_power_modes();
    test_vad_quiet_and_aggressiveness();
    test_itn_formatting();
    printf("ALL DEVICE & POWER TESTS PASSED!\n");
    return 0;
}
