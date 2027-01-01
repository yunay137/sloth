/* Vocabulary pack, rewrite, and word-preservation checks. */
#include "tinyasr.h"
#include "tv_internal.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
#define CHECK(c, msg) \
    do { \
        if (!(c)) { \
            fprintf(stderr, "FAIL: %s\n", msg); \
            fails++; \
        } else printf("[PASS] %s\n", msg); \
    } while (0)

static void strip_words(const char *in, char *out, size_t cap) {
    size_t n = 0;
    int sp = 1;
    for (const unsigned char *p = (const unsigned char *)in; *p && n + 1 < cap; p++) {
        unsigned char c = *p;
        int keep = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80;
        if (!keep) {
            if (!sp && n + 1 < cap) {
                out[n++] = ' ';
                sp = 1;
            }
            continue;
        }
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        out[n++] = (char)c;
        sp = 0;
    }
    while (n && out[n - 1] == ' ') n--;
    out[n] = 0;
}

int main(void) {
    tinyvoice_vocab *v = tinyvoice_vocab_create();
    char err[128] = {0};
    CHECK(tinyvoice_vocab_load_file(v, "vocab/apps-tech-v1.tvocab", err, sizeof err), "versioned vocab pack loads");
    CHECK(tinyvoice_vocab_version(v) && strcmp(tinyvoice_vocab_version(v), "2027.01.01") == 0,
          "pack version is readable");
    CHECK(tinyvoice_vocab_pack_id(v) && strcmp(tinyvoice_vocab_pack_id(v), "apps-tech") == 0, "pack id is readable");

    CHECK(tinyvoice_vocab_load_file(v, "vocab/does-not-exist.tvocab", err, sizeof err) == 0,
          "missing pack fails cleanly");

    tv_word ws[3];
    memset(ws, 0, sizeof ws);
    ws[0].text = strdup("chat");
    ws[1].text = strdup("gpt.");
    int n = tv_vocab_rewrite_words(v, "en", ws, 2);
    CHECK(n == 1 && ws[0].text && strcmp(ws[0].text, "ChatGPT") == 0, "chat gpt. rewrites to ChatGPT");
    free(ws[0].text);

    /* Rewrite changes spelling/casing of a matched phrase only. */
    tv_word keep[2];
    memset(keep, 0, sizeof keep);
    keep[0].text = strdup("please");
    keep[1].text = strdup("wait");
    n = tv_vocab_rewrite_words(v, "en", keep, 2);
    CHECK(n == 2 && strcmp(keep[0].text, "please") == 0 && strcmp(keep[1].text, "wait") == 0,
          "rewrite leaves unmatched words unchanged");
    free(keep[0].text);
    free(keep[1].text);

    char punct[128], a[128], b[128];
    tinyvoice_punctuate("en", "open github", punct, sizeof punct);
    strip_words("open github", a, sizeof a);
    strip_words(punct, b, sizeof b);
    CHECK(strcmp(a, b) == 0, "punctuation does not alter recognised words");

    CHECK(tinyvoice_vocab_add(v, "en", "my product", "MyProduct", 2.5f), "user dictionary accepts a phrase");

    CHECK(tinyvoice_vocab_add_contact(v, "Priya Sharma"), "contact name is accepted");
    tv_word cw[2];
    memset(cw, 0, sizeof cw);
    cw[0].text = strdup("priya");
    cw[1].text = strdup("called");
    n = tv_vocab_rewrite_words(v, "en", cw, 2);
    CHECK(n == 2 && strcmp(cw[0].text, "Priya") == 0 && strcmp(cw[1].text, "called") == 0,
          "contact rewrite capitalises the name and leaves other words");
    free(cw[0].text);
    free(cw[1].text);

    tv_word full[2];
    memset(full, 0, sizeof full);
    full[0].text = strdup("priya");
    full[1].text = strdup("sharma");
    n = tv_vocab_rewrite_words(v, "en", full, 2);
    CHECK(n == 1 && full[0].text && strcmp(full[0].text, "Priya Sharma") == 0,
          "multi-word contact rewrite keeps Priya Sharma");
    free(full[0].text);
    tinyvoice_vocab_clear_contacts(v);
    tv_word cw2[1];
    memset(cw2, 0, sizeof cw2);
    cw2[0].text = strdup("priya");
    n = tv_vocab_rewrite_words(v, "en", cw2, 1);
    CHECK(n == 1 && strcmp(cw2[0].text, "priya") == 0, "clearing contacts removes the boost rewrite");
    free(cw2[0].text);

    if (tinyvoice_vocab_load_file(v, "vocab/names-v1.tvocab", err, sizeof err)) {
        CHECK(tinyvoice_vocab_pack_id(v) && strcmp(tinyvoice_vocab_pack_id(v), "names") == 0, "names pack id");
        tv_word nw[2];
        memset(nw, 0, sizeof nw);
        nw[0].text = strdup("call");
        nw[1].text = strdup("aarav");
        n = tv_vocab_rewrite_words(v, "en", nw, 2);
        CHECK(n == 2 && strcmp(nw[1].text, "Aarav") == 0, "mid-sentence Latin name is capitalised");
        free(nw[0].text);
        free(nw[1].text);
        tv_word hw[1];
        memset(hw, 0, sizeof hw);
        hw[0].text = strdup("aarav");
        n = tv_vocab_rewrite_words(v, "hi-Deva", hw, 1);
        CHECK(n == 1 && hw[0].text && strcmp(hw[0].text, "आरव") == 0, "Hindi rewrite uses the native-script name");
        free(hw[0].text);
    } else {
        CHECK(0, "names pack loads");
    }

    tinyvoice_vocab_free(v);
    if (fails) {
        fprintf(stderr, "%d vocab checks failed\n", fails);
        return 1;
    }
    printf("ALL VOCAB TESTS PASSED.\n");
    return 0;
}
