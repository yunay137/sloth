#include "tv_internal.h"
#include <ctype.h>

/* Lightweight, deterministic on-device Inverse Text Normalization (ITN).
 * Converts spoken Indian & international numbers/currency/time/percent and
 * dictation formatting commands without altering ordinary prose words. */

typedef struct {
    const char *word;
    long long val;
    int is_scale; /* 1 for hundred/thousand/lakh/crore/million */
} num_word;

static const num_word NUM_WORDS[] = {
    {"zero", 0, 0},
    {"oh", 0, 0},
    {"one", 1, 0},
    {"two", 2, 0},
    {"three", 3, 0},
    {"four", 4, 0},
    {"five", 5, 0},
    {"six", 6, 0},
    {"seven", 7, 0},
    {"eight", 8, 0},
    {"nine", 9, 0},
    {"ten", 10, 0},
    {"eleven", 11, 0},
    {"twelve", 12, 0},
    {"thirteen", 13, 0},
    {"fourteen", 14, 0},
    {"fifteen", 15, 0},
    {"sixteen", 16, 0},
    {"seventeen", 17, 0},
    {"eighteen", 18, 0},
    {"nineteen", 19, 0},
    {"twenty", 20, 0},
    {"thirty", 30, 0},
    {"forty", 40, 0},
    {"fifty", 50, 0},
    {"sixty", 60, 0},
    {"seventy", 70, 0},
    {"eighty", 80, 0},
    {"ninety", 90, 0},
    {"hundred", 100, 1},
    {"thousand", 1000, 1},
    {"lakh", 100000, 1},
    {"lakhs", 100000, 1},
    {"lac", 100000, 1},
    {"lacs", 100000, 1},
    {"crore", 10000000, 1},
    {"crores", 10000000, 1},
    {"million", 1000000, 1},
    {"millions", 1000000, 1},
};

static void to_lower_strip(const char *src, char *dst, size_t cap, char *trail_punct) {
    size_t n = strlen(src);
    if (trail_punct) *trail_punct = 0;
    if (n > 0 && (src[n - 1] == '.' || src[n - 1] == ',' || src[n - 1] == '?' || src[n - 1] == '!')) {
        if (trail_punct) *trail_punct = src[n - 1];
        n--;
    }
    size_t j = 0;
    for (size_t i = 0; i < n && j + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        dst[j++] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : (char)c;
    }
    dst[j] = 0;
}

static const num_word *lookup_num(const char *w) {
    size_t n = sizeof(NUM_WORDS) / sizeof(NUM_WORDS[0]);
    for (size_t i = 0; i < n; i++) {
        if (strcmp(w, NUM_WORDS[i].word) == 0) return &NUM_WORDS[i];
    }
    return NULL;
}

/* Format integer with Indian grouping (e.g. 5,20,000) when >= 1,00,000 or Indian scale used,
 * else standard grouping (e.g. 3,500) when >= 1000 and use_commas != 0. */
static void format_int_grouped(long long val, int indian_group, int use_commas, char *buf, size_t cap) {
    char raw[32];
    snprintf(raw, sizeof(raw), "%lld", val);
    size_t len = strlen(raw);
    if (!use_commas || len <= 3 || val < 0) {
        snprintf(buf, cap, "%s", raw);
        return;
    }
    char rev[48];
    size_t r = 0;
    size_t digits = 0;
    for (size_t i = len; i > 0; i--) {
        if (digits == 3 ||
            (digits > 3 && ((indian_group && (digits - 3) % 2 == 0) || (!indian_group && digits % 3 == 0)))) {
            if (r + 1 < sizeof(rev)) rev[r++] = ',';
        }
        if (r + 1 < sizeof(rev)) rev[r++] = raw[i - 1];
        digits++;
    }
    size_t o = 0;
    while (r > 0 && o + 1 < cap) buf[o++] = rev[--r];
    buf[o] = 0;
}

/* Parse spoken integer span starting at tok[pos].
 * Returns number of tokens consumed, or 0 if not a valid number phrase. */
static int parse_number_span(char **low, int n, int pos, long long *out_val, int *out_indian_scale,
                             int *out_has_scale) {
    long long total = 0;
    long long cur = 0;
    int consumed = 0;
    int has_scale = 0;
    int indian_scale = 0;

    for (int i = pos; i < n; i++) {
        if (consumed > 0 && strcmp(low[i], "and") == 0 && i + 1 < n && lookup_num(low[i + 1])) {
            consumed++;
            continue;
        }
        const num_word *nw = lookup_num(low[i]);
        if (!nw) break;
        if (consumed == 0 && strcmp(nw->word, "oh") == 0) break; /* "oh" only valid mid-number */
        if (nw->is_scale) {
            if (cur == 0 && consumed == 0) break; /* standalone "lakh" without leading count */
            if (cur == 0) cur = 1;
            has_scale = 1;
            if (nw->val == 100000 || nw->val == 10000000) indian_scale = 1;
            if (nw->val == 100) {
                cur *= 100;
            } else {
                total += cur * nw->val;
                cur = 0;
            }
        } else {
            /* Prevent merging unrelated adjacent non-scale numbers like "six thirty" or "twenty thirty". */
            if (consumed > 0 && cur > 0) {
                long long rem = cur % 100;
                if (rem > 0 && rem < 20) break;
                if (rem >= 20 && (rem % 10 != 0 || nw->val >= 10)) break;
            }
            cur += nw->val;
        }
        consumed++;
    }
    if (consumed == 0) return 0;
    *out_val = total + cur;
    *out_indian_scale = indian_scale;
    *out_has_scale = has_scale;
    return consumed;
}

static int append_str(char *out, size_t *pos, size_t cap, const char *s) {
    size_t sl = strlen(s);
    if (*pos + sl + 1 > cap) return 0;
    memcpy(out + *pos, s, sl);
    *pos += sl;
    out[*pos] = 0;
    return 1;
}

static void trim_trailing_space(char *out, size_t *pos) {
    while (*pos > 0 && out[*pos - 1] == ' ') {
        (*pos)--;
        out[*pos] = 0;
    }
}

int tinyvoice_itn(const char *lang, const char *text, char *out, size_t out_len) {
    (void)lang;
    if (!text || !out || out_len == 0) return -1;
    out[0] = 0;

    size_t tlen = strlen(text);
    if (tlen == 0) return 0;

    /* Tokenize on ASCII spaces while preserving original spelling. */
    char *copy = (char *)tv_malloc(tlen + 1);
    if (!copy) return -1;
    memcpy(copy, text, tlen + 1);

    int cap_tok = 64, n = 0;
    char **orig = (char **)tv_malloc((size_t)cap_tok * sizeof(char *));
    char **low = (char **)tv_malloc((size_t)cap_tok * sizeof(char *));
    char *punct = (char *)tv_malloc((size_t)cap_tok);
    if (!orig || !low || !punct) {
        free(copy);
        free(orig);
        free(low);
        free(punct);
        return -1;
    }

    char *p = copy;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        if (!*p) break;
        char *start = p;
        while (*p && *p != ' ' && *p != '\t') p++;
        if (*p) *p++ = 0;
        if (n >= cap_tok) {
            cap_tok *= 2;
            if (!tv_realloc((void **)&orig, (size_t)cap_tok * sizeof(char *)) ||
                !tv_realloc((void **)&low, (size_t)cap_tok * sizeof(char *)) ||
                !tv_realloc((void **)&punct, (size_t)cap_tok)) {
                break;
            }
        }
        orig[n] = start;
        char buf[128];
        to_lower_strip(start, buf, sizeof(buf), &punct[n]);
        low[n] = strdup(buf);
        if (!low[n]) break;
        n++;
    }

    size_t opos = 0;
    int need_space = 0;

    for (int i = 0; i < n;) {
        /* 1. Spoken formatting / punctuation commands (English + Hindi). */
        if (i + 1 < n && strcmp(low[i], "new") == 0 && strcmp(low[i + 1], "paragraph") == 0) {
            trim_trailing_space(out, &opos);
            if (!append_str(out, &opos, out_len, "\n\n")) goto fail;
            need_space = 0;
            i += 2;
            continue;
        }
        if ((i + 1 < n && strcmp(low[i], "new") == 0 && strcmp(low[i + 1], "line") == 0) ||
            (i + 1 < n && strcmp(orig[i], "\xe0\xa4\xa8\xe0\xa4\x88") == 0 &&
             strcmp(orig[i + 1], "\xe0\xa4\xb2\xe0\xa4\xbe\xe0\xa4\x87\xe0\xa4\xa8") == 0)) {
            trim_trailing_space(out, &opos);
            if (!append_str(out, &opos, out_len, "\n")) goto fail;
            need_space = 0;
            i += 2;
            continue;
        }
        if (i + 1 < n && strcmp(low[i], "full") == 0 && strcmp(low[i + 1], "stop") == 0) {
            trim_trailing_space(out, &opos);
            if (!append_str(out, &opos, out_len, ".")) goto fail;
            need_space = 1;
            i += 2;
            continue;
        }
        if (i + 1 < n && strcmp(orig[i], "\xe0\xa4\xaa\xe0\xa5\x82\xe0\xa4\xb0\xe0\xa5\x8d\xe0\xa4\xa3") == 0 &&
            strcmp(orig[i + 1], "\xe0\xa4\xb5\xe0\xa4\xbf\xe0\xa4\xb0\xe0\xa4\xbe\xe0\xa4\xae") == 0) {
            trim_trailing_space(out, &opos);
            if (!append_str(out, &opos, out_len, "\xe0\xa5\xa4")) goto fail;
            need_space = 1;
            i += 2;
            continue;
        }
        if (i + 1 < n && strcmp(low[i], "question") == 0 && strcmp(low[i + 1], "mark") == 0) {
            trim_trailing_space(out, &opos);
            if (!append_str(out, &opos, out_len, "?")) goto fail;
            need_space = 1;
            i += 2;
            continue;
        }

        /* 2. Prefix currency: "rupees five hundred" / "dollars twenty" */
        if ((strcmp(low[i], "rupees") == 0 || strcmp(low[i], "rupee") == 0 || strcmp(low[i], "rs") == 0 ||
             strcmp(low[i], "dollars") == 0 || strcmp(low[i], "dollar") == 0) &&
            i + 1 < n) {
            long long val = 0;
            int ind = 0, hs = 0;
            int k = parse_number_span(low, n, i + 1, &val, &ind, &hs);
            if (k > 0) {
                const char *sym = (low[i][0] == 'd') ? "$" : "\xe2\x82\xb9";
                char numbuf[48], combined[64];
                format_int_grouped(val, ind || sym[0] != '$', val >= 1000, numbuf, sizeof(numbuf));
                char tp = punct[i + k];
                if (tp) snprintf(combined, sizeof(combined), "%s%s%c", sym, numbuf, tp);
                else snprintf(combined, sizeof(combined), "%s%s", sym, numbuf);
                if (need_space && !append_str(out, &opos, out_len, " ")) goto fail;
                if (!append_str(out, &opos, out_len, combined)) goto fail;
                need_space = 1;
                i += 1 + k;
                continue;
            }
        }

        /* 3. Number-led expressions: currency suffix, percent, decimal, time, or large scaled number */
        {
            long long val = 0;
            int ind = 0, hs = 0;
            int k = parse_number_span(low, n, i, &val, &ind, &hs);
            if (k > 0) {
                int next = i + k;
                /* 3a. Decimal: "<num> point <digits>" e.g. "two point five", "ninety eight point six" */
                if (next + 1 < n && strcmp(low[next], "point") == 0 && lookup_num(low[next + 1])) {
                    char frac[32];
                    int fl = 0;
                    int j = next + 1;
                    while (j < n && fl < 12) {
                        const num_word *dn = lookup_num(low[j]);
                        if (!dn || dn->is_scale || dn->val >= 10) break;
                        frac[fl++] = (char)('0' + dn->val);
                        j++;
                    }
                    if (fl > 0) {
                        frac[fl] = 0;
                        char combined[64];
                        char tp = punct[j - 1];
                        if (tp) snprintf(combined, sizeof(combined), "%lld.%s%c", val, frac, tp);
                        else snprintf(combined, sizeof(combined), "%lld.%s", val, frac);
                        if (need_space && !append_str(out, &opos, out_len, " ")) goto fail;
                        if (!append_str(out, &opos, out_len, combined)) goto fail;
                        need_space = 1;
                        i = j;
                        continue;
                    }
                }
                /* 3b. Time: "<hour> <min> am/pm" or "<hour> am/pm" */
                if (val >= 1 && val <= 12) {
                    if (next < n && (strcmp(low[next], "am") == 0 || strcmp(low[next], "pm") == 0)) {
                        const char *ap = (low[next][0] == 'a') ? "AM" : "PM";
                        char combined[32];
                        char tp = punct[next];
                        if (tp) snprintf(combined, sizeof(combined), "%lld %s%c", val, ap, tp);
                        else snprintf(combined, sizeof(combined), "%lld %s", val, ap);
                        if (need_space && !append_str(out, &opos, out_len, " ")) goto fail;
                        if (!append_str(out, &opos, out_len, combined)) goto fail;
                        need_space = 1;
                        i = next + 1;
                        continue;
                    }
                    long long mins = 0;
                    int mind = 0, mhs = 0;
                    int km = (next < n) ? parse_number_span(low, n, next, &mins, &mind, &mhs) : 0;
                    if (km > 0 && mins >= 0 && mins < 60 && next + km < n &&
                        (strcmp(low[next + km], "am") == 0 || strcmp(low[next + km], "pm") == 0)) {
                        const char *ap = (low[next + km][0] == 'a') ? "AM" : "PM";
                        char combined[32];
                        char tp = punct[next + km];
                        if (tp) snprintf(combined, sizeof(combined), "%lld:%02lld %s%c", val, mins, ap, tp);
                        else snprintf(combined, sizeof(combined), "%lld:%02lld %s", val, mins, ap);
                        if (need_space && !append_str(out, &opos, out_len, " ")) goto fail;
                        if (!append_str(out, &opos, out_len, combined)) goto fail;
                        need_space = 1;
                        i = next + km + 1;
                        continue;
                    }
                }
                /* 3c. Suffix currency: "five hundred rupees" / "twenty dollars" */
                if (next < n && (strcmp(low[next], "rupees") == 0 || strcmp(low[next], "rupee") == 0 ||
                                 strcmp(low[next], "dollars") == 0 || strcmp(low[next], "dollar") == 0)) {
                    const char *sym = (low[next][0] == 'd') ? "$" : "\xe2\x82\xb9";
                    char numbuf[48], combined[64];
                    format_int_grouped(val, ind || sym[0] != '$', val >= 1000, numbuf, sizeof(numbuf));
                    char tp = punct[next];
                    if (tp) snprintf(combined, sizeof(combined), "%s%s%c", sym, numbuf, tp);
                    else snprintf(combined, sizeof(combined), "%s%s", sym, numbuf);
                    if (need_space && !append_str(out, &opos, out_len, " ")) goto fail;
                    if (!append_str(out, &opos, out_len, combined)) goto fail;
                    need_space = 1;
                    i = next + 1;
                    continue;
                }
                /* 3d. Percentage: "ten percent" / "twenty five per cent" */
                if (next < n && (strcmp(low[next], "percent") == 0 || (next + 1 < n && strcmp(low[next], "per") == 0 &&
                                                                       strcmp(low[next + 1], "cent") == 0))) {
                    int skip = (strcmp(low[next], "percent") == 0) ? 1 : 2;
                    char combined[48];
                    char tp = punct[next + skip - 1];
                    if (tp) snprintf(combined, sizeof(combined), "%lld%%%c", val, tp);
                    else snprintf(combined, sizeof(combined), "%lld%%", val);
                    if (need_space && !append_str(out, &opos, out_len, " ")) goto fail;
                    if (!append_str(out, &opos, out_len, combined)) goto fail;
                    need_space = 1;
                    i = next + skip;
                    continue;
                }
                /* 3e. Scaled numbers >= 100 (e.g. "five lakh twenty thousand", "three thousand five hundred").
                 * Ordinary small prose numbers like "one day" or "two friends" are intentionally preserved. */
                if (hs && val >= 100) {
                    char numbuf[48], combined[64];
                    format_int_grouped(val, ind, val >= 1000, numbuf, sizeof(numbuf));
                    char tp = punct[i + k - 1];
                    if (tp) snprintf(combined, sizeof(combined), "%s%c", numbuf, tp);
                    else snprintf(combined, sizeof(combined), "%s", numbuf);
                    if (need_space && !append_str(out, &opos, out_len, " ")) goto fail;
                    if (!append_str(out, &opos, out_len, combined)) goto fail;
                    need_space = 1;
                    i += k;
                    continue;
                }
            }
        }

        /* 4. Default: pass original token through untouched. */
        if (need_space && !append_str(out, &opos, out_len, " ")) goto fail;
        if (!append_str(out, &opos, out_len, orig[i])) goto fail;
        need_space = 1;
        i++;
    }

    for (int i = 0; i < n; i++) free(low[i]);
    free(copy);
    free(orig);
    free(low);
    free(punct);
    return (int)opos;

fail:
    for (int i = 0; i < n; i++) free(low[i]);
    free(copy);
    free(orig);
    free(low);
    free(punct);
    return -1;
}
