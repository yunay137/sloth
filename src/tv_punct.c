#include "tv_internal.h"
#include <ctype.h>

static int ends_with_mark(const char *s) {
    size_t n = strlen(s);
    if (n == 0) return 0;
    unsigned char c = (unsigned char)s[n - 1];
    if (c == '.' || c == '?' || c == '!' || c == ',' || c == ';' || c == ':') return 1;
    if (n >= 3) {
        const unsigned char *p = (const unsigned char *)(s + n - 3);
        /* । U+0964, ॥ U+0965, ۔ U+06D4, ؟ U+061F, ، U+060C */
        if (p[0] == 0xe0 && p[1] == 0xa5 && (p[2] == 0xa4 || p[2] == 0xa5)) return 1;
        if (p[0] == 0xdb && p[1] == 0x94) return 1;
        if (p[0] == 0xd8 && (p[1] == 0x9f || p[1] == 0x8c)) return 1;
    }
    return 0;
}

static int is_latin_lang(const char *lang) {
    if (!lang) return 1;
    return strncmp(lang, "en", 2) == 0;
}

static int uses_danda(const char *lang, const char *full_stop) {
    if (full_stop && (unsigned char)full_stop[0] == 0xe0) return 1;
    if (!lang) return 0;
    return strncmp(lang, "hi", 2) == 0 || strncmp(lang, "mr", 2) == 0 || strncmp(lang, "bn", 2) == 0 ||
           strncmp(lang, "as", 2) == 0 || strncmp(lang, "pa", 2) == 0 || strncmp(lang, "gu", 2) == 0 ||
           strncmp(lang, "or", 2) == 0 || strncmp(lang, "ne", 2) == 0;
}

static int uses_urdu_stop(const char *lang, const char *full_stop) {
    if (full_stop && (unsigned char)full_stop[0] == 0xdb) return 1;
    return lang && strncmp(lang, "ur", 2) == 0;
}

static const char *sentence_stop(const char *lang, const char *full_stop) {
    if (full_stop && full_stop[0]) return full_stop;
    if (uses_urdu_stop(lang, full_stop)) return "\xdb\x94"; /* ۔ */
    if (uses_danda(lang, full_stop)) return "\xe0\xa5\xa4"; /* । */
    return ".";
}

static int starts_with_ci(const char *s, const char *w) {
    while (*s && *w) {
        unsigned char a = (unsigned char)*s, b = (unsigned char)*w;
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b) return 0;
        s++;
        w++;
    }
    return *w == 0 && (*s == 0 || *s == ' ' || *s == '?' || *s == ',');
}

static int is_question(const char *lang, const char *text) {
    if (!text || !text[0]) return 0;
    if (is_latin_lang(lang)) {
        static const char *qw[] = {"who",  "what", "when", "where", "why",   "how",  "is",    "are", "do",
                                   "does", "did",  "can",  "could", "would", "will", "shall", NULL};
        for (int i = 0; qw[i]; i++)
            if (starts_with_ci(text, qw[i])) return 1;
    }
    /* Hindi / Marathi */
    if (strstr(text, "क्या") || strstr(text, "कौन") || strstr(text, "कब") || strstr(text, "कहाँ") ||
        strstr(text, "कहां") || strstr(text, "क्यों") || strstr(text, "कैसे") || strstr(text, "काय") || strstr(text, "कोण"))
        return 1;
    /* Bengali / Assamese */
    if (strstr(text, "কি") || strstr(text, "কে") || strstr(text, "কেন") || strstr(text, "কোথায়") || strstr(text, "কখন"))
        return 1;
    /* Tamil */
    if (strstr(text, "என்ன") || strstr(text, "யார்") || strstr(text, "எங்கே") || strstr(text, "ஏன்") ||
        strstr(text, "எப்படி"))
        return 1;
    /* Telugu */
    if (strstr(text, "ఏమి") || strstr(text, "ఎవరు") || strstr(text, "ఎక్కడ") || strstr(text, "ఎందుకు") ||
        strstr(text, "ఎలా"))
        return 1;
    /* Kannada */
    if (strstr(text, "ಏನು") || strstr(text, "ಯಾರು") || strstr(text, "ಎಲ್ಲಿ") || strstr(text, "ಏಕೆ") || strstr(text, "ಹೇಗೆ"))
        return 1;
    /* Malayalam */
    if (strstr(text, "എന്ത്") || strstr(text, "ആര്") || strstr(text, "എവിടെ") || strstr(text, "എന്തുകൊണ്ട്") ||
        strstr(text, "എങ്ങനെ"))
        return 1;
    /* Gujarati */
    if (strstr(text, "શું") || strstr(text, "કોણ") || strstr(text, "ક્યાં") || strstr(text, "કેમ") || strstr(text, "કેવી"))
        return 1;
    /* Punjabi */
    if (strstr(text, "ਕੀ") || strstr(text, "ਕੌਣ") || strstr(text, "ਕਿੱਥੇ") || strstr(text, "ਕਿਉਂ") || strstr(text, "ਕਿਵੇਂ"))
        return 1;
    /* Odia */
    if (strstr(text, "କଣ") || strstr(text, "କିଏ") || strstr(text, "କେଉଁଠି") || strstr(text, "କାହିଁକି")) return 1;
    /* Urdu */
    if (strstr(text, "کیا") || strstr(text, "کون") || strstr(text, "کہاں") || strstr(text, "کیوں") ||
        strstr(text, "کیسے"))
        return 1;
    return 0;
}

static void capitalize_latin(char *s) {
    int cap = 1;
    for (unsigned char *p = (unsigned char *)s; *p; p++) {
        if (cap && *p >= 'a' && *p <= 'z') {
            *p = (unsigned char)(*p - 'a' + 'A');
            cap = 0;
        } else if (*p == '.' || *p == '?' || *p == '!') {
            cap = 1;
        } else if ((*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z') || (*p >= '0' && *p <= '9')) {
            cap = 0;
        }
    }
}

int tv_punctuate_text(const char *lang, const char *full_stop, const char *text, char *out, size_t out_len) {
    if (!text || !out || out_len == 0) return -1;
    while (*text && isspace((unsigned char)*text)) text++;
    size_t n = strlen(text);
    while (n > 0 && isspace((unsigned char)text[n - 1])) n--;
    if (n + 8 >= out_len) return -1;
    memcpy(out, text, n);
    out[n] = 0;
    if (n == 0) return 0;
    if (is_latin_lang(lang)) capitalize_latin(out);
    if (!ends_with_mark(out)) {
        const char *mark = is_question(lang, out) ? (uses_urdu_stop(lang, full_stop) ? "\xd8\x9f" : "?")
                                                  : sentence_stop(lang, full_stop);
        size_t ml = strlen(mark);
        if (n + ml + 1 > out_len) return -1;
        memcpy(out + n, mark, ml + 1);
        n += ml;
    } else if (is_question(lang, out)) {
        /* Replace a trailing statement stop with '?' when the utterance is a question. */
        size_t L = strlen(out);
        if (L >= 1 && out[L - 1] == '.') out[L - 1] = '?';
        else if (L >= 3 && (unsigned char)out[L - 3] == 0xe0 && (unsigned char)out[L - 2] == 0xa5 &&
                 (unsigned char)out[L - 1] == 0xa4) {
            out[L - 3] = '?';
            out[L - 2] = 0;
            n = L - 2;
        }
    }
    return (int)strlen(out);
}

void tv_punctuate_words(const tinyasr_models *m, int lang, tv_word *ws, int n, int capitalize_first) {
    if (!ws || n <= 0) return;
    const tv_lang_info *li = (m && lang >= 0 && lang < m->n_langs) ? &m->langs[lang] : NULL;
    const char *code = li ? li->code : "en";
    const char *stop = li && li->full_stop ? li->full_stop : NULL;

    if (capitalize_first && ws[0].text && is_latin_lang(code)) {
        unsigned char *p = (unsigned char *)ws[0].text;
        if (*p >= 'a' && *p <= 'z') *p = (unsigned char)(*p - 'a' + 'A');
    }

    for (int i = 0; i < n - 1; i++) {
        if (!ws[i].text || !ws[i + 1].text) continue;
        if (ends_with_mark(ws[i].text)) continue;
        /* Pause commas are not inserted: lag-corrected timestamps are too jittery. */
        if (is_latin_lang(code) && ends_with_mark(ws[i].text)) {
            unsigned char *p = (unsigned char *)ws[i + 1].text;
            if (*p >= 'a' && *p <= 'z') *p = (unsigned char)(*p - 'a' + 'A');
        }
    }

    /* Join words to decide question vs statement, then punctuate the last word. */
    size_t total = 1;
    for (int i = 0; i < n; i++) total += strlen(ws[i].text ? ws[i].text : "") + 1;
    char *joined = (char *)tv_malloc(total);
    joined[0] = 0;
    for (int i = 0; i < n; i++) {
        if (i) strcat(joined, " ");
        if (ws[i].text) strcat(joined, ws[i].text);
    }
    char *out = (char *)tv_malloc(total + 8);
    tv_punctuate_text(code, stop, joined, out, total + 8);
    /* Apply trailing mark from punctuated string onto the last word if missing. */
    if (n > 0 && ws[n - 1].text && !ends_with_mark(ws[n - 1].text)) {
        const char *mark =
            is_question(code, joined) ? (uses_urdu_stop(code, stop) ? "\xd8\x9f" : "?") : sentence_stop(code, stop);
        size_t sl = strlen(ws[n - 1].text);
        size_t ml = strlen(mark);
        ws[n - 1].text = (char *)tv_xrealloc(ws[n - 1].text, sl + ml + 1);
        memcpy(ws[n - 1].text + sl, mark, ml + 1);
    } else if (n > 0 && ws[n - 1].text && is_question(code, joined)) {
        size_t sl = strlen(ws[n - 1].text);
        if (sl >= 1 && ws[n - 1].text[sl - 1] == '.') ws[n - 1].text[sl - 1] = '?';
    }
    free(joined);
    free(out);
}

int tinyvoice_punctuate(const char *lang, const char *text, char *out, size_t out_len) {
    const char *stop = NULL;
    if (lang && (strncmp(lang, "hi-Deva", 7) == 0 || strncmp(lang, "mr-Deva", 7) == 0)) stop = "\xe0\xa5\xa4";
    return tv_punctuate_text(lang, stop, text, out, out_len);
}
