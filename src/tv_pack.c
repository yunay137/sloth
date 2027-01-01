#include "tv_internal.h"
#include "tv_sha256.h"

#include <ctype.h>
#include <dirent.h>
#include <sys/stat.h>

#define TV_PACK_JSON_MAX (64u * 1024u)
#define TV_PACK_MAX_FILES 8
#define TV_PACK_MAX_LANGS 32

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jval {
    jtype t;
    char *s;
    double n;
    struct jval **items;
    char **keys;
    int nitems;
} jval;

typedef struct {
    const char *p;
    const char *end;
    int depth;
} jparse;

static void jfree(jval *v) {
    if (!v) return;
    free(v->s);
    for (int i = 0; i < v->nitems; i++) {
        if (v->keys) free(v->keys[i]);
        jfree(v->items[i]);
        free(v->items[i]);
    }
    free(v->items);
    free(v->keys);
    memset(v, 0, sizeof(*v));
}

static void jskip(jparse *j) {
    while (j->p < j->end && isspace((unsigned char)*j->p)) j->p++;
}

static int jparse_value(jparse *j, jval *out);

static int jparse_string(jparse *j, char **out) {
    if (j->p >= j->end || *j->p != '"') return 0;
    j->p++;
    size_t cap = 32, n = 0;
    char *s = (char *)tv_malloc(cap);
    while (j->p < j->end) {
        unsigned char c = (unsigned char)*j->p++;
        if (c == '"') {
            s[n] = '\0';
            *out = s;
            return 1;
        }
        if (c == '\\') {
            if (j->p >= j->end) break;
            char e = *j->p++;
            if (e == '"' || e == '\\' || e == '/') c = (unsigned char)e;
            else if (e == 'n') c = '\n';
            else if (e == 't') c = '\t';
            else if (e == 'r') c = '\r';
            else {
                free(s);
                return 0;
            }
        } else if (c < 0x20) {
            free(s);
            return 0;
        }
        if (n + 1 >= cap) {
            cap *= 2;
            if (!tv_realloc((void **)&s, cap)) {
                free(s);
                return 0;
            }
        }
        s[n++] = (char)c;
    }
    free(s);
    return 0;
}

static int jparse_value(jparse *j, jval *out) {
    memset(out, 0, sizeof(*out));
    jskip(j);
    if (j->p >= j->end || j->depth > 8) return 0;
    char c = *j->p;
    if (c == '"') {
        out->t = J_STR;
        return jparse_string(j, &out->s);
    }
    if (c == '{') {
        out->t = J_OBJ;
        j->p++;
        j->depth++;
        jskip(j);
        if (j->p < j->end && *j->p == '}') {
            j->p++;
            j->depth--;
            return 1;
        }
        for (;;) {
            jskip(j);
            char *key = NULL;
            if (!jparse_string(j, &key)) {
                free(key);
                return 0;
            }
            jskip(j);
            if (j->p >= j->end || *j->p != ':') {
                free(key);
                return 0;
            }
            j->p++;
            jval *child = (jval *)tv_calloc(1, sizeof(jval));
            if (!jparse_value(j, child)) {
                free(key);
                jfree(child);
                free(child);
                return 0;
            }
            int n = out->nitems + 1;
            if (!tv_realloc((void **)&out->keys, (size_t)n * sizeof(char *)) ||
                !tv_realloc((void **)&out->items, (size_t)n * sizeof(jval *))) {
                free(key);
                jfree(child);
                free(child);
                return 0;
            }
            out->keys[out->nitems] = key;
            out->items[out->nitems] = child;
            out->nitems = n;
            jskip(j);
            if (j->p < j->end && *j->p == ',') {
                j->p++;
                continue;
            }
            if (j->p < j->end && *j->p == '}') {
                j->p++;
                j->depth--;
                return 1;
            }
            return 0;
        }
    }
    if (c == '[') {
        out->t = J_ARR;
        j->p++;
        j->depth++;
        jskip(j);
        if (j->p < j->end && *j->p == ']') {
            j->p++;
            j->depth--;
            return 1;
        }
        for (;;) {
            jval *child = (jval *)tv_calloc(1, sizeof(jval));
            if (!jparse_value(j, child)) {
                jfree(child);
                free(child);
                return 0;
            }
            int n = out->nitems + 1;
            if (!tv_realloc((void **)&out->items, (size_t)n * sizeof(jval *))) {
                jfree(child);
                free(child);
                return 0;
            }
            out->items[out->nitems] = child;
            out->nitems = n;
            jskip(j);
            if (j->p < j->end && *j->p == ',') {
                j->p++;
                continue;
            }
            if (j->p < j->end && *j->p == ']') {
                j->p++;
                j->depth--;
                return 1;
            }
            return 0;
        }
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        char *end = NULL;
        out->t = J_NUM;
        out->n = strtod(j->p, &end);
        if (!end || end == j->p) return 0;
        j->p = end;
        return 1;
    }
    if (j->end - j->p >= 4 && memcmp(j->p, "true", 4) == 0) {
        out->t = J_BOOL;
        out->n = 1;
        j->p += 4;
        return 1;
    }
    if (j->end - j->p >= 5 && memcmp(j->p, "false", 5) == 0) {
        out->t = J_BOOL;
        out->n = 0;
        j->p += 5;
        return 1;
    }
    if (j->end - j->p >= 4 && memcmp(j->p, "null", 4) == 0) {
        out->t = J_NULL;
        j->p += 4;
        return 1;
    }
    return 0;
}

static const jval *jobj(const jval *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    for (int i = 0; i < o->nitems; i++) {
        if (o->keys[i] && strcmp(o->keys[i], key) == 0) return o->items[i];
    }
    return NULL;
}

static const char *jstr(const jval *o, const char *key) {
    const jval *v = jobj(o, key);
    return (v && v->t == J_STR) ? v->s : NULL;
}

static int jnum_u64(const jval *o, const char *key, uint64_t *out) {
    const jval *v = jobj(o, key);
    if (!v || v->t != J_NUM || v->n < 0 || v->n > 1e18) return 0;
    *out = (uint64_t)v->n;
    return 1;
}

static int path_is_safe_rel(const char *rel) {
    if (!rel || !rel[0] || rel[0] == '/' || rel[0] == '\\') return 0;
    if (strstr(rel, "..") || strchr(rel, '\\') || strchr(rel, ':')) return 0;
    for (const char *p = rel; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c < 0x20) return 0;
    }
    return 1;
}

static int join_under(const char *dir, const char *rel, char *out, size_t out_len) {
    if (!path_is_safe_rel(rel)) return 0;
    int n = snprintf(out, out_len, "%s/%s", dir, rel);
    return n > 0 && (size_t)n < out_len;
}

static int resolve_pack_dir(const char *path, char *dir, size_t dir_len, char *manifest, size_t man_len) {
    struct stat st;
    if (!path || stat(path, &st) != 0) return 0;
    if (S_ISDIR(st.st_mode)) {
        if (snprintf(dir, dir_len, "%s", path) >= (int)dir_len) return 0;
        if (snprintf(manifest, man_len, "%s/pack.json", path) >= (int)man_len) return 0;
        return 1;
    }
    if (S_ISREG(st.st_mode)) {
        const char *slash = strrchr(path, '/');
        if (!slash) {
            if (snprintf(dir, dir_len, ".") >= (int)dir_len) return 0;
        } else {
            size_t n = (size_t)(slash - path);
            if (n == 0) n = 1;
            if (n >= dir_len) return 0;
            memcpy(dir, path, n);
            dir[n] = '\0';
        }
        if (snprintf(manifest, man_len, "%s", path) >= (int)man_len) return 0;
        return 1;
    }
    return 0;
}

static char *read_file_limited(const char *path, size_t max, size_t *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0 || (size_t)sz > max) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    char *buf = (char *)tv_malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    buf[sz] = '\0';
    if (out_n) *out_n = (size_t)sz;
    return buf;
}

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int tinyvoice_tzf_probe(const char *path, tinyvoice_tzf_info *out, char *err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    if (!path || !out) {
        tv_set_err(err, err_len, "tzf probe: missing argument");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        tv_set_err(err, err_len, "tzf probe: cannot open file");
        return 0;
    }
    uint8_t hdr[8];
    if (fread(hdr, 1, 8, fp) != 8) {
        fclose(fp);
        tv_set_err(err, err_len, "tzf probe: truncated header");
        return 0;
    }
    if (memcmp(hdr, "TZF", 3) != 0 || hdr[3] < '1' || hdr[3] > '7') {
        fclose(fp);
        tv_set_err(err, err_len, "tzf probe: unsupported magic");
        return 0;
    }
    out->tzf_version = hdr[3] - '0';
    uint32_t n_cfg = rd_u32(hdr + 4);
    if (n_cfg > 4096) {
        fclose(fp);
        tv_set_err(err, err_len, "tzf probe: bad config count");
        return 0;
    }
    int32_t arch = 0, n_langs = 0;
    for (uint32_t i = 0; i < n_cfg; i++) {
        uint8_t lb[2];
        if (fread(lb, 1, 2, fp) != 2) {
            fclose(fp);
            tv_set_err(err, err_len, "tzf probe: truncated config");
            return 0;
        }
        uint16_t ln = rd_u16(lb);
        char key[128];
        if (ln >= sizeof(key)) {
            fseek(fp, ln, SEEK_CUR);
        } else if (fread(key, 1, ln, fp) != ln) {
            fclose(fp);
            tv_set_err(err, err_len, "tzf probe: truncated config key");
            return 0;
        } else key[ln] = '\0';
        uint8_t vb[4];
        if (fread(vb, 1, 4, fp) != 4) {
            fclose(fp);
            tv_set_err(err, err_len, "tzf probe: truncated config value");
            return 0;
        }
        int32_t val;
        memcpy(&val, vb, 4);
        if (ln < sizeof(key)) {
            if (strcmp(key, "arch") == 0) arch = val;
            if (strcmp(key, "n_langs") == 0) n_langs = val;
        }
    }
    snprintf(out->arch, sizeof(out->arch), "%s", arch == 1 ? "zapformer" : "zipformer");
    if (out->tzf_version >= 3) {
        uint8_t nb[4];
        if (fread(nb, 1, 4, fp) != 4) {
            fclose(fp);
            tv_set_err(err, err_len, "tzf probe: truncated text count");
            return 0;
        }
        uint32_t n_txt = rd_u32(nb);
        if (n_txt > 4096) {
            fclose(fp);
            tv_set_err(err, err_len, "tzf probe: bad text count");
            return 0;
        }
        for (uint32_t i = 0; i < n_txt; i++) {
            uint8_t lb[2];
            if (fread(lb, 1, 2, fp) != 2) {
                fclose(fp);
                tv_set_err(err, err_len, "tzf probe: truncated text");
                return 0;
            }
            uint16_t klen = rd_u16(lb);
            char key[64] = {0};
            if (klen < sizeof(key)) {
                if (fread(key, 1, klen, fp) != klen) {
                    fclose(fp);
                    tv_set_err(err, err_len, "tzf probe: truncated text key");
                    return 0;
                }
                key[klen] = '\0';
            } else if (fseek(fp, klen, SEEK_CUR) != 0) {
                fclose(fp);
                tv_set_err(err, err_len, "tzf probe: truncated text key");
                return 0;
            }
            if (fread(lb, 1, 2, fp) != 2) {
                fclose(fp);
                tv_set_err(err, err_len, "tzf probe: truncated text");
                return 0;
            }
            uint16_t vlen = rd_u16(lb);
            char val[64] = {0};
            if (vlen < sizeof(val)) {
                if (fread(val, 1, vlen, fp) != vlen) {
                    fclose(fp);
                    tv_set_err(err, err_len, "tzf probe: truncated text value");
                    return 0;
                }
                val[vlen] = '\0';
            } else if (fseek(fp, vlen, SEEK_CUR) != 0) {
                fclose(fp);
                tv_set_err(err, err_len, "tzf probe: truncated text value");
                return 0;
            }
            if (strcmp(key, "arch") == 0 && val[0]) {
                snprintf(out->arch, sizeof(out->arch), "%s", val);
            }
            if (strncmp(key, "lang.", 5) == 0 && strchr(key + 5, '.') == NULL && val[0] &&
                out->n_langs < TV_PACK_MAX_LANGS) {
                snprintf(out->langs[out->n_langs], sizeof(out->langs[0]), "%s", val);
                out->n_langs++;
            }
        }
    }
    if (out->n_langs == 0 && n_langs > 0) out->n_langs = 0;
    fclose(fp);
    return 1;
}

static void copy_field(char *dst, size_t n, const char *src) {
    if (!src) {
        dst[0] = '\0';
        return;
    }
    snprintf(dst, n, "%s", src);
}

int tinyvoice_pack_validate(const char *pack_path, tinyvoice_pack_info *out, char *err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    if (out) memset(out, 0, sizeof(*out));
    char dir[512], manifest[576];
    if (!resolve_pack_dir(pack_path, dir, sizeof(dir), manifest, sizeof(manifest))) {
        tv_set_err(err, err_len, "pack: path is not a directory or pack.json");
        return 0;
    }
    size_t json_n = 0;
    char *json = read_file_limited(manifest, TV_PACK_JSON_MAX, &json_n);
    if (!json) {
        tv_set_err(err, err_len, "pack: cannot read pack.json");
        return 0;
    }
    jparse jp = {json, json + json_n, 0};
    jval root;
    if (!jparse_value(&jp, &root) || root.t != J_OBJ) {
        free(json);
        jfree(&root);
        tv_set_err(err, err_len, "pack: pack.json is not a JSON object");
        return 0;
    }
    jskip(&jp);
    if (jp.p != jp.end) {
        free(json);
        jfree(&root);
        tv_set_err(err, err_len, "pack: trailing data in pack.json");
        return 0;
    }

    const char *fmt = jstr(&root, "format");
    uint64_t fmt_ver = 0;
    if (!fmt || strcmp(fmt, "sloth-langpack") != 0 || !jnum_u64(&root, "format_version", &fmt_ver) || fmt_ver != 1) {
        free(json);
        jfree(&root);
        tv_set_err(err, err_len, "pack: expected format sloth-langpack version 1");
        return 0;
    }
    const char *id = jstr(&root, "id");
    const char *version = jstr(&root, "version");
    const char *license = jstr(&root, "license");
    const char *kind = jstr(&root, "kind");
    if (!id || !id[0] || !version || !version[0] || !license || !license[0]) {
        free(json);
        jfree(&root);
        tv_set_err(err, err_len, "pack: id, version, and license are required");
        return 0;
    }
    if (!kind) kind = "asr";

    tinyvoice_pack_info info;
    memset(&info, 0, sizeof(info));
    copy_field(info.id, sizeof(info.id), id);
    copy_field(info.version, sizeof(info.version), version);
    copy_field(info.license, sizeof(info.license), license);
    copy_field(info.kind, sizeof(info.kind), kind);
    copy_field(info.backend, sizeof(info.backend), jstr(&root, "backend"));
    copy_field(info.arch, sizeof(info.arch), jstr(&root, "arch"));
    copy_field(info.source, sizeof(info.source), jstr(&root, "source"));
    copy_field(info.dir, sizeof(info.dir), dir);

    const jval *langs = jobj(&root, "languages");
    if (langs && langs->t == J_ARR) {
        for (int i = 0; i < langs->nitems && info.n_langs < TV_PACK_MAX_LANGS; i++) {
            const jval *L = langs->items[i];
            const char *code = NULL, *script = NULL;
            if (L && L->t == J_OBJ) {
                code = jstr(L, "code");
                script = jstr(L, "script");
            } else if (L && L->t == J_STR) {
                code = L->s;
            }
            if (!code || !code[0] || strlen(code) > 15) {
                free(json);
                jfree(&root);
                tv_set_err(err, err_len, "pack: invalid language code");
                return 0;
            }
            copy_field(info.langs[info.n_langs], sizeof(info.langs[0]), code);
            copy_field(info.scripts[info.n_langs], sizeof(info.scripts[0]), script ? script : "");
            info.n_langs++;
        }
    }

    const jval *files = jobj(&root, "files");
    if (!files || files->t != J_ARR || files->nitems < 1 || files->nitems > TV_PACK_MAX_FILES) {
        free(json);
        jfree(&root);
        tv_set_err(err, err_len, "pack: files must be a non-empty array");
        return 0;
    }

    int saw_payload = 0;
    for (int i = 0; i < files->nitems; i++) {
        const jval *F = files->items[i];
        if (!F || F->t != J_OBJ) {
            free(json);
            jfree(&root);
            tv_set_err(err, err_len, "pack: file entry must be an object");
            return 0;
        }
        const char *role = jstr(F, "role");
        const char *rel = jstr(F, "path");
        const char *sha = jstr(F, "sha256");
        uint64_t expect_size = 0;
        if (!role || !rel || !sha || strlen(sha) != 64 || !jnum_u64(F, "size", &expect_size) || expect_size == 0) {
            free(json);
            jfree(&root);
            tv_set_err(err, err_len, "pack: each file needs role, path, sha256, and size");
            return 0;
        }
        char full[768];
        if (!join_under(dir, rel, full, sizeof(full))) {
            free(json);
            jfree(&root);
            tv_set_err(err, err_len, "pack: file path is not a safe relative path");
            return 0;
        }
        uint8_t hash[32];
        uint64_t got_size = 0;
        if (!tv_sha256_file(full, hash, &got_size)) {
            free(json);
            jfree(&root);
            tv_set_err(err, err_len, "pack: cannot read payload file");
            return 0;
        }
        char hex[65];
        tv_sha256_hex(hash, hex);
        if (got_size != expect_size) {
            free(json);
            jfree(&root);
            tv_set_err(err, err_len, "pack: file size does not match manifest");
            return 0;
        }
        if (!tv_sha256_hex_equal(hex, sha)) {
            free(json);
            jfree(&root);
            tv_set_err(err, err_len, "pack: SHA-256 checksum mismatch");
            return 0;
        }
        if (strcmp(role, "asr") == 0) {
            tinyvoice_tzf_info tz;
            char perr[160] = {0};
            if (!tinyvoice_tzf_probe(full, &tz, perr, sizeof(perr))) {
                free(json);
                jfree(&root);
                tv_set_err(err, err_len, perr[0] ? perr : "pack: ASR file is not a TZF model");
                return 0;
            }
            copy_field(info.asr_path, sizeof(info.asr_path), full);
            copy_field(info.asr_sha256, sizeof(info.asr_sha256), hex);
            info.asr_size = got_size;
            info.tzf_version = tz.tzf_version;
            if (!info.arch[0]) copy_field(info.arch, sizeof(info.arch), tz.arch);
            else if (tz.arch[0] && strcmp(info.arch, tz.arch) != 0) {
                free(json);
                jfree(&root);
                tv_set_err(err, err_len, "pack: manifest arch does not match TZF header");
                return 0;
            }
            if (info.n_langs == 0) {
                for (int k = 0; k < tz.n_langs && info.n_langs < TV_PACK_MAX_LANGS; k++) {
                    copy_field(info.langs[info.n_langs], sizeof(info.langs[0]), tz.langs[k]);
                    info.n_langs++;
                }
            }
            saw_payload = 1;
        } else if (strcmp(role, "lid") == 0) {
            FILE *fp = fopen(full, "rb");
            uint8_t mag[4] = {0};
            if (!fp || fread(mag, 1, 4, fp) != 4 || memcmp(mag, "TLID", 4) != 0) {
                if (fp) fclose(fp);
                free(json);
                jfree(&root);
                tv_set_err(err, err_len, "pack: LID file is not a TLID model");
                return 0;
            }
            fclose(fp);
            copy_field(info.lid_path, sizeof(info.lid_path), full);
            copy_field(info.lid_sha256, sizeof(info.lid_sha256), hex);
            info.lid_size = got_size;
            saw_payload = 1;
        }
    }
    free(json);
    jfree(&root);
    if (!saw_payload) {
        tv_set_err(err, err_len, "pack: missing asr or lid payload");
        return 0;
    }
    if (strcmp(info.kind, "asr") == 0 && !info.asr_path[0]) {
        tv_set_err(err, err_len, "pack: ASR pack is missing an asr file");
        return 0;
    }
    if (strcmp(info.kind, "lid") == 0 && !info.lid_path[0]) {
        tv_set_err(err, err_len, "pack: LID pack is missing a lid file");
        return 0;
    }
    if (out) *out = info;
    return 1;
}

int tinyvoice_pack_list(const char *root, tinyvoice_pack_info *out, int cap, char *err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    if (!root) {
        tv_set_err(err, err_len, "pack list: root is NULL");
        return -1;
    }
    int n = 0;
    tinyvoice_pack_info tmp;
    char err2[160];
    if (tinyvoice_pack_validate(root, &tmp, err2, sizeof(err2))) {
        if (out && cap > 0) out[0] = tmp;
        return 1;
    }
    DIR *d = opendir(root);
    if (!d) {
        tv_set_err(err, err_len, "pack list: cannot open directory");
        return -1;
    }
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char child[768];
        if (snprintf(child, sizeof(child), "%s/%s", root, ent->d_name) >= (int)sizeof(child)) continue;
        struct stat st;
        if (stat(child, &st) != 0 || !S_ISDIR(st.st_mode)) continue;
        if (tinyvoice_pack_validate(child, &tmp, err2, sizeof(err2))) {
            if (out && n < cap) out[n] = tmp;
            n++;
        }
    }
    closedir(d);
    return n;
}

tinyasr_models *tinyvoice_pack_load(const char *pack_path, char *err, size_t err_len) {
    tinyvoice_pack_info info;
    if (!tinyvoice_pack_validate(pack_path, &info, err, err_len)) return NULL;
    if (!info.asr_path[0]) {
        tv_set_err(err, err_len, "pack: no ASR model in this pack");
        return NULL;
    }
    /* Full load still goes through the hardened TZF parser (overflow checks, hyperparameter bounds). */
    return tinyasr_load_file(info.asr_path, NULL, err, err_len);
}
