#include "tv_internal.h"
#include <fcntl.h>
#include <unistd.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/stat.h>
#endif

/* ---------- Hash-free simple dynamic tensor index (<= 1000 tensors) ---------- */
typedef struct {
    char *name;
    uint8_t kind; /* 0 = f32, 1 = int */
    uint8_t ndim;
    uint32_t dims[6];
    size_t numel;
    uint8_t bits;
    uint32_t group;
    uint8_t scale_type; /* 0 = f32, 1 = f16 */
    size_t row_pad;
    size_t n_groups;
    uint64_t raw_off;
    size_t raw_len;
    uint64_t scale_off;
    size_t scale_len;
    int taken;
} tzf_meta;

typedef struct {
    char *key;
    int32_t val;
} tzf_cfg_kv;

typedef struct {
    char *key;
    char *val;
} tzf_txt_kv;

typedef struct {
    FILE *fp;
    const uint8_t *mem;
    size_t mem_len;
    uint64_t pos;
    uint64_t total_len;
    void *map;
    size_t map_len;
    int map_owned;
} tzf_src;

static int src_read_at(tzf_src *s, uint64_t off, void *dst, size_t len) {
    if (off > s->total_len || len > s->total_len - off) return 0;
    if (s->mem) {
        memcpy(dst, s->mem + off, len);
        return 1;
    }
    if (fseeko(s->fp, (off_t)off, SEEK_SET) != 0) return 0;
    return fread(dst, 1, len, s->fp) == len;
}

static int src_read(tzf_src *s, void *dst, size_t len) {
    if (s->pos > s->total_len || len > s->total_len - s->pos) return 0;
    if (s->mem) {
        memcpy(dst, s->mem + s->pos, len);
    } else {
        if (fread(dst, 1, len, s->fp) != len) return 0;
    }
    s->pos += len;
    return 1;
}

static int src_skip(tzf_src *s, size_t len, uint64_t *out_off) {
    if (s->pos > s->total_len || len > s->total_len - s->pos) return 0;
    if (out_off) *out_off = s->pos;
    if (!s->mem) {
        if (fseeko(s->fp, (off_t)len, SEEK_CUR) != 0) return 0;
    }
    s->pos += len;
    return 1;
}

static int src_align4(tzf_src *s) {
    size_t pad = (size_t)((4 - (s->pos & 3)) & 3);
    if (pad == 0) return 1;
    return src_skip(s, pad, NULL);
}

static int read_u8(tzf_src *s, uint8_t *v) { return src_read(s, v, 1); }
static int read_u16(tzf_src *s, uint16_t *v) {
    uint8_t b[2];
    if (!src_read(s, b, 2)) return 0;
    *v = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    return 1;
}
static int read_u32(tzf_src *s, uint32_t *v) {
    uint8_t b[4];
    if (!src_read(s, b, 4)) return 0;
    *v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 1;
}
static int read_i32(tzf_src *s, int32_t *v) {
    uint32_t u;
    if (!read_u32(s, &u)) return 0;
    memcpy(v, &u, 4);
    return 1;
}
static char *read_str(tzf_src *s) {
    uint16_t n = 0;
    if (!read_u16(s, &n)) return NULL;
    char *p = (char *)tv_malloc((size_t)n + 1);
    if (!p) return NULL;
    if (n > 0 && !src_read(s, p, n)) {
        free(p);
        return NULL;
    }
    p[n] = '\0';
    return p;
}

typedef struct {
    tzf_src src;
    tzf_cfg_kv *cfg;
    int n_cfg;
    tzf_txt_kv *txt;
    int n_txt;
    tzf_meta *tensors;
    int n_tensors;
    char **pieces;
    int n_pieces;
} tzf_file;

static void tzf_close(tzf_file *f) {
    for (int i = 0; i < f->n_cfg; i++) free(f->cfg[i].key);
    free(f->cfg);
    for (int i = 0; i < f->n_txt; i++) {
        free(f->txt[i].key);
        free(f->txt[i].val);
    }
    free(f->txt);
    for (int i = 0; i < f->n_tensors; i++) free(f->tensors[i].name);
    free(f->tensors);
    for (int i = 0; i < f->n_pieces; i++) free(f->pieces[i]);
    free(f->pieces);
    if (f->src.fp) fclose(f->src.fp);
#if !defined(_WIN32)
    if (f->src.map_owned && f->src.map && f->src.map != MAP_FAILED) munmap(f->src.map, f->src.map_len);
#endif
    memset(f, 0, sizeof(*f));
}

static int cfg_get(const tzf_file *f, const char *key, int32_t *out) {
    for (int i = 0; i < f->n_cfg; i++) {
        if (strcmp(f->cfg[i].key, key) == 0) {
            *out = f->cfg[i].val;
            return 1;
        }
    }
    return 0;
}

static const char *txt_get(const tzf_file *f, const char *key) {
    for (int i = 0; i < f->n_txt; i++) {
        if (strcmp(f->txt[i].key, key) == 0) return f->txt[i].val;
    }
    return NULL;
}

static tzf_meta *find_tensor(tzf_file *f, const char *name) {
    for (int i = 0; i < f->n_tensors; i++) {
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    }
    return NULL;
}

static char *tv_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *p = (char *)tv_malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n + 1);
    return p;
}

static float *read_scales_f32(tzf_file *f, const tzf_meta *t, size_t count) {
    float *sc = (float *)tv_malloc(count * sizeof(float));
    if (!sc) return NULL;
    if (t->scale_type == 1) {
        uint8_t *buf = (uint8_t *)tv_malloc(count * 2);
        if (!buf) {
            free(sc);
            return NULL;
        }
        if (!src_read_at(&f->src, t->scale_off, buf, count * 2)) {
            free(buf);
            free(sc);
            return NULL;
        }
        for (size_t i = 0; i < count; i++) {
            uint16_t h = (uint16_t)buf[i * 2] | ((uint16_t)buf[i * 2 + 1] << 8);
            sc[i] = tv_f16_to_f32(h);
        }
        free(buf);
    } else {
        if (!src_read_at(&f->src, t->scale_off, sc, count * 4)) {
            free(sc);
            return NULL;
        }
    }
    return sc;
}

/* Caps stay well above shipped TinyASR Zipformer packs (vocab 4k, dims <= 4k). */
#define TV_TZF_MAX_DIM 1048576u
#define TV_TZF_MAX_NUMEL 268435456ull
#define TV_TZF_MAX_GROUP 1048576u

static int tv_size_mul(size_t a, size_t b, size_t *out) {
    if (b != 0 && a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

static int tv_size_add(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static size_t meta_numel(const tzf_meta *t) { return t->numel; }

static int cfg_get_range(const tzf_file *f, const char *key, int32_t lo, int32_t hi, int32_t *out) {
    int32_t v = 0;
    if (!cfg_get(f, key, &v) || v < lo || v > hi) return 0;
    *out = v;
    return 1;
}

static float *borrow_tensor_f32(const tzf_file *f, const tzf_meta *t) {
    if (!f->src.map || !f->src.mem || !t || t->kind != 0) return NULL;
    if (t->raw_off > f->src.total_len || t->raw_len > f->src.total_len - t->raw_off) return NULL;
    const uint8_t *p = f->src.mem + t->raw_off;
    if (((uintptr_t)p & 3u) != 0) return NULL;
    return (float *)(uintptr_t)p;
}

static float *load_tensor_f32(tzf_file *f, const char *name, size_t expect_len) {
    tzf_meta *t = find_tensor(f, name);
    if (!t) return NULL;
    size_t numel = meta_numel(t);
    if (expect_len && numel != expect_len) return NULL;
    float *out = (float *)tv_malloc(numel * sizeof(float));
    if (!out) return NULL;
    if (t->kind == 0) {
        if (!src_read_at(&f->src, t->raw_off, out, numel * sizeof(float))) {
            free(out);
            return NULL;
        }
        return out;
    }
    if (t->ndim == 0 || t->dims[0] == 0) {
        free(out);
        return NULL;
    }
    size_t rows = t->dims[0];
    if (rows == 0) {
        free(out);
        return NULL;
    }
    size_t cols = numel / rows;
    uint8_t *raw = (uint8_t *)tv_malloc(t->raw_len);
    float *sc = read_scales_f32(f, t, rows * t->n_groups);
    if (!raw || !sc || !src_read_at(&f->src, t->raw_off, raw, t->raw_len)) {
        free(raw);
        free(sc);
        free(out);
        return NULL;
    }
    size_t row_bytes = t->bits == 4 ? (t->row_pad >> 1) : t->row_pad;
    if (t->group == 0 || row_bytes == 0 || t->raw_len < rows * row_bytes) {
        free(raw);
        free(sc);
        free(out);
        return NULL;
    }
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *rp = raw + r * row_bytes;
        const float *sr = sc + r * t->n_groups;
        for (size_t c = 0; c < cols; c++) {
            size_t qi = t->bits == 4 ? (c >> 1) : c;
            if (qi >= row_bytes) {
                free(raw);
                free(sc);
                free(out);
                return NULL;
            }
            int qv;
            if (t->bits == 4) {
                uint8_t byte = rp[qi];
                qv = (int)((c & 1) ? (byte >> 4) : (byte & 0x0f)) - 8;
            } else {
                qv = (int)((int8_t)rp[c]);
            }
            size_t gi = c / t->group;
            if (gi >= t->n_groups) {
                free(raw);
                free(sc);
                free(out);
                return NULL;
            }
            out[r * cols + c] = (float)qv * sr[gi];
        }
    }
    free(raw);
    free(sc);
    return out;
}

static float *transpose_2d(const float *src, int rows, int cols) {
    float *dst = (float *)tv_malloc((size_t)rows * (size_t)cols * sizeof(float));
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
        }
    }
    free((void *)src);
    return dst;
}

static int load_linear_named(tzf_file *f, const char *wname, const char *bname, int expect_n, int expect_k,
                             tv_linear *out) {
    memset(out, 0, sizeof(*out));
    tzf_meta *t = find_tensor(f, wname);
    if (!t || t->ndim < 2 || t->dims[0] == 0 || t->dims[0] > (uint32_t)INT32_MAX) return 0;
    int rows = (int)t->dims[0];
    int cols = (int)(meta_numel(t) / t->dims[0]);
    if (expect_n > 0 && rows != expect_n) return 0;
    if (expect_k > 0 && cols != expect_k) return 0;

    out->rows = rows;
    out->cols = cols;
    if (t->kind == 1 && (t->bits == 4 || t->bits == 8)) {
        out->kind = t->bits == 4 ? TV_W_I4 : TV_W_I8;
        out->k_pad = (int)t->row_pad;
        out->group = (int)t->group;
        out->n_groups = (int)t->n_groups;
        if (f->src.map && f->src.mem && t->raw_off <= f->src.total_len && t->raw_len <= f->src.total_len - t->raw_off) {
            out->q = (uint8_t *)(uintptr_t)(f->src.mem + t->raw_off);
            out->q_borrowed = 1;
        } else {
            out->q = (uint8_t *)tv_malloc(t->raw_len);
            if (!src_read_at(&f->src, t->raw_off, out->q, t->raw_len)) return 0;
        }
        out->s = read_scales_f32(f, t, (size_t)rows * t->n_groups);
        if (!out->s) {
            tv_linear_free(out);
            return 0;
        }
    } else {
        out->kind = TV_W_F32;
        out->k_pad = cols;
        out->group = cols;
        out->n_groups = 1;
        out->f32 = borrow_tensor_f32(f, t);
        if (out->f32) {
            out->f32_borrowed = 1;
        } else {
            out->f32 = load_tensor_f32(f, wname, (size_t)rows * cols);
            if (!out->f32) return 0;
        }
    }
    if (bname) {
        out->bias = load_tensor_f32(f, bname, (size_t)rows);
        if (!out->bias) {
            tv_linear_free(out);
            return 0;
        }
    }
    return 1;
}

static int load_linear(tzf_file *f, const char *prefix, int has_bias, int expect_n, int expect_k, tv_linear *out) {
    char wn[256], bn[256];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    if (has_bias) snprintf(bn, sizeof(bn), "%s.bias", prefix);
    return load_linear_named(f, wn, has_bias ? bn : NULL, expect_n, expect_k, out);
}

/* Load 3x3 Conv2d (cout, cin, 3, 3) into Linear with tap-major columns: col (a*3+b)*cin + ci = ci*9 + a*3 + b */
static int load_conv_linear(tzf_file *f, const char *prefix, int cout, int cin, tv_linear *out) {
    memset(out, 0, sizeof(*out));
    char wn[256], bn[256];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.bias", prefix);
    int kk = 9 * cin;
    tzf_meta *t = find_tensor(f, wn);
    if (!t || meta_numel(t) != (size_t)cout * kk) return 0;
    out->rows = cout;
    out->cols = kk;
    out->k_pad = kk;
    out->group = kk;
    out->n_groups = 1;
    if (t->kind == 1 && t->bits == 8 && t->n_groups == 1) {
        uint8_t *raw = (uint8_t *)tv_malloc((size_t)cout * kk);
        if (!src_read_at(&f->src, t->raw_off, raw, (size_t)cout * kk)) {
            free(raw);
            return 0;
        }
        uint8_t *perm = (uint8_t *)tv_malloc((size_t)cout * kk);
        for (int o = 0; o < cout; o++) {
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    for (int ci = 0; ci < cin; ci++) {
                        perm[o * kk + (a * 3 + b) * cin + ci] = raw[o * kk + ci * 9 + a * 3 + b];
                    }
                }
            }
        }
        free(raw);
        out->kind = TV_W_I8;
        out->q = perm;
        out->s = read_scales_f32(f, t, (size_t)cout);
        if (!out->s) {
            tv_linear_free(out);
            return 0;
        }
    } else {
        float *raw = load_tensor_f32(f, wn, (size_t)cout * kk);
        if (!raw) return 0;
        float *perm = (float *)tv_malloc((size_t)cout * kk * sizeof(float));
        for (int o = 0; o < cout; o++) {
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    for (int ci = 0; ci < cin; ci++) {
                        perm[o * kk + (a * 3 + b) * cin + ci] = raw[o * kk + ci * 9 + a * 3 + b];
                    }
                }
            }
        }
        free(raw);
        out->kind = TV_W_F32;
        out->f32 = perm;
    }
    out->bias = load_tensor_f32(f, bn, (size_t)cout);
    if (!out->bias) {
        tv_linear_free(out);
        return 0;
    }
    return 1;
}

static int load_bias_norm(tzf_file *f, const char *prefix, int dim, tv_bias_norm *bn) {
    char bn_name[256], ls_name[256];
    snprintf(bn_name, sizeof(bn_name), "%s.bias", prefix);
    snprintf(ls_name, sizeof(ls_name), "%s.log_scale", prefix);
    bn->bias = load_tensor_f32(f, bn_name, (size_t)dim);
    float *ls = load_tensor_f32(f, ls_name, 1);
    if (!bn->bias || !ls) {
        free(bn->bias);
        free(ls);
        bn->bias = NULL;
        return 0;
    }
    bn->scale = expf(ls[0]);
    bn->dim = dim;
    free(ls);
    return 1;
}

static float *softmax_vec(const float *b, int n) {
    float *e = (float *)tv_malloc((size_t)n * sizeof(float));
    memcpy(e, b, (size_t)n * sizeof(float));
    tv_softmax_inplace(e, (size_t)n);
    return e;
}

static int parse_tzf_header(tzf_file *f, char *err, size_t err_len) {
    uint8_t magic[4];
    if (!src_read(&f->src, magic, 4)) {
        tv_set_err(err, err_len, "model file: truncated header");
        return 0;
    }
    int ver = 0;
    if (memcmp(magic, "TZF", 3) == 0 && magic[3] >= '1' && magic[3] <= '7') {
        ver = magic[3] - '0';
    } else {
        tv_set_err(err, err_len, "model file: unsupported magic (expected TZF1..TZF7)");
        return 0;
    }

    uint32_t n_cfg = 0;
    if (!read_u32(&f->src, &n_cfg) || n_cfg > 4096) {
        tv_set_err(err, err_len, "model file: bad config count");
        return 0;
    }
    f->n_cfg = (int)n_cfg;
    f->cfg = (tzf_cfg_kv *)tv_calloc(n_cfg, sizeof(tzf_cfg_kv));
    if (!f->cfg) {
        tv_set_err(err, err_len, "out of memory");
        return 0;
    }
    for (uint32_t i = 0; i < n_cfg; i++) {
        f->cfg[i].key = read_str(&f->src);
        if (!f->cfg[i].key || !read_i32(&f->src, &f->cfg[i].val)) {
            tv_set_err(err, err_len, "model file: corrupted config entry");
            return 0;
        }
    }

    if (ver >= 3) {
        uint32_t n_txt = 0;
        if (!read_u32(&f->src, &n_txt) || n_txt > 4096) {
            tv_set_err(err, err_len, "model file: bad text setting count");
            return 0;
        }
        f->n_txt = (int)n_txt;
        f->txt = (tzf_txt_kv *)tv_calloc(n_txt, sizeof(tzf_txt_kv));
        if (!f->txt) {
            tv_set_err(err, err_len, "out of memory");
            return 0;
        }
        for (uint32_t i = 0; i < n_txt; i++) {
            f->txt[i].key = read_str(&f->src);
            f->txt[i].val = read_str(&f->src);
            if (!f->txt[i].key || !f->txt[i].val) {
                tv_set_err(err, err_len, "model file: corrupted text setting");
                return 0;
            }
        }
    }

    uint32_t n_t = 0;
    if (!read_u32(&f->src, &n_t) || n_t > 65536) {
        tv_set_err(err, err_len, "model file: bad tensor count");
        return 0;
    }
    f->n_tensors = (int)n_t;
    f->tensors = (tzf_meta *)tv_calloc(n_t, sizeof(tzf_meta));
    if (!f->tensors) {
        tv_set_err(err, err_len, "out of memory");
        return 0;
    }
    for (uint32_t i = 0; i < n_t; i++) {
        tzf_meta *tm = &f->tensors[i];
        tm->name = read_str(&f->src);
        if (!tm->name || !read_u8(&f->src, &tm->kind) || !read_u8(&f->src, &tm->ndim) || tm->ndim > 6) {
            tv_set_err(err, err_len, "model file: corrupted tensor header");
            return 0;
        }
        size_t numel = 1;
        for (int d = 0; d < tm->ndim; d++) {
            if (!read_u32(&f->src, &tm->dims[d])) {
                tv_set_err(err, err_len, "model file: truncated tensor dims");
                return 0;
            }
            if (tm->dims[d] == 0 || tm->dims[d] > TV_TZF_MAX_DIM || !tv_size_mul(numel, (size_t)tm->dims[d], &numel) ||
                numel > (size_t)TV_TZF_MAX_NUMEL) {
                tv_set_err(err, err_len, "model file: tensor size overflow");
                return 0;
            }
        }
        tm->numel = numel;
        if (tm->kind == 0) {
            if (!src_align4(&f->src)) {
                tv_set_err(err, err_len, "model file: truncated align");
                return 0;
            }
            if (!tv_size_mul(numel, 4, &tm->raw_len)) {
                tv_set_err(err, err_len, "model file: tensor size overflow");
                return 0;
            }
            if (!src_skip(&f->src, tm->raw_len, &tm->raw_off)) {
                tv_set_err(err, err_len, "model file: truncated tensor data");
                return 0;
            }
        } else if (tm->kind == 1) {
            if (!read_u8(&f->src, &tm->bits) || !read_u32(&f->src, &tm->group) || !read_u8(&f->src, &tm->scale_type) ||
                tm->ndim == 0 || tm->dims[0] == 0 || tm->group == 0 || tm->group > TV_TZF_MAX_GROUP) {
                tv_set_err(err, err_len, "model file: invalid quantized tensor metadata");
                return 0;
            }
            if (!src_align4(&f->src)) {
                tv_set_err(err, err_len, "model file: truncated align");
                return 0;
            }
            size_t rows = tm->dims[0];
            size_t cols = numel / rows;
            size_t cols_pad = 0;
            if (!tv_size_add(cols, (size_t)tm->group - 1, &cols_pad)) {
                tv_set_err(err, err_len, "model file: tensor size overflow");
                return 0;
            }
            tm->n_groups = cols_pad / tm->group;
            if (!tv_size_mul(tm->n_groups, (size_t)tm->group, &tm->row_pad)) {
                tv_set_err(err, err_len, "model file: tensor size overflow");
                return 0;
            }
            size_t total = 0;
            if (!tv_size_mul(rows, tm->row_pad, &total)) {
                tv_set_err(err, err_len, "model file: tensor size overflow");
                return 0;
            }
            if (tm->bits == 4) {
                size_t total_p1 = 0;
                if (!tv_size_add(total, 1, &total_p1)) {
                    tv_set_err(err, err_len, "model file: tensor size overflow");
                    return 0;
                }
                tm->raw_len = total_p1 / 2;
            } else if (tm->bits == 8) tm->raw_len = total;
            else {
                tv_set_err(err, err_len, "model file: unsupported int width");
                return 0;
            }
            if (!src_skip(&f->src, tm->raw_len, &tm->raw_off)) {
                tv_set_err(err, err_len, "model file: truncated quantized codes");
                return 0;
            }
            if (!src_align4(&f->src)) {
                tv_set_err(err, err_len, "model file: truncated align");
                return 0;
            }
            size_t n_scales = 0;
            if (!tv_size_mul(rows, tm->n_groups, &n_scales) ||
                !tv_size_mul(n_scales, tm->scale_type == 1 ? 2 : 4, &tm->scale_len)) {
                tv_set_err(err, err_len, "model file: tensor size overflow");
                return 0;
            }
            if (!src_skip(&f->src, tm->scale_len, &tm->scale_off)) {
                tv_set_err(err, err_len, "model file: truncated scales");
                return 0;
            }
        } else {
            tv_set_err(err, err_len, "model file: unknown tensor kind");
            return 0;
        }
    }

    uint32_t n_p = 0;
    if (!read_u32(&f->src, &n_p) || n_p > 1000000) {
        tv_set_err(err, err_len, "model file: bad token count");
        return 0;
    }
    f->n_pieces = (int)n_p;
    f->pieces = (char **)tv_calloc(n_p, sizeof(char *));
    if (!f->pieces) {
        tv_set_err(err, err_len, "out of memory");
        return 0;
    }
    for (uint32_t i = 0; i < n_p; i++) {
        f->pieces[i] = read_str(&f->src);
        if (!f->pieces[i]) {
            tv_set_err(err, err_len, "model file: truncated token piece");
            return 0;
        }
    }
    return 1;
}

static uint32_t utf8_decode_one(const char *s, size_t *pos) {
    const unsigned char *u = (const unsigned char *)s;
    size_t i = *pos;
    if (u[i] == 0) return 0;
    if (u[i] < 0x80) {
        *pos = i + 1;
        return u[i];
    }
    if ((u[i] & 0xE0) == 0xC0 && u[i + 1]) {
        *pos = i + 2;
        return ((uint32_t)(u[i] & 0x1F) << 6) | (u[i + 1] & 0x3F);
    }
    if ((u[i] & 0xF0) == 0xE0 && u[i + 1] && u[i + 2]) {
        *pos = i + 3;
        return ((uint32_t)(u[i] & 0x0F) << 12) | ((uint32_t)(u[i + 1] & 0x3F) << 6) | (u[i + 2] & 0x3F);
    }
    if ((u[i] & 0xF8) == 0xF0 && u[i + 1] && u[i + 2] && u[i + 3]) {
        *pos = i + 4;
        return ((uint32_t)(u[i] & 0x07) << 18) | ((uint32_t)(u[i + 1] & 0x3F) << 12) |
               ((uint32_t)(u[i + 2] & 0x3F) << 6) | (u[i + 3] & 0x3F);
    }
    *pos = i + 1;
    return u[i];
}

static int str_has_char(const char *haystack, uint32_t cp) {
    if (!haystack || cp == 0) return 0;
    size_t p = 0;
    while (haystack[p]) {
        if (utf8_decode_one(haystack, &p) == cp) return 1;
    }
    return 0;
}

static int load_scalar_f32(tzf_file *f, const char *name, float *out) {
    float *v = load_tensor_f32(f, name, 1);
    if (!v) {
        /* some scalars are stored with empty dims */
        tzf_meta *t = find_tensor(f, name);
        if (!t) return 0;
        v = load_tensor_f32(f, name, 0);
        if (!v) return 0;
    }
    *out = v[0];
    free(v);
    return 1;
}

static int load_zapformer(tzf_file *f, tinyasr_models *m) {
    int32_t n_stacks = m->n_stacks;
    int32_t d0 = 0, out_ds = 2;
    if (!cfg_get(f, "encoder_dim.0", &d0) || d0 < 4) return 0;
    cfg_get(f, "output_downsampling_factor", &out_ds);
    if (out_ds < 1) out_ds = 2;
    m->is_zap = 1;
    m->d0 = d0;
    m->enc_dim = d0 * out_ds;
    m->zap.d0 = d0;
    m->zap.enc_dim = m->enc_dim;
    m->zap.out_ds = out_ds;
    m->zap.n_stacks = n_stacks;
    m->zap.ds_max = 1;
    m->zap.stacks = (tv_zap_stack *)tv_calloc((size_t)n_stacks, sizeof(tv_zap_stack));

    if (!load_conv_linear(f, "encoder_embed.conv.0", 16, 1, &m->zap.embed.c0)) return 0;
    if (!load_conv_linear(f, "encoder_embed.conv.3", 64, 16, &m->zap.embed.c1)) return 0;
    if (!load_conv_linear(f, "encoder_embed.conv.5", TV_SUB_C3, 64, &m->zap.embed.c2)) return 0;
    float *dww = load_tensor_f32(f, "encoder_embed.convnext.depthwise_conv.weight", TV_SUB_C3 * 49);
    if (!dww) return 0;
    m->zap.embed.dw_w = transpose_2d(dww, TV_SUB_C3, 49);
    m->zap.embed.dw_b = load_tensor_f32(f, "encoder_embed.convnext.depthwise_conv.bias", TV_SUB_C3);
    if (!m->zap.embed.dw_b) return 0;
    if (!load_linear(f, "encoder_embed.convnext.pointwise_conv1", 1, 0, TV_SUB_C3, &m->zap.embed.pw1)) return 0;
    if (!load_linear(f, "encoder_embed.convnext.pointwise_conv2", 1, TV_SUB_C3, m->zap.embed.pw1.rows,
                     &m->zap.embed.pw2))
        return 0;

    {
        int ok = TV_SUB_FW * TV_SUB_C3;
        tzf_meta *ot = find_tensor(f, "encoder_embed.out.weight");
        if (!ot || (int)ot->dims[0] != d0 || (int)(meta_numel(ot) / ot->dims[0]) != ok) return 0;
        tv_linear *eo = &m->zap.embed.out;
        eo->rows = d0;
        eo->cols = ok;
        eo->k_pad = ok;
        eo->group = ok;
        eo->n_groups = 1;
        float *raw = load_tensor_f32(f, "encoder_embed.out.weight", (size_t)d0 * ok);
        if (!raw) return 0;
        float *perm = (float *)tv_malloc((size_t)d0 * ok * sizeof(float));
        for (int r = 0; r < d0; r++) {
            for (int p = 0; p < ok; p++) {
                int src_p = (p % TV_SUB_C3) * TV_SUB_FW + (p / TV_SUB_C3);
                perm[r * ok + p] = raw[r * ok + src_p];
            }
        }
        free(raw);
        eo->kind = TV_W_F32;
        eo->f32 = perm;
        eo->bias = load_tensor_f32(f, "encoder_embed.out.bias", (size_t)d0);
        if (!eo->bias) return 0;
    }

    for (int s = 0; s < n_stacks; s++) {
        char k[192], base[64];
        int32_t dim, nl, ds, heads, qd, pd, vd, kernel;
        snprintf(k, sizeof(k), "encoder_dim.%d", s);
        if (!cfg_get(f, k, &dim)) return 0;
        snprintf(k, sizeof(k), "num_encoder_layers.%d", s);
        if (!cfg_get(f, k, &nl)) return 0;
        snprintf(k, sizeof(k), "downsampling_factor.%d", s);
        if (!cfg_get(f, k, &ds)) return 0;
        snprintf(k, sizeof(k), "num_heads.%d", s);
        if (!cfg_get(f, k, &heads)) return 0;
        snprintf(k, sizeof(k), "query_head_dim.%d", s);
        if (!cfg_get(f, k, &qd)) return 0;
        snprintf(k, sizeof(k), "pos_head_dim.%d", s);
        if (!cfg_get(f, k, &pd)) return 0;
        snprintf(k, sizeof(k), "value_head_dim.%d", s);
        if (!cfg_get(f, k, &vd)) return 0;
        snprintf(k, sizeof(k), "cnn_module_kernel.%d", s);
        if (!cfg_get(f, k, &kernel)) kernel = 0;
        if (ds > m->zap.ds_max) m->zap.ds_max = ds;
        tv_zap_stack *st = &m->zap.stacks[s];
        st->ds = ds;
        st->dim = dim;
        st->n_layers = nl;
        snprintf(base, sizeof(base), "encoder.encoders.%d", s);
        snprintf(k, sizeof(k), "%s.proj.weight", base);
        tzf_meta *pt = find_tensor(f, k);
        if (!pt || meta_numel(pt) != (size_t)dim * d0 * ds) return 0;
        float *pw = borrow_tensor_f32(f, pt);
        if (pw) {
            st->proj.f32_borrowed = 1;
        } else {
            pw = load_tensor_f32(f, k, (size_t)dim * d0 * ds);
            if (!pw) return 0;
        }
        st->proj.kind = TV_W_F32;
        st->proj.rows = dim;
        st->proj.cols = d0 * ds;
        st->proj.k_pad = d0 * ds;
        st->proj.group = d0 * ds;
        st->proj.n_groups = 1;
        st->proj.f32 = pw;
        snprintf(k, sizeof(k), "%s.input_scale", base);
        if (!load_scalar_f32(f, k, &st->input_scale)) return 0;
        snprintf(k, sizeof(k), "%s.residual_scales", base);
        st->residual_scales = load_tensor_f32(f, k, (size_t)nl + 1);
        if (!st->residual_scales) return 0;
        st->layers = (tv_zap_layer *)tv_calloc((size_t)nl, sizeof(tv_zap_layer));
        for (int l = 0; l < nl; l++) {
            tv_zap_layer *ly = &st->layers[l];
            char p[192];
            snprintf(p, sizeof(p), "%s.layers.%d.feed_forward1", base, l);
            if (!load_linear(f, p, 1, 0, dim, &ly->ff1.in_proj)) { /* names are prefix.in_proj */
            }
            snprintf(k, sizeof(k), "%s.layers.%d.feed_forward1.in_proj", base, l);
            if (!load_linear(f, k, 1, 0, dim, &ly->ff1.in_proj)) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.feed_forward1.out_proj", base, l);
            if (!load_linear(f, k, 1, dim, ly->ff1.in_proj.rows, &ly->ff1.out_proj)) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.self_attn.in_norm.scale", base, l);
            if (!load_scalar_f32(f, k, &ly->attn.in_norm.scale)) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.self_attn.in_norm.eps", base, l);
            float eps = 1e-5f;
            load_scalar_f32(f, k, &eps);
            ly->attn.in_norm.eps2 = eps * eps;
            if (ly->attn.in_norm.eps2 < 1e-12f) ly->attn.in_norm.eps2 = 1e-12f;
            snprintf(k, sizeof(k), "%s.layers.%d.self_attn.qkp_in_proj", base, l);
            if (!load_linear(f, k, 1, heads * (2 * qd + pd), dim, &ly->attn.qkp_in_proj)) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.self_attn.rel_pos.weight", base, l);
            ly->attn.rel_w = load_tensor_f32(f, k, (size_t)heads * pd * 128);
            if (!ly->attn.rel_w) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.self_attn.vg_in_proj", base, l);
            if (!load_linear(f, k, 1, 3 * heads * vd, dim, &ly->attn.vg_in_proj)) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.self_attn.weighted_mean.weights", base, l);
            ly->attn.wm_w = load_tensor_f32(f, k, (size_t)heads * vd);
            if (!ly->attn.wm_w) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.self_attn.out_proj", base, l);
            if (!load_linear(f, k, 1, dim, heads * vd, &ly->attn.out_proj)) return 0;
            ly->attn.heads = heads;
            ly->attn.qd = qd;
            ly->attn.pd = pd;
            ly->attn.vd = vd;
            if (kernel > 0) {
                ly->has_conv = 1;
                snprintf(k, sizeof(k), "%s.layers.%d.conv_module.in_proj", base, l);
                if (!load_linear(f, k, 1, 2 * dim, dim, &ly->conv.in_proj)) return 0;
                snprintf(k, sizeof(k), "%s.layers.%d.conv_module.depthwise_conv.weight", base, l);
                float *cw = load_tensor_f32(f, k, (size_t)dim * kernel);
                if (!cw) return 0;
                ly->conv.dw_w = transpose_2d(cw, dim, kernel);
                snprintf(k, sizeof(k), "%s.layers.%d.conv_module.weighted_mean.weights", base, l);
                ly->conv.wm_w = load_tensor_f32(f, k, (size_t)dim);
                if (!ly->conv.wm_w) return 0;
                snprintf(k, sizeof(k), "%s.layers.%d.conv_module.out_proj", base, l);
                if (!load_linear(f, k, 1, dim, dim, &ly->conv.out_proj)) return 0;
                ly->conv.dim = dim;
                ly->conv.kernel = kernel;
                snprintf(k, sizeof(k), "%s.layers.%d.feed_forward2.in_proj", base, l);
                if (!load_linear(f, k, 1, 0, dim, &ly->ff2.in_proj)) return 0;
                snprintf(k, sizeof(k), "%s.layers.%d.feed_forward2.out_proj", base, l);
                if (!load_linear(f, k, 1, dim, ly->ff2.in_proj.rows, &ly->ff2.out_proj)) return 0;
            }
            snprintf(k, sizeof(k), "%s.layers.%d.norm.scale", base, l);
            if (!load_scalar_f32(f, k, &ly->norm.scale)) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.norm.offset", base, l);
            if (!load_scalar_f32(f, k, &ly->norm.offset)) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.norm.ballast_rms", base, l);
            float brms = 1.0f, bfr = 0.0f;
            if (!load_scalar_f32(f, k, &brms)) return 0;
            snprintf(k, sizeof(k), "%s.layers.%d.norm.ballast_frames", base, l);
            if (!load_scalar_f32(f, k, &bfr)) return 0;
            ly->norm.ballast_frames = 100.0f * fabsf(bfr);
            ly->norm.ballast_sum = ly->norm.ballast_frames * brms * brms;
        }
    }
    if (m->zap.ds_max % out_ds != 0) return 0;
    if (!load_scalar_f32(f, "encoder.out_norm.scale", &m->zap.out_norm.scale)) return 0;
    float oeps = 1e-5f;
    load_scalar_f32(f, "encoder.out_norm.eps", &oeps);
    m->zap.out_norm.eps2 = oeps * oeps;
    if (m->zap.out_norm.eps2 < 1e-12f) m->zap.out_norm.eps2 = 1e-12f;
    return 1;
}

static tinyasr_models *build_model_from_tzf(tzf_file *f, char *err, size_t err_len) {
    int32_t arch = 0;
    cfg_get(f, "arch", &arch);
    const char *arch_txt = txt_get(f, "arch");
    int is_zap = (arch == 1 || (arch_txt && strcmp(arch_txt, "zapformer") == 0));

    int32_t n_stacks = 0, pos_dim = 0, left = 0, chunk = 0, context = 0, n_langs = 0, shared = 0, lang_size = 0;
    if (!cfg_get(f, "n_stacks", &n_stacks) || !cfg_get(f, "left_context", &left) || !cfg_get(f, "chunk", &chunk) ||
        !cfg_get(f, "context", &context) || !cfg_get(f, "n_langs", &n_langs) || !cfg_get(f, "shared", &shared) ||
        !cfg_get(f, "lang_size", &lang_size)) {
        tv_set_err(err, err_len, "model file: missing required Zipformer config");
        return NULL;
    }
    if (!is_zap && !cfg_get(f, "pos_dim", &pos_dim)) {
        tv_set_err(err, err_len, "model file: missing required Zipformer config");
        return NULL;
    }
    if (n_stacks < 1 || n_stacks > 16 || (!is_zap && (pos_dim < 2 || pos_dim > 1024)) || left < 0 || left > 1024 ||
        chunk < 1 || chunk > 512 || context < 1 || context > 16 || n_langs < 1 || n_langs > 256 || shared < 0 ||
        shared > 65536 || lang_size < 0 || lang_size > 65536 || (shared == 0 && lang_size == 0)) {
        tv_set_err(err, err_len, "model file: invalid Zipformer config");
        return NULL;
    }
    if (f->n_pieces < 1) {
        tv_set_err(err, err_len, "model file: empty vocabulary");
        return NULL;
    }

    tinyasr_models *m = (tinyasr_models *)tv_calloc(1, sizeof(*m));
    if (!m) {
        tv_set_err(err, err_len, "out of memory");
        return NULL;
    }
    if (f->src.map_owned && f->src.map) {
        m->mmap_base = f->src.map;
        m->mmap_len = f->src.map_len;
        f->src.map_owned = 0;
    }
    m->n_stacks = n_stacks;
    m->pos_dim = pos_dim;
    m->left = left;
    m->chunk = chunk;
    m->context = context;
    m->n_langs = n_langs;
    if (!is_zap) {
        m->stacks = (tv_stack *)tv_calloc((size_t)n_stacks, sizeof(tv_stack));
        if (!m->stacks) {
            tinyasr_free(m);
            tv_set_err(err, err_len, "out of memory");
            return NULL;
        }
    }
    tv_fbank_init(&m->fb);
    m->pool = tv_pool_create(1);
    if (!m->pool) {
        tinyasr_free(m);
        tv_set_err(err, err_len, "out of memory");
        return NULL;
    }

    if (is_zap) {
        if (!load_zapformer(f, m)) {
            tv_set_err(err, err_len, "model file: invalid Zapformer tensors");
            tinyasr_free(m);
            return NULL;
        }
        goto after_encoder;
    }

    for (int s = 0; s < n_stacks; s++) {
        char k[64];
        int32_t dim, nl, ds, heads, qd, pd, kernel;
        snprintf(k, sizeof(k), "encoder_dim.%d", s);
        if (!cfg_get_range(f, k, 4, 4096, &dim)) {
            tv_set_err(err, err_len, "model file: invalid Zipformer config");
            goto fail;
        }
        snprintf(k, sizeof(k), "num_encoder_layers.%d", s);
        if (!cfg_get_range(f, k, 1, 64, &nl)) {
            tv_set_err(err, err_len, "model file: invalid Zipformer config");
            goto fail;
        }
        snprintf(k, sizeof(k), "downsampling_factor.%d", s);
        if (!cfg_get_range(f, k, 1, 64, &ds)) {
            tv_set_err(err, err_len, "model file: invalid Zipformer config");
            goto fail;
        }
        snprintf(k, sizeof(k), "num_heads.%d", s);
        if (!cfg_get_range(f, k, 1, 64, &heads)) {
            tv_set_err(err, err_len, "model file: invalid Zipformer config");
            goto fail;
        }
        snprintf(k, sizeof(k), "query_head_dim.%d", s);
        if (!cfg_get_range(f, k, 1, 1024, &qd)) {
            tv_set_err(err, err_len, "model file: invalid Zipformer config");
            goto fail;
        }
        snprintf(k, sizeof(k), "pos_head_dim.%d", s);
        if (!cfg_get_range(f, k, 1, 1024, &pd)) {
            tv_set_err(err, err_len, "model file: invalid Zipformer config");
            goto fail;
        }
        snprintf(k, sizeof(k), "cnn_module_kernel.%d", s);
        if (!cfg_get_range(f, k, 1, 255, &kernel)) {
            tv_set_err(err, err_len, "model file: invalid Zipformer config");
            goto fail;
        }

        tv_stack *st = &m->stacks[s];
        st->dim = dim;
        st->ds = ds;
        st->n_layers = nl;
        st->layers = (tv_layer *)tv_calloc((size_t)nl, sizeof(tv_layer));
        if (!st->layers) {
            st->n_layers = 0;
            goto fail;
        }
        int half = kernel / 2 + 1;
        int hid = 3 * dim / 4;

        char base[128];
        snprintf(base, sizeof(base), "encoder.encoders.%d%s", s, ds == 1 ? "" : ".encoder");

        for (int l = 0; l < nl; l++) {
            tv_layer *ly = &st->layers[l];
            char p[192], sub[256];
            snprintf(p, sizeof(p), "%s.layers.%d", base, l);

            snprintf(sub, sizeof(sub), "%s.self_attn_weights.in_proj", p);
            if (!load_linear(f, sub, 1, 2 * heads * qd + heads * pd, dim, &ly->attn.in_proj)) goto fail;
            snprintf(sub, sizeof(sub), "%s.self_attn_weights.linear_pos", p);
            if (!load_linear(f, sub, 0, heads * pd, pos_dim, &ly->attn.pos)) goto fail;
            ly->attn.heads = heads;
            ly->attn.qd = qd;
            ly->attn.pd = pd;

            const char *ff_names[3] = {"feed_forward1", "feed_forward2", "feed_forward3"};
            tv_ff *ffs[3] = {&ly->ff1, &ly->ff2, &ly->ff3};
            for (int fi = 0; fi < 3; fi++) {
                snprintf(sub, sizeof(sub), "%s.%s.in_proj", p, ff_names[fi]);
                if (!load_linear(f, sub, 1, 0, dim, &ffs[fi]->inp)) goto fail;
                snprintf(sub, sizeof(sub), "%s.%s.out_proj", p, ff_names[fi]);
                if (!load_linear(f, sub, 1, dim, ffs[fi]->inp.rows, &ffs[fi]->out)) goto fail;
            }

            snprintf(sub, sizeof(sub), "%s.nonlin_attention.in_proj", p);
            if (!load_linear(f, sub, 1, 3 * hid, dim, &ly->nonlin.inp)) goto fail;
            snprintf(sub, sizeof(sub), "%s.nonlin_attention.out_proj", p);
            if (!load_linear(f, sub, 1, dim, hid, &ly->nonlin.out)) goto fail;
            ly->nonlin.hid = hid;

            const char *sa_names[2] = {"self_attn1", "self_attn2"};
            tv_self_attn *sas[2] = {&ly->sa1, &ly->sa2};
            for (int si = 0; si < 2; si++) {
                snprintf(sub, sizeof(sub), "%s.%s.in_proj", p, sa_names[si]);
                if (!load_linear(f, sub, 1, 0, dim, &sas[si]->inp)) goto fail;
                snprintf(sub, sizeof(sub), "%s.%s.out_proj", p, sa_names[si]);
                if (!load_linear(f, sub, 1, dim, sas[si]->inp.rows, &sas[si]->out)) goto fail;
                sas[si]->heads = heads;
            }

            const char *cm_names[2] = {"conv_module1", "conv_module2"};
            tv_conv_mod *cms[2] = {&ly->conv1, &ly->conv2};
            for (int ci = 0; ci < 2; ci++) {
                tv_conv_mod *cm = cms[ci];
                cm->dim = dim;
                cm->kernel = kernel;
                cm->half = half;
                snprintf(sub, sizeof(sub), "%s.%s.in_proj", p, cm_names[ci]);
                if (!load_linear(f, sub, 1, 2 * dim, dim, &cm->inp)) goto fail;
                snprintf(sub, sizeof(sub), "%s.%s.out_proj", p, cm_names[ci]);
                if (!load_linear(f, sub, 1, dim, dim, &cm->out)) goto fail;

                snprintf(sub, sizeof(sub), "%s.%s.depthwise_conv.causal_conv.weight", p, cm_names[ci]);
                float *cw = load_tensor_f32(f, sub, (size_t)dim * half);
                if (!cw) goto fail;
                cm->causal_w = transpose_2d(cw, dim, half);

                snprintf(sub, sizeof(sub), "%s.%s.depthwise_conv.causal_conv.bias", p, cm_names[ci]);
                cm->causal_b = load_tensor_f32(f, sub, (size_t)dim);
                if (!cm->causal_b) goto fail;

                snprintf(sub, sizeof(sub), "%s.%s.depthwise_conv.chunkwise_conv.weight", p, cm_names[ci]);
                float *kw = load_tensor_f32(f, sub, (size_t)dim * kernel);
                if (!kw) goto fail;
                cm->chunk_w = transpose_2d(kw, dim, kernel);

                snprintf(sub, sizeof(sub), "%s.%s.depthwise_conv.chunkwise_conv.bias", p, cm_names[ci]);
                cm->chunk_b = load_tensor_f32(f, sub, (size_t)dim);
                if (!cm->chunk_b) goto fail;

                snprintf(sub, sizeof(sub), "%s.%s.depthwise_conv.chunkwise_conv_scale", p, cm_names[ci]);
                float *sc = load_tensor_f32(f, sub, (size_t)2 * dim * kernel);
                if (!sc) goto fail;
                cm->scale = (float *)tv_malloc((size_t)2 * kernel * dim * sizeof(float));
                for (int h_ = 0; h_ < 2; h_++) {
                    for (int dd = 0; dd < dim; dd++) {
                        for (int kk = 0; kk < kernel; kk++) {
                            cm->scale[(h_ * kernel + kk) * dim + dd] = sc[(h_ * dim + dd) * kernel + kk];
                        }
                    }
                }
                free(sc);
            }

            snprintf(sub, sizeof(sub), "%s.norm", p);
            if (!load_bias_norm(f, sub, dim, &ly->norm)) goto fail;
            snprintf(sub, sizeof(sub), "%s.bypass.bypass_scale", p);
            ly->bypass = load_tensor_f32(f, sub, (size_t)dim);
            snprintf(sub, sizeof(sub), "%s.bypass_mid.bypass_scale", p);
            ly->bypass_mid = load_tensor_f32(f, sub, (size_t)dim);
            if (!ly->bypass || !ly->bypass_mid) goto fail;
        }
        if (ds > 1) {
            char sub[192];
            snprintf(sub, sizeof(sub), "encoder.encoders.%d.downsample.bias", s);
            float *db = load_tensor_f32(f, sub, (size_t)ds);
            if (!db) goto fail;
            st->down = softmax_vec(db, ds);
            free(db);
            snprintf(sub, sizeof(sub), "encoder.encoders.%d.out_combiner.bypass_scale", s);
            st->combine = load_tensor_f32(f, sub, (size_t)dim);
            if (!st->combine) goto fail;
        }
        if (dim > m->enc_dim) m->enc_dim = dim;
    }
    m->d0 = m->stacks[0].dim;

    /* encoder.downsample_output.bias */
    tzf_meta *odm = find_tensor(f, "encoder.downsample_output.bias");
    if (!odm) goto fail;
    if (meta_numel(odm) < 1 || meta_numel(odm) > 64) goto fail;
    m->out_down_len = (int)meta_numel(odm);
    float *odb = load_tensor_f32(f, "encoder.downsample_output.bias", (size_t)m->out_down_len);
    if (!odb) goto fail;
    m->out_down = softmax_vec(odb, m->out_down_len);
    free(odb);

    /* Front-end subsampling + ConvNeXt */
    if (!load_conv_linear(f, "encoder_embed.conv.0", 8, 1, &m->embed.c0)) goto fail;
    if (!load_conv_linear(f, "encoder_embed.conv.4", 32, 8, &m->embed.c1)) goto fail;
    if (!load_conv_linear(f, "encoder_embed.conv.7", TV_SUB_C3, 32, &m->embed.c2)) goto fail;
    float *dww = load_tensor_f32(f, "encoder_embed.convnext.depthwise_conv.weight", TV_SUB_C3 * 49);
    if (!dww) goto fail;
    m->embed.dw_w = transpose_2d(dww, TV_SUB_C3, 49);
    m->embed.dw_b = load_tensor_f32(f, "encoder_embed.convnext.depthwise_conv.bias", TV_SUB_C3);
    if (!m->embed.dw_b) goto fail;
    if (!load_linear(f, "encoder_embed.convnext.pointwise_conv1", 1, 0, TV_SUB_C3, &m->embed.pw1)) goto fail;
    if (!load_linear(f, "encoder_embed.convnext.pointwise_conv2", 1, TV_SUB_C3, m->embed.pw1.rows, &m->embed.pw2))
        goto fail;

    /* encoder_embed.out.weight permuted from (c, f) -> (f, c) */
    {
        int ok = TV_SUB_FW * TV_SUB_C3;
        tzf_meta *ot = find_tensor(f, "encoder_embed.out.weight");
        if (!ot || (int)ot->dims[0] != m->d0 || (int)(meta_numel(ot) / ot->dims[0]) != ok) goto fail;
        tv_linear *eo = &m->embed.out;
        eo->rows = m->d0;
        eo->cols = ok;
        eo->k_pad = ok;
        eo->group = ok;
        eo->n_groups = 1;
        if (ot->kind == 1 && ot->bits == 8 && ot->n_groups == 1) {
            uint8_t *raw = (uint8_t *)tv_malloc((size_t)m->d0 * ok);
            if (!raw || !src_read_at(&f->src, ot->raw_off, raw, (size_t)m->d0 * ok)) {
                free(raw);
                goto fail;
            }
            uint8_t *perm = (uint8_t *)tv_malloc((size_t)m->d0 * ok);
            if (!perm) {
                free(raw);
                goto fail;
            }
            for (int r = 0; r < m->d0; r++) {
                for (int p = 0; p < ok; p++) {
                    int src_p = (p % TV_SUB_C3) * TV_SUB_FW + (p / TV_SUB_C3);
                    if (src_p < 0 || src_p >= ok) {
                        free(raw);
                        free(perm);
                        goto fail;
                    }
                    perm[r * ok + p] = raw[r * ok + src_p];
                }
            }
            free(raw);
            eo->kind = TV_W_I8;
            eo->q = perm;
            eo->s = read_scales_f32(f, ot, (size_t)m->d0);
            if (!eo->s) goto fail;
        } else {
            float *raw = load_tensor_f32(f, "encoder_embed.out.weight", (size_t)m->d0 * ok);
            if (!raw) goto fail;
            float *perm = (float *)tv_malloc((size_t)m->d0 * ok * sizeof(float));
            if (!perm) {
                free(raw);
                goto fail;
            }
            for (int r = 0; r < m->d0; r++) {
                for (int p = 0; p < ok; p++) {
                    int src_p = (p % TV_SUB_C3) * TV_SUB_FW + (p / TV_SUB_C3);
                    if (src_p < 0 || src_p >= ok) {
                        free(raw);
                        free(perm);
                        goto fail;
                    }
                    perm[r * ok + p] = raw[r * ok + src_p];
                }
            }
            free(raw);
            eo->kind = TV_W_F32;
            eo->f32 = perm;
        }
        eo->bias = load_tensor_f32(f, "encoder_embed.out.bias", (size_t)m->d0);
        if (!eo->bias) goto fail;
    }
    if (!load_bias_norm(f, "encoder_embed.out_norm", m->d0, &m->embed.norm)) goto fail;

after_encoder:
    /* Languages */
    m->langs = (tv_lang_info *)tv_calloc((size_t)n_langs, sizeof(tv_lang_info));
    if (!m->langs) goto fail;
    for (int k = 0; k < n_langs; k++) {
        char key[64];
        snprintf(key, sizeof(key), "lang.%d", k);
        const char *code = txt_get(f, key);
        m->langs[k].code = tv_strdup(code ? code : "en");
        snprintf(key, sizeof(key), "lang.%d.full_stop", k);
        m->langs[k].full_stop = tv_strdup(txt_get(f, key) ? txt_get(f, key) : ".");
        snprintf(key, sizeof(key), "lang.%d.own", k);
        m->langs[k].own = tv_strdup(txt_get(f, key) ? txt_get(f, key) : "");
        snprintf(key, sizeof(key), "lang.%d.ends", k);
        m->langs[k].ends = tv_strdup(txt_get(f, key) ? txt_get(f, key) : "");
        snprintf(key, sizeof(key), "lang.%d.trim", k);
        m->langs[k].trim = tv_strdup(txt_get(f, key) ? txt_get(f, key) : "");
        snprintf(key, sizeof(key), "lang.%d.units", k);
        const char *u = txt_get(f, key);
        m->langs[k].units_mode = (u && strcmp(u, "char") == 0) ? 1 : 0;
    }

    /* Language embeddings */
    tzf_meta *let = find_tensor(f, "lang_embed.weight");
    if (!let) goto fail;
    float *le = load_tensor_f32(f, "lang_embed.weight", meta_numel(let));
    if (!le || meta_numel(let) < (size_t)n_langs * m->d0) {
        free(le);
        goto fail;
    }
    m->lang_vec = (float **)tv_calloc((size_t)n_langs, sizeof(float *));
    for (int k = 0; k < n_langs; k++) {
        m->lang_vec[k] = (float *)tv_malloc((size_t)m->d0 * sizeof(float));
        memcpy(m->lang_vec[k], le + (size_t)k * m->d0, (size_t)m->d0 * sizeof(float));
    }
    free(le);

    /* Decoder embedding */
    tzf_meta *det = find_tensor(f, "decoder.embedding.weight");
    if (!det || det->ndim < 2 || det->dims[0] == 0 || det->dims[0] > (uint32_t)INT32_MAX) goto fail;
    int dvocab = (int)det->dims[0];
    if (dvocab < 1 || meta_numel(det) % (size_t)dvocab != 0) goto fail;
    int dec_dim = (int)(meta_numel(det) / (size_t)dvocab);
    if (dec_dim < 4 || (dec_dim % 4) != 0) goto fail;
    m->dec_dim = dec_dim;
    m->dec_emb.vocab = dvocab;
    m->dec_emb.dim = dec_dim;
    if (det->kind == 1 && det->bits == 8 && det->n_groups == 1) {
        m->dec_emb.is_i8 = 1;
        m->dec_emb.q = (uint8_t *)tv_malloc((size_t)dvocab * dec_dim);
        if (!src_read_at(&f->src, det->raw_off, m->dec_emb.q, (size_t)dvocab * dec_dim)) goto fail;
        m->dec_emb.s = read_scales_f32(f, det, (size_t)dvocab);
        if (!m->dec_emb.s) goto fail;
    } else {
        m->dec_emb.is_i8 = 0;
        m->dec_emb.f32 = load_tensor_f32(f, "decoder.embedding.weight", (size_t)dvocab * dec_dim);
        if (!m->dec_emb.f32) goto fail;
    }

    /* Optional lang_dec */
    if (find_tensor(f, "lang_dec.weight")) {
        tzf_meta *ldt = find_tensor(f, "lang_dec.weight");
        float *ld = load_tensor_f32(f, "lang_dec.weight", meta_numel(ldt));
        if (ld && meta_numel(ldt) >= (size_t)n_langs * dec_dim) {
            m->has_lang_dec = 1;
            m->lang_dec = (float **)tv_calloc((size_t)n_langs, sizeof(float *));
            for (int k = 0; k < n_langs; k++) {
                m->lang_dec[k] = (float *)tv_malloc((size_t)dec_dim * sizeof(float));
                memcpy(m->lang_dec[k], ld + (size_t)k * dec_dim, (size_t)dec_dim * sizeof(float));
            }
        }
        free(ld);
    }

    /* Decoder grouped conv (packed into ((g * k + ki) * 4 + i) * 4 + l) */
    {
        int32_t conv2_k = 0;
        cfg_get(f, "dec_conv2_k", &conv2_k);
        int k1 = context;
        if (conv2_k > 1) k1 = context + 1 - conv2_k;
        if (k1 < 1) goto fail;
        float *dc_raw = load_tensor_f32(f, "decoder.conv.weight", (size_t)dec_dim * 4 * k1);
        if (!dc_raw) goto fail;
        int ng = dec_dim / 4;
        m->dec_conv_dim = dec_dim;
        m->dec_conv_k = k1;
        m->dec_conv_packed = (float *)tv_calloc((size_t)ng * k1 * 16, sizeof(float));
        for (int g = 0; g < ng; g++) {
            for (int l = 0; l < 4; l++) {
                int o = g * 4 + l;
                for (int i = 0; i < 4; i++) {
                    for (int k = 0; k < k1; k++) {
                        m->dec_conv_packed[(g * k1 + k) * 16 + i * 4 + l] = dc_raw[(o * 4 + i) * k1 + k];
                    }
                }
            }
        }
        free(dc_raw);
        if (conv2_k > 1 && find_tensor(f, "decoder.conv2_dw.weight")) {
            m->has_conv2 = 1;
            m->conv2.k2 = conv2_k;
            m->conv2.dw_w = load_tensor_f32(f, "decoder.conv2_dw.weight", (size_t)dec_dim * conv2_k);
            m->conv2.dw_b = load_tensor_f32(f, "decoder.conv2_dw.bias", (size_t)dec_dim);
            if (!m->conv2.dw_w || !m->conv2.dw_b) goto fail;
            if (!load_linear(f, "decoder.conv2_in", 1, dec_dim, dec_dim, &m->conv2.lin_in)) goto fail;
            if (!load_linear(f, "decoder.conv2_out", 0, dec_dim, dec_dim / 2, &m->conv2.lin_out)) goto fail;
            if (!load_scalar_f32(f, "decoder.conv2_gate.g", &m->conv2.gate)) goto fail;
        }
    }

    if (find_tensor(f, "decoder.lstm.weight_ih_l0")) {
        tzf_meta *bhh = find_tensor(f, "decoder.lstm.bias_hh_l0");
        if (!bhh) goto fail;
        int hidden = (int)meta_numel(bhh) / 4;
        m->lstm.hidden = hidden;
        if (!load_linear_named(f, "decoder.lstm.weight_ih_l0", NULL, 4 * hidden, dec_dim, &m->lstm.ih)) goto fail;
        float *b1 = load_tensor_f32(f, "decoder.lstm.bias_ih_l0", (size_t)4 * hidden);
        float *b2 = load_tensor_f32(f, "decoder.lstm.bias_hh_l0", (size_t)4 * hidden);
        if (!b1 || !b2) {
            free(b1);
            free(b2);
            goto fail;
        }
        m->lstm.ih.bias = (float *)tv_malloc((size_t)4 * hidden * sizeof(float));
        for (int i = 0; i < 4 * hidden; i++) m->lstm.ih.bias[i] = b1[i] + b2[i];
        free(b1);
        free(b2);
        if (!load_linear_named(f, "decoder.lstm.weight_hh_l0", NULL, 4 * hidden, hidden, &m->lstm.hh)) goto fail;
        if (!load_linear_named(f, "decoder.lstm_proj.weight", NULL, dec_dim, hidden, &m->lstm.proj)) goto fail;
        if (!load_scalar_f32(f, "decoder.lstm_gate_m.g", &m->lstm.gate)) goto fail;
        m->has_lstm = 1;
    }

    /* Joiner */
    if (!load_linear(f, "joiner.encoder_proj", 1, 0, m->enc_dim, &m->joiner.enc)) goto fail;
    m->joiner_dim = m->joiner.enc.rows;
    if (!load_linear(f, "joiner.decoder_proj", 1, m->joiner_dim, dec_dim, &m->joiner.dec)) goto fail;
    if (find_tensor(f, "joiner.duration_linear.weight")) {
        if (!load_linear(f, "joiner.duration_linear", 1, 0, m->joiner_dim, &m->dur)) goto fail;
        if (m->dur.rows >= 2) m->has_dur = 1;
    }

    /* Per-language sliced joiner output linear */
    {
        tzf_meta *jt = find_tensor(f, "joiner.output_linear.weight");
        if (!jt || jt->ndim < 1 || jt->dims[0] == 0 || jt->dims[0] > (uint32_t)INT32_MAX) {
            tv_set_err(err, err_len, "model file: empty or invalid vocabulary");
            goto fail;
        }
        int vocab = (int)jt->dims[0];
        int32_t vocab_need = shared + n_langs * lang_size;
        if (vocab < 1 || vocab_need < 1 || vocab < vocab_need || vocab > dvocab) {
            tv_set_err(err, err_len, "model file: empty or invalid vocabulary");
            goto fail;
        }
        float *jb = load_tensor_f32(f, "joiner.output_linear.bias", (size_t)vocab);
        if (!jb) goto fail;

        uint8_t *jraw = NULL;
        float *jsc = NULL;
        float *jf32 = NULL;
        int j_is_i8 = (jt->kind == 1 && jt->bits == 8 && jt->n_groups == 1);
        if (j_is_i8) {
            jraw = (uint8_t *)tv_malloc((size_t)vocab * m->joiner_dim);
            if (!src_read_at(&f->src, jt->raw_off, jraw, (size_t)vocab * m->joiner_dim)) {
                free(jraw);
                free(jb);
                goto fail;
            }
            jsc = read_scales_f32(f, jt, (size_t)vocab);
            if (!jsc) {
                free(jraw);
                free(jb);
                goto fail;
            }
        } else {
            jf32 = load_tensor_f32(f, "joiner.output_linear.weight", (size_t)vocab * m->joiner_dim);
            if (!jf32) {
                free(jb);
                goto fail;
            }
        }

        int32_t first_all_v = 1;
        cfg_get(f, "first_block_all", &first_all_v);
        int first_all = (first_all_v != 0);

        m->joiner.out = (tv_linear *)tv_calloc((size_t)n_langs, sizeof(tv_linear));
        m->joiner.out_ids = (uint32_t **)tv_calloc((size_t)n_langs, sizeof(uint32_t *));
        m->joiner.out_len = (int *)tv_calloc((size_t)n_langs, sizeof(int));

        for (int k = 0; k < n_langs; k++) {
            uint32_t *ids = (uint32_t *)tv_malloc((size_t)vocab * sizeof(uint32_t));
            int ni = 0;
            int first = (first_all || k == 0) ? (shared + lang_size) : shared;
            for (int id = 0; id < first; id++) ids[ni++] = (uint32_t)id;
            if (k != 0) {
                for (int id = shared + k * lang_size; id < shared + (k + 1) * lang_size; id++) ids[ni++] = (uint32_t)id;
            }
            /* Filter pieces containing another language's exclusive characters */
            int keep = 0;
            for (int idx = 0; idx < ni; idx++) {
                uint32_t id = ids[idx];
                const char *piece = (id < (uint32_t)f->n_pieces) ? f->pieces[id] : "";
                int forbidden = 0;
                for (int o = 0; o < n_langs && !forbidden; o++) {
                    if (o == k || !m->langs[o].own || !m->langs[o].own[0]) continue;
                    size_t p = 0;
                    while (piece[p]) {
                        uint32_t cp = utf8_decode_one(piece, &p);
                        if (str_has_char(m->langs[o].own, cp) && !str_has_char(m->langs[k].own, cp)) {
                            forbidden = 1;
                            break;
                        }
                    }
                }
                if (!forbidden) ids[keep++] = id;
            }
            ni = keep;
            if (ni < 1) {
                free(ids);
                tv_set_err(err, err_len, "model file: empty or invalid vocabulary");
                goto fail;
            }
            m->joiner.out_ids[k] = ids;
            m->joiner.out_len[k] = ni;
            tv_linear *ol = &m->joiner.out[k];
            ol->rows = ni;
            ol->cols = m->joiner_dim;
            ol->k_pad = m->joiner_dim;
            ol->group = m->joiner_dim;
            ol->n_groups = 1;
            ol->bias = (float *)tv_malloc((size_t)ni * sizeof(float));
            if (j_is_i8) {
                ol->kind = TV_W_I8;
                ol->q = (uint8_t *)tv_malloc((size_t)ni * m->joiner_dim);
                ol->s = (float *)tv_malloc((size_t)ni * sizeof(float));
                for (int j = 0; j < ni; j++) {
                    uint32_t gid = ids[j];
                    memcpy(ol->q + (size_t)j * m->joiner_dim, jraw + (size_t)gid * m->joiner_dim,
                           (size_t)m->joiner_dim);
                    ol->s[j] = jsc[gid];
                    ol->bias[j] = jb[gid];
                }
            } else {
                ol->kind = TV_W_F32;
                ol->f32 = (float *)tv_malloc((size_t)ni * m->joiner_dim * sizeof(float));
                for (int j = 0; j < ni; j++) {
                    uint32_t gid = ids[j];
                    memcpy(ol->f32 + (size_t)j * m->joiner_dim, jf32 + (size_t)gid * m->joiner_dim,
                           (size_t)m->joiner_dim * sizeof(float));
                    ol->bias[j] = jb[gid];
                }
            }
        }
        free(jraw);
        free(jsc);
        free(jf32);
        free(jb);
    }

    /* Optional end-of-turn head */
    if (find_tensor(f, "eou_head.e.0.weight")) {
        if (load_linear(f, "eou_head.e.0", 1, 0, m->enc_dim, &m->head.e)) {
            int hd = m->head.e.rows;
            m->head.hd = hd;
            m->head.pos = load_tensor_f32(f, "eou_head.pos", (size_t)TV_HEAD_K * hd);
            if (load_linear(f, "eou_head.att", 1, 1, hd, &m->head.att) &&
                load_linear(f, "eou_head.d.0", 1, 0, dec_dim, &m->head.d)) {
                m->head.dd = m->head.d.rows;
                if (load_linear(f, "eou_head.out.0", 1, 0, 2 * hd + m->head.dd, &m->head.out0) &&
                    load_linear(f, "eou_head.out.2", 1, 1, m->head.out0.rows, &m->head.out2) && m->head.pos) {
                    m->has_head = 1;
                }
            }
        }
    }

    /* Move pieces ownership */
    m->pieces = f->pieces;
    m->n_pieces = f->n_pieces;
    f->pieces = NULL;
    f->n_pieces = 0;

    const char *von = txt_get(f, "vad_on");
    const char *voff = txt_get(f, "vad_off");
    m->vad_on = von ? (float)atof(von) : 0.45f;
    m->vad_off = voff ? (float)atof(voff) : 0.25f;
    return m;

fail:
    if (err && err_len > 0 && err[0] == '\0') {
        tv_set_err(err, err_len, "model file: missing or invalid Zipformer config or tensor shape");
    }
    tinyasr_free(m);
    return NULL;
}

tinyasr_models *tv_tzf_load_file(const char *path, char *err, size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    if (!path) {
        tv_set_err(err, err_len, "model path is NULL");
        return NULL;
    }
    tzf_file tf;
    memset(&tf, 0, sizeof(tf));
#if !defined(_WIN32)
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        tv_set_err(err, err_len, "cannot open model file");
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        tv_set_err(err, err_len, "empty model file");
        return NULL;
    }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map != MAP_FAILED) {
        tf.src.mem = (const uint8_t *)map;
        tf.src.mem_len = (size_t)st.st_size;
        tf.src.total_len = (uint64_t)st.st_size;
        tf.src.map = map;
        tf.src.map_len = (size_t)st.st_size;
        tf.src.map_owned = 1;
    } else
#endif
    {
        FILE *fp = fopen(path, "rb");
        if (!fp) {
            tv_set_err(err, err_len, "cannot open model file");
            return NULL;
        }
        fseeko(fp, 0, SEEK_END);
        off_t sz = ftello(fp);
        fseeko(fp, 0, SEEK_SET);
        if (sz <= 0) {
            fclose(fp);
            tv_set_err(err, err_len, "empty model file");
            return NULL;
        }
        tf.src.fp = fp;
        tf.src.total_len = (uint64_t)sz;
    }
    tinyasr_models *m = NULL;
    if (parse_tzf_header(&tf, err, err_len)) {
        m = build_model_from_tzf(&tf, err, err_len);
    }
    tzf_close(&tf);
    return m;
}

tinyasr_models *tv_tzf_load_mem(const uint8_t *buf, size_t len, char *err, size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    if (!buf || len == 0) {
        tv_set_err(err, err_len, "model buffer is empty");
        return NULL;
    }
    tzf_file tf;
    memset(&tf, 0, sizeof(tf));
    tf.src.mem = buf;
    tf.src.mem_len = len;
    tf.src.total_len = (uint64_t)len;
    tinyasr_models *m = NULL;
    if (parse_tzf_header(&tf, err, err_len)) {
        m = build_model_from_tzf(&tf, err, err_len);
    }
    tzf_close(&tf);
    return m;
}

int tv_find_lang(const tinyasr_models *m, const char *lang, char *err, size_t err_len) {
    if (!m || !lang || !lang[0]) {
        tv_set_err(err, err_len, "exactly one language code is required");
        return -1;
    }
    if (strchr(lang, ',')) {
        tv_set_err(err, err_len, "pass exactly one language code (lists are not supported)");
        return -1;
    }
    for (int i = 0; i < m->n_langs; i++) {
        if (strcasecmp(m->langs[i].code, lang) == 0) return i;
    }
    /* Match base subtag (e.g. "en" matches "en-US") */
    size_t len = strlen(lang);
    for (int i = 0; i < m->n_langs; i++) {
        if (strncasecmp(m->langs[i].code, lang, len) == 0 && m->langs[i].code[len] == '-') return i;
    }
    tv_set_err(err, err_len, "requested language is not in this model");
    return -1;
}

void tinyasr_free(tinyasr_models *m) {
    if (!m) return;
    tv_linear_free(&m->embed.c0);
    tv_linear_free(&m->embed.c1);
    tv_linear_free(&m->embed.c2);
    free(m->embed.dw_w);
    free(m->embed.dw_b);
    tv_linear_free(&m->embed.pw1);
    tv_linear_free(&m->embed.pw2);
    tv_linear_free(&m->embed.out);
    free(m->embed.norm.bias);

    for (int s = 0; m->stacks && s < m->n_stacks; s++) {
        tv_stack *st = &m->stacks[s];
        for (int l = 0; st->layers && l < st->n_layers; l++) {
            tv_layer *ly = &st->layers[l];
            tv_linear_free(&ly->attn.in_proj);
            tv_linear_free(&ly->attn.pos);
            tv_linear_free(&ly->ff1.inp);
            tv_linear_free(&ly->ff1.out);
            tv_linear_free(&ly->ff2.inp);
            tv_linear_free(&ly->ff2.out);
            tv_linear_free(&ly->ff3.inp);
            tv_linear_free(&ly->ff3.out);
            tv_linear_free(&ly->nonlin.inp);
            tv_linear_free(&ly->nonlin.out);
            tv_linear_free(&ly->sa1.inp);
            tv_linear_free(&ly->sa1.out);
            tv_linear_free(&ly->sa2.inp);
            tv_linear_free(&ly->sa2.out);
            tv_conv_mod *cms[2] = {&ly->conv1, &ly->conv2};
            for (int c = 0; c < 2; c++) {
                tv_linear_free(&cms[c]->inp);
                free(cms[c]->causal_w);
                free(cms[c]->causal_b);
                free(cms[c]->chunk_w);
                free(cms[c]->chunk_b);
                free(cms[c]->scale);
                tv_linear_free(&cms[c]->out);
            }
            free(ly->norm.bias);
            free(ly->bypass);
            free(ly->bypass_mid);
        }
        free(st->layers);
        free(st->down);
        free(st->combine);
    }
    free(m->stacks);
    free(m->out_down);

    if (m->lang_vec) {
        for (int k = 0; k < m->n_langs; k++) free(m->lang_vec[k]);
        free(m->lang_vec);
    }
    if (m->lang_dec) {
        for (int k = 0; k < m->n_langs; k++) free(m->lang_dec[k]);
        free(m->lang_dec);
    }
    free(m->dec_emb.q);
    free(m->dec_emb.s);
    free(m->dec_emb.f32);
    free(m->dec_conv_packed);

    if (m->is_zap) tv_zap_free(&m->zap);
    if (m->has_dur) tv_linear_free(&m->dur);
    if (m->has_lstm) {
        tv_linear_free(&m->lstm.ih);
        tv_linear_free(&m->lstm.hh);
        tv_linear_free(&m->lstm.proj);
    }
    if (m->has_conv2) {
        free(m->conv2.dw_w);
        free(m->conv2.dw_b);
        tv_linear_free(&m->conv2.lin_in);
        tv_linear_free(&m->conv2.lin_out);
    }

    tv_linear_free(&m->joiner.enc);
    tv_linear_free(&m->joiner.dec);
    if (m->joiner.out) {
        for (int k = 0; k < m->n_langs; k++) {
            tv_linear_free(&m->joiner.out[k]);
            free(m->joiner.out_ids[k]);
        }
        free(m->joiner.out);
        free(m->joiner.out_ids);
        free(m->joiner.out_len);
    }

    if (m->has_head) {
        tv_linear_free(&m->head.e);
        free(m->head.pos);
        tv_linear_free(&m->head.att);
        tv_linear_free(&m->head.d);
        tv_linear_free(&m->head.out0);
        tv_linear_free(&m->head.out2);
    }
    if (m->pieces) {
        for (int i = 0; i < m->n_pieces; i++) free(m->pieces[i]);
        free(m->pieces);
    }
    if (m->langs) {
        for (int k = 0; k < m->n_langs; k++) {
            free(m->langs[k].code);
            free(m->langs[k].full_stop);
            free(m->langs[k].quote_open);
            free(m->langs[k].quote_close);
            free(m->langs[k].own);
            free(m->langs[k].ends);
            free(m->langs[k].trim);
        }
        free(m->langs);
    }
    tv_fbank_free(&m->fb);
    tv_pool_destroy(m->pool);
#if !defined(_WIN32)
    if (m->mmap_base && m->mmap_base != MAP_FAILED) munmap(m->mmap_base, m->mmap_len);
#endif
    free(m);
}
