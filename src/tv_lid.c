#include "tv_internal.h"

#include <stdio.h>
#include <string.h>

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int tinyvoice_lid_probe(const uint8_t *buf, size_t len, tinyvoice_lid_info *out, char *err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    if (!buf || !out) {
        tv_set_err(err, err_len, "lid probe: missing argument");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (len < 28 || memcmp(buf, "TLID", 4) != 0) {
        tv_set_err(err, err_len, "lid probe: not a TLID model");
        return 0;
    }
    uint32_t ver = rd_u32(buf + 4);
    if (ver != 1) {
        tv_set_err(err, err_len, "lid probe: unsupported TLID version");
        return 0;
    }
    out->n_mels = rd_u32(buf + 8);
    out->dim = rd_u32(buf + 12);
    out->heads = rd_u32(buf + 16);
    out->n_layers = rd_u32(buf + 20);
    uint32_t n_langs = rd_u32(buf + 24);
    if (out->heads == 0 || out->dim % out->heads != 0 || out->n_layers == 0 || out->n_layers > 64 || out->n_mels < 1 ||
        out->n_mels > 1024 || out->dim > 8192 || n_langs < 1 || n_langs > 256) {
        tv_set_err(err, err_len, "lid probe: bad TLID header");
        return 0;
    }
    size_t pos = 28 + (size_t)out->n_layers * 4;
    if (pos > len) {
        tv_set_err(err, err_len, "lid probe: truncated TLID header");
        return 0;
    }
    for (uint32_t i = 0; i < n_langs; i++) {
        if (pos >= len) {
            tv_set_err(err, err_len, "lid probe: truncated language table");
            return 0;
        }
        uint8_t ln = buf[pos++];
        if (pos + ln > len) {
            tv_set_err(err, err_len, "lid probe: truncated language code");
            return 0;
        }
        if (out->n_langs < 128) {
            size_t copy = ln;
            /* Codes may carry sister languages after a NUL. */
            for (size_t k = 0; k < ln; k++) {
                if (buf[pos + k] == 0) {
                    copy = k;
                    break;
                }
            }
            if (copy >= sizeof(out->langs[0])) copy = sizeof(out->langs[0]) - 1;
            memcpy(out->langs[out->n_langs], buf + pos, copy);
            out->langs[out->n_langs][copy] = '\0';
            out->n_langs++;
        }
        pos += ln;
    }
    out->bytes = len;
    return 1;
}

int tinyvoice_lid_probe_file(const char *path, tinyvoice_lid_info *out, char *err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    if (!path) {
        tv_set_err(err, err_len, "lid probe: path is NULL");
        return 0;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        tv_set_err(err, err_len, "lid probe: cannot open file");
        return 0;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        tv_set_err(err, err_len, "lid probe: seek failed");
        return 0;
    }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 32 * 1024 * 1024) {
        fclose(fp);
        tv_set_err(err, err_len, "lid probe: invalid file size");
        return 0;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)tv_malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        tv_set_err(err, err_len, "lid probe: read failed");
        return 0;
    }
    fclose(fp);
    int ok = tinyvoice_lid_probe(buf, (size_t)sz, out, err, err_len);
    free(buf);
    return ok;
}

int tinyvoice_lid_has_lang(const tinyvoice_lid_info *info, const char *code) {
    if (!info || !code) return 0;
    for (int i = 0; i < info->n_langs; i++) {
        if (strcmp(info->langs[i], code) == 0) return 1;
    }
    return 0;
}
