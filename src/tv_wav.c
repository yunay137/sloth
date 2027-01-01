#include "tv_internal.h"

static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int wav_format_supported(uint16_t fmt, uint16_t bps) {
    if (fmt == 1 && (bps == 8 || bps == 16 || bps == 32)) return 1;
    if (fmt == 3 && bps == 32) return 1;
    return 0;
}

/* Minimal dependency-free WAV loader -> mono 16 kHz float32 [-1, 1] */
float *tv_load_wav_16k(const char *path, size_t *out_n) {
    if (out_n) *out_n = 0;
    if (!path) {
        fprintf(stderr, "error: audio path is NULL\n");
        return NULL;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "error: cannot open audio '%s'\n", path);
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 44) {
        fclose(fp);
        fprintf(stderr, "error: wav too small\n");
        return NULL;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        fprintf(stderr, "error: cannot read audio '%s'\n", path);
        return NULL;
    }
    fclose(fp);
    if (memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) {
        free(buf);
        fprintf(stderr, "error: not a RIFF/WAVE file\n");
        return NULL;
    }

    uint16_t fmt = 0, ch = 0, bps = 0;
    uint32_t sr = 0;
    const uint8_t *data = NULL;
    uint32_t data_len = 0;

    size_t pos = 12;
    while (pos + 8 <= (size_t)sz) {
        uint32_t clen = rd_u32(buf + pos + 4);
        const uint8_t *cb = buf + pos + 8;
        if (clen > (size_t)sz - pos - 8) break;
        if (memcmp(buf + pos, "fmt ", 4) == 0 && clen >= 16) {
            fmt = rd_u16(cb);
            ch = rd_u16(cb + 2);
            sr = rd_u32(cb + 4);
            bps = rd_u16(cb + 14);
        } else if (memcmp(buf + pos, "data", 4) == 0) {
            data = cb;
            data_len = clen;
        }
        pos += 8 + clen + (clen & 1);
    }
    if (!data || ch == 0 || sr == 0 || !wav_format_supported(fmt, bps)) {
        free(buf);
        fprintf(stderr,
                "error: unsupported WAV format (fmt=%u ch=%u sr=%u bps=%u); "
                "supported: PCM 8/16/32-bit or IEEE float 32-bit\n",
                fmt, ch, sr, bps);
        return NULL;
    }

    size_t bytes_per_sample = (size_t)(bps / 8);
    size_t frame_bytes = bytes_per_sample * (size_t)ch;
    size_t n_frames = frame_bytes ? (size_t)data_len / frame_bytes : 0;
    float *mono = (float *)tv_malloc((n_frames ? n_frames : 1) * sizeof(float));
    if (!mono) {
        free(buf);
        fprintf(stderr, "error: out of memory decoding WAV\n");
        return NULL;
    }
    for (size_t i = 0; i < n_frames; i++) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < ch; c++) {
            const uint8_t *p = data + (i * (size_t)ch + c) * bytes_per_sample;
            float v = 0.0f;
            if (fmt == 1 && bps == 16) {
                int16_t s = (int16_t)rd_u16(p);
                v = (float)s / 32768.0f;
            } else if (fmt == 1 && bps == 32) {
                int32_t s = (int32_t)rd_u32(p);
                v = (float)((double)s / 2147483648.0);
            } else if (fmt == 3 && bps == 32) {
                memcpy(&v, p, 4);
            } else if (fmt == 1 && bps == 8) {
                v = ((float)p[0] - 128.0f) / 128.0f;
            }
            acc += v;
        }
        mono[i] = acc / (float)ch;
    }
    free(buf);

    if (sr == 16000) {
        if (out_n) *out_n = n_frames;
        return mono;
    }
    if (n_frames == 0) {
        if (out_n) *out_n = 0;
        return mono;
    }
    /* Fast linear resample to 16 kHz */
    size_t out_len = (size_t)((double)n_frames * 16000.0 / (double)sr);
    float *res = (float *)tv_malloc((out_len ? out_len : 1) * sizeof(float));
    if (!res) {
        free(mono);
        fprintf(stderr, "error: out of memory resampling WAV\n");
        return NULL;
    }
    double ratio = (double)sr / 16000.0;
    for (size_t i = 0; i < out_len; i++) {
        double src = (double)i * ratio;
        size_t i0 = (size_t)src;
        double frac = src - (double)i0;
        if (i0 + 1 < n_frames) {
            res[i] = (float)((1.0 - frac) * mono[i0] + frac * mono[i0 + 1]);
        } else {
            res[i] = mono[n_frames - 1];
        }
    }
    free(mono);
    if (out_n) *out_n = out_len;
    return res;
}
