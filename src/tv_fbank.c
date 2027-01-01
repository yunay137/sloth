#include "tv_internal.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double mel_scale(double f) { return 1127.0 * log(1.0 + f / 700.0); }

void tv_fbank_init(tv_fbank *fb) {
    memset(fb, 0, sizeof(*fb));
    for (int i = 0; i < TV_FBANK_LEN; i++) {
        double v = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)(TV_FBANK_LEN - 1));
        fb->window[i] = (float)pow(v, 0.85);
    }
    double lo = mel_scale(20.0);
    double hi = mel_scale(8000.0 - 400.0);
    double delta = (hi - lo) / (double)(TV_FBANK_BINS + 1);
    for (int b = 0; b < TV_FBANK_BINS; b++) {
        double l = lo + (double)b * delta;
        double c = lo + (double)(b + 1) * delta;
        double r = lo + (double)(b + 2) * delta;
        int first = -1, count = 0;
        float tmp[TV_FBANK_FFT / 2];
        for (int i = 0; i < TV_FBANK_FFT / 2; i++) {
            double m = mel_scale((double)i * (double)TV_SAMPLE_RATE / (double)TV_FBANK_FFT);
            if (m > l && m < r) {
                if (first < 0) first = i;
                tmp[count++] = (float)(m <= c ? (m - l) / (c - l) : (r - m) / (r - c));
            }
        }
        fb->mel_first[b] = first < 0 ? 0 : first;
        fb->mel_len[b] = count;
        fb->mel_w[b] = (float *)tv_malloc((size_t)count * sizeof(float));
        if (fb->mel_w[b] && count > 0) memcpy(fb->mel_w[b], tmp, (size_t)count * sizeof(float));
    }
    for (int k = 0; k < TV_FBANK_FFT / 2; k++) {
        double a = -2.0 * M_PI * (double)k / (double)TV_FBANK_FFT;
        fb->tw_re[k] = (float)cos(a);
        fb->tw_im[k] = (float)sin(a);
    }
}

void tv_fbank_free(tv_fbank *fb) {
    if (!fb) return;
    for (int b = 0; b < TV_FBANK_BINS; b++) {
        free(fb->mel_w[b]);
        fb->mel_w[b] = NULL;
    }
}

size_t tv_fbank_num_frames(size_t n_samples) { return (n_samples + TV_FBANK_SHIFT / 2) / TV_FBANK_SHIFT; }

size_t tv_fbank_num_ready(size_t n_samples) {
    if (n_samples < 280) return 0;
    return (n_samples - 280) / TV_FBANK_SHIFT + 1;
}

static void fft_half(const tv_fbank *fb, float *re, float *im) {
    const int H = TV_FBANK_FFT / 2;
    int j = 0;
    for (int i = 1; i < H; i++) {
        int bit = H >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if (i < j) {
            float tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            float ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    for (int len = 2; len <= H; len <<= 1) {
        int step = TV_FBANK_FFT / len;
        int half = len >> 1;
        for (int s = 0; s < H; s += len) {
            for (int k = 0; k < half; k++) {
                float c = fb->tw_re[k * step];
                float d = fb->tw_im[k * step];
                int a = s + k;
                int b = a + half;
                float xr = re[b] * c - im[b] * d;
                float xi = re[b] * d + im[b] * c;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
    }
}

void tv_fbank_frame(const tv_fbank *fb, const float *x, size_t len, size_t off, size_t frame_idx, float *out80) {
    ptrdiff_t n = (ptrdiff_t)(off + len);
    ptrdiff_t start = (ptrdiff_t)(frame_idx * TV_FBANK_SHIFT) + (TV_FBANK_SHIFT / 2) - (TV_FBANK_LEN / 2);
    float w[TV_FBANK_LEN];
    if (start >= (ptrdiff_t)off && (size_t)(start + TV_FBANK_LEN) <= off + len) {
        memcpy(w, x + ((size_t)start - off), TV_FBANK_LEN * sizeof(float));
    } else {
        for (int j = 0; j < TV_FBANK_LEN; j++) {
            ptrdiff_t s = start + j;
            while (s < 0 || s >= n) {
                s = s < 0 ? -s - 1 : 2 * n - 1 - s;
            }
            w[j] = x[(size_t)s - off];
        }
    }
    float mean = 0.0f;
    for (int j = 0; j < TV_FBANK_LEN; j++) mean += w[j];
    mean *= (1.0f / (float)TV_FBANK_LEN);
    for (int j = 0; j < TV_FBANK_LEN; j++) w[j] -= mean;
    for (int j = TV_FBANK_LEN - 1; j >= 1; j--) w[j] -= 0.97f * w[j - 1];
    w[0] -= 0.97f * w[0];

    const int H = TV_FBANK_FFT / 2;
    float re[TV_FBANK_FFT / 2];
    float im[TV_FBANK_FFT / 2];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    for (int k = 0; k < TV_FBANK_LEN / 2; k++) {
        re[k] = w[2 * k] * fb->window[2 * k];
        im[k] = w[2 * k + 1] * fb->window[2 * k + 1];
    }
    fft_half(fb, re, im);

    float powspec[TV_FBANK_FFT / 2];
    float x0 = re[0] + im[0];
    powspec[0] = x0 * x0;
    for (int k = 1; k < H / 2; k++) {
        int nk = H - k;
        float zr = re[k], zi = im[k];
        float znr = re[nk], zni = im[nk];
        float er = 0.5f * (zr + znr), ei = 0.5f * (zi - zni);
        float or_ = 0.5f * (zi + zni), oi = 0.5f * (znr - zr);
        float c = fb->tw_re[k], s = fb->tw_im[k];
        float tr = or_ * c - oi * s;
        float ti = or_ * s + oi * c;
        float ar = er + tr, ai = ei + ti;
        float br = er - tr, bi = ti - ei;
        powspec[k] = ar * ar + ai * ai;
        powspec[nk] = br * br + bi * bi;
    }
    int q = H / 2;
    powspec[q] = re[q] * re[q] + im[q] * im[q];

    const float eps = 1.19209290e-07f;
    for (int b = 0; b < TV_FBANK_BINS; b++) {
        float e = 0.0f;
        int f0 = fb->mel_first[b];
        int cnt = fb->mel_len[b];
        const float *mw = fb->mel_w[b];
        for (int j = 0; j < cnt; j++) e += mw[j] * powspec[f0 + j];
        out80[b] = logf(e > eps ? e : eps);
    }
}

typedef struct {
    const tv_fbank *fb;
    const float *x;
    size_t len;
    size_t off;
    size_t lo;
    size_t hi;
    float *out;
} fb_task_ctx;

static void fbank_block_task(void *vctx, size_t blk) {
    const fb_task_ctx *c = (const fb_task_ctx *)vctx;
    size_t f0 = c->lo + blk * 64;
    size_t f1 = f0 + 64;
    if (f1 > c->hi) f1 = c->hi;
    for (size_t f = f0; f < f1; f++) {
        tv_fbank_frame(c->fb, c->x, c->len, c->off, f, c->out + (f - c->lo) * TV_FBANK_BINS);
    }
}

void tv_fbank_frames(const tv_fbank *fb, const float *x, size_t len, size_t off, size_t lo, size_t hi, float *out,
                     tv_pool *pool) {
    if (hi <= lo) return;
    size_t count = hi - lo;
    size_t n_blocks = (count + 63) / 64;
    fb_task_ctx ctx = {fb, x, len, off, lo, hi, out};
    tv_pool_run(pool, n_blocks, count * 10000, fbank_block_task, &ctx);
}
