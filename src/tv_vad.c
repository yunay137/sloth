#include "tv_internal.h"

void tv_vad_init(tv_vad *v, float on_thresh, float off_thresh) {
    v->noise_floor = 0.0025f;
    v->smooth_energy = 0.0f;
    v->on_thresh = on_thresh > 0.0f ? on_thresh : 0.45f;
    v->off_thresh = off_thresh > 0.0f ? off_thresh : 0.25f;
    v->speech_frames = 0;
    v->sil_frames = 0;
    v->in_speech = 0;
}

float tv_vad_process(tv_vad *v, const float *pcm, size_t n) {
    if (!v || !pcm || n == 0) return 0.0f;
    float e = 0.0f;
    int zc = 0;
    for (size_t i = 0; i < n; i++) {
        float s = pcm[i];
        e += s * s;
        if (i > 0 && ((pcm[i - 1] >= 0.0f && s < 0.0f) || (pcm[i - 1] < 0.0f && s >= 0.0f))) zc++;
    }
    float rms = sqrtf(e / (float)n);
    float zcr = (float)zc / (float)n;

    if (!v->in_speech) {
        if (rms < v->noise_floor * 2.5f) {
            v->noise_floor = 0.96f * v->noise_floor + 0.04f * (rms > 1e-4f ? rms : 1e-4f);
        } else {
            v->noise_floor = 0.998f * v->noise_floor + 0.002f * rms;
        }
    }
    v->smooth_energy = 0.65f * v->smooth_energy + 0.35f * rms;

    float snr = v->smooth_energy / (v->noise_floor + 1e-4f);
    float zcr_penalty = zcr > 0.35f ? 0.5f : 1.0f;
    float prob = tv_sigmoid((snr - 3.2f) * 1.1f) * zcr_penalty;
    if (v->smooth_energy < 0.006f) prob *= 0.2f;

    if (prob >= v->on_thresh) {
        v->speech_frames++;
        v->sil_frames = 0;
        if (v->speech_frames >= 2) v->in_speech = 1;
    } else if (prob <= v->off_thresh) {
        v->sil_frames++;
        v->speech_frames = 0;
        if (v->sil_frames >= 12) v->in_speech = 0;
    }
    return prob;
}
