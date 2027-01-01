#include "tv_internal.h"

void tv_vad_init(tv_vad *v, float on_thresh, float off_thresh) {
    v->noise_floor = 0.0005f;
    v->smooth_energy = 0.0f;
    v->on_thresh = on_thresh > 0.0f ? on_thresh : 0.45f;
    v->off_thresh = off_thresh > 0.0f ? off_thresh : 0.25f;
    v->speech_frames = 0;
    v->sil_frames = 0;
    v->in_speech = 0;
    v->aggressiveness = 1;
}

void tv_vad_set_aggressiveness(tv_vad *v, int level) {
    if (!v) return;
    if (level < 0) level = 0;
    if (level > 2) level = 2;
    v->aggressiveness = level;
}

float tv_vad_process(tv_vad *v, const float *pcm, size_t n) {
    if (!v || !pcm || n == 0) return 0.0f;
    float e = 0.0f;
    float peak = 0.0f;
    int zc = 0;
    for (size_t i = 0; i < n; i++) {
        float s = pcm[i];
        float a = s < 0.0f ? -s : s;
        if (a > peak) peak = a;
        e += s * s;
        if (i > 0 && ((pcm[i - 1] >= 0.0f && s < 0.0f) || (pcm[i - 1] < 0.0f && s >= 0.0f))) zc++;
    }
    float rms = sqrtf(e / (float)n);
    float zcr = (float)zc / (float)n;

    /* Fast downward adaptation to quiet rooms; slow upward tracking of steady background noise
     * (fans, traffic) so quiet voices still clear the SNR threshold. */
    if (!v->in_speech) {
        if (rms < v->noise_floor) {
            v->noise_floor = 0.85f * v->noise_floor + 0.15f * (rms > 5e-5f ? rms : 5e-5f);
        } else if (rms < v->noise_floor * 2.2f) {
            v->noise_floor = 0.96f * v->noise_floor + 0.04f * rms;
        } else {
            v->noise_floor = 0.998f * v->noise_floor + 0.002f * rms;
        }
    }
    v->smooth_energy = 0.65f * v->smooth_energy + 0.35f * rms;

    float snr_bias = (v->aggressiveness == 0) ? 2.4f : (v->aggressiveness == 2 ? 3.8f : 3.0f);
    float min_energy = (v->aggressiveness == 0) ? 0.00025f : (v->aggressiveness == 2 ? 0.0012f : 0.00045f);
    int hangover = (v->aggressiveness == 2) ? 8 : (v->aggressiveness == 0 ? 15 : 12);

    float snr = v->smooth_energy / (v->noise_floor + 5e-5f);
    float zcr_penalty = zcr > 0.38f ? 0.5f : 1.0f;
    float prob = tv_sigmoid((snr - snr_bias) * 1.15f) * zcr_penalty;
    if (peak < 0.0002f || v->smooth_energy < min_energy) prob *= 0.15f;

    if (prob >= v->on_thresh) {
        v->speech_frames++;
        v->sil_frames = 0;
        if (v->speech_frames >= 2) v->in_speech = 1;
    } else if (prob <= v->off_thresh) {
        v->sil_frames++;
        v->speech_frames = 0;
        if (v->sil_frames >= hangover) v->in_speech = 0;
    }
    return prob;
}
