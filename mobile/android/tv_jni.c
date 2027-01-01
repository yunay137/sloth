#include "tinyasr.h"
#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define TV_JNI_NEON 1
#elif defined(__AVX2__)
  #include <immintrin.h>
  #define TV_JNI_AVX2 1
#endif

static void convert_pcm16_to_f32(const int16_t *src, float *dst, int count) {
    const float scale = 1.0f / 32768.0f;
    int i = 0;
#if defined(TV_JNI_NEON)
    const float32x4_t vscale = vdupq_n_f32(scale);
    for (; i + 8 <= count; i += 8) {
        int16x8_t s16 = vld1q_s16(src + i);
        vst1q_f32(dst + i + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))), vscale));
        vst1q_f32(dst + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vscale));
    }
#elif defined(TV_JNI_AVX2)
    const __m256 vscale = _mm256_set1_ps(scale);
    for (; i + 8 <= count; i += 8) {
        __m256i i32 = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(src + i)));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_cvtepi32_ps(i32), vscale));
    }
#endif
    for (; i < count; i++) dst[i] = (float)src[i] * scale;
}

JNIEXPORT jint JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeApiVersion(JNIEnv *env, jobject thiz) {
    (void)env; (void)thiz;
    return (jint)tinyasr_version();
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeBackendName(JNIEnv *env, jobject thiz) {
    (void)thiz;
    return (*env)->NewStringUTF(env, tinyvoice_backend_name());
}

JNIEXPORT jlong JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeLoad(JNIEnv *env, jobject thiz, jstring model_path, jint threads) {
    (void)thiz;
    if (!model_path) return 0;
    const char *path = (*env)->GetStringUTFChars(env, model_path, NULL);
    char err[256] = {0};
    tinyasr_models *m = tinyasr_load_file(path, NULL, err, sizeof(err));
    (*env)->ReleaseStringUTFChars(env, model_path, path);
    if (m && threads > 1) tinyasr_set_threads(m, (uint32_t)threads);
    return (jlong)(intptr_t)m;
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeFree(JNIEnv *env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    tinyasr_free((tinyasr_models *)(intptr_t)handle);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSetThreads(JNIEnv *env, jobject thiz, jlong handle, jint threads) {
    (void)env; (void)thiz;
    tinyasr_models *m = (tinyasr_models *)(intptr_t)handle;
    if (m && threads >= 1) tinyasr_set_threads(m, (uint32_t)threads);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSetPowerMode(JNIEnv *env, jobject thiz, jlong handle, jint mode) {
    (void)env; (void)thiz;
    tinyasr_models *m = (tinyasr_models *)(intptr_t)handle;
    if (m) tinyvoice_set_power_mode(m, (int)mode);
}

JNIEXPORT jlong JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionNew(JNIEnv *env, jobject thiz, jlong handle, jstring lang, jint beam, jboolean low_cpu) {
    (void)thiz;
    if (!handle || !lang) return 0;
    const char *l = (*env)->GetStringUTFChars(env, lang, NULL);
    char err[256] = {0};
    tinyasr_session *s = tinyasr_session_new((tinyasr_models *)(intptr_t)handle, l, NULL, (uint32_t)beam, low_cpu ? 1 : 0, err, sizeof(err));
    if (s) {
        tinyvoice_session_set_instant(s, low_cpu ? 0u : 80u);
        tinyvoice_session_set_vad_skip(s, 1);
    }
    (*env)->ReleaseStringUTFChars(env, lang, l);
    return (jlong)(intptr_t)s;
}

JNIEXPORT jlong JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeLoad(JNIEnv *env, jobject thiz, jstring model_path, jint threads) {
    return Java_dev_tinyvoice_TinyVoiceTranscriber_nativeLoad(env, thiz, model_path, threads);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeFree(JNIEnv *env, jobject thiz, jlong handle) {
    Java_dev_tinyvoice_TinyVoiceTranscriber_nativeFree(env, thiz, handle);
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeBackendName(JNIEnv *env, jobject thiz) {
    return Java_dev_tinyvoice_TinyVoiceTranscriber_nativeBackendName(env, thiz);
}

JNIEXPORT jintArray JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeCpuInfo(JNIEnv *env, jobject thiz) {
    (void)thiz;
    tinyvoice_cpu_info info;
    tinyvoice_detect_cpu(&info);
    jint vals[8];
    vals[0] = (jint)info.cpu_cores;
    vals[1] = (jint)info.big_cores;
    vals[2] = (jint)info.max_khz;
    vals[3] = (jint)info.simd_flags;
    vals[4] = (jint)info.recommended_tier;
    vals[5] = (jint)info.recommended_threads;
    vals[6] = (jint)info.recommended_beam;
    vals[7] = (jint)info.recommended_instant_ms;
    jintArray arr = (*env)->NewIntArray(env, 8);
    if (arr) (*env)->SetIntArrayRegion(env, arr, 0, 8, vals);
    return arr;
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeCpuArch(JNIEnv *env, jobject thiz) {
    (void)thiz;
    tinyvoice_cpu_info info;
    tinyvoice_detect_cpu(&info);
    return (*env)->NewStringUTF(env, info.arch);
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeItn(JNIEnv *env, jobject thiz, jstring lang, jstring text) {
    (void)thiz;
    if (!text) return NULL;
    const char *t = (*env)->GetStringUTFChars(env, text, NULL);
    if (!t) return NULL;
    const char *l = lang ? (*env)->GetStringUTFChars(env, lang, NULL) : NULL;
    size_t len = strlen(t);
    size_t cap = len * 2u + 64u;
    if (cap < 512u) cap = 512u;
    char *out = (char *)malloc(cap);
    jstring res = NULL;
    if (out) {
        int n = tinyvoice_itn(l, t, out, cap);
        res = (*env)->NewStringUTF(env, n >= 0 ? out : t);
        free(out);
    } else {
        res = (*env)->NewStringUTF(env, t);
    }
    if (l) (*env)->ReleaseStringUTFChars(env, lang, l);
    (*env)->ReleaseStringUTFChars(env, text, t);
    return res;
}

JNIEXPORT jint JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeLangCount(JNIEnv *env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    return (jint)tinyasr_lang_count((tinyasr_models *)(intptr_t)handle);
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeLang(JNIEnv *env, jobject thiz, jlong handle, jint index) {
    (void)thiz;
    const char *lang = tinyasr_lang((tinyasr_models *)(intptr_t)handle, (uint32_t)index);
    return lang ? (*env)->NewStringUTF(env, lang) : NULL;
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetInstant(JNIEnv *env, jobject thiz, jlong session, jint hop_ms) {
    (void)env; (void)thiz;
    tinyvoice_session_set_instant((tinyasr_session *)(intptr_t)session, hop_ms > 0 ? (uint32_t)hop_ms : 0u);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetVadSkip(JNIEnv *env, jobject thiz, jlong session, jboolean enabled) {
    (void)env; (void)thiz;
    tinyvoice_session_set_vad_skip((tinyasr_session *)(intptr_t)session, enabled ? 1 : 0);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetAutoCommit(JNIEnv *env, jobject thiz, jlong session, jboolean enabled) {
    (void)env; (void)thiz;
    tinyvoice_session_set_auto_commit((tinyasr_session *)(intptr_t)session, enabled ? 1 : 0);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetMaxUtteranceMs(JNIEnv *env, jobject thiz, jlong session, jint max_ms) {
    (void)env; (void)thiz;
    tinyvoice_session_set_max_utterance_ms((tinyasr_session *)(intptr_t)session, max_ms > 0 ? (uint32_t)max_ms : 0u);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetVadAggressiveness(JNIEnv *env, jobject thiz, jlong session, jint level) {
    (void)env; (void)thiz;
    tinyvoice_session_set_vad_aggressiveness((tinyasr_session *)(intptr_t)session, (int)level);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetContext(
    JNIEnv *env, jobject thiz, jlong session, jstring title, jstring description, jstring caption, jfloat score) {
    (void)thiz;
    tinyasr_session *s = (tinyasr_session *)(intptr_t)session;
    if (!s) return;
    const char *ct = title ? (*env)->GetStringUTFChars(env, title, NULL) : NULL;
    const char *cd = description ? (*env)->GetStringUTFChars(env, description, NULL) : NULL;
    const char *cc = caption ? (*env)->GetStringUTFChars(env, caption, NULL) : NULL;
    tinyasr_session_set_context(s, ct, cd, cc, (float)score);
    if (ct) (*env)->ReleaseStringUTFChars(env, title, ct);
    if (cd) (*env)->ReleaseStringUTFChars(env, description, cd);
    if (cc) (*env)->ReleaseStringUTFChars(env, caption, cc);
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionPush(JNIEnv *env, jobject thiz, jlong session, jfloatArray pcm, jint count) {
    (void)thiz;
    tinyasr_session *s = (tinyasr_session *)(intptr_t)session;
    if (!s || !pcm || count <= 0) return NULL;
    jsize len = (*env)->GetArrayLength(env, pcm);
    if (count > len) return NULL;
    jfloat *buf = (*env)->GetFloatArrayElements(env, pcm, NULL);
    if (!buf) return NULL;
    const char *json = tinyasr_session_push(s, buf, (size_t)count);
    (*env)->ReleaseFloatArrayElements(env, pcm, buf, JNI_ABORT);
    return json ? (*env)->NewStringUTF(env, json) : NULL;
}

/* Zero-copy direct ByteBuffer PCM16 LE fast path (avoids JVM array pinning & Kotlin loop). */
JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionPushPcm16Direct(
    JNIEnv *env, jobject thiz, jlong session, jobject direct_buf, jint sample_count) {
    (void)thiz;
    tinyasr_session *s = (tinyasr_session *)(intptr_t)session;
    if (!s || !direct_buf || sample_count <= 0) return NULL;
    const int16_t *pcm16 = (const int16_t *)(*env)->GetDirectBufferAddress(env, direct_buf);
    if (!pcm16) return NULL;
    jlong cap = (*env)->GetDirectBufferCapacity(env, direct_buf);
    if (cap < (jlong)sample_count * 2) return NULL;

    float stk[2048];
    float *f32 = (sample_count <= 2048) ? stk : (float *)malloc((size_t)sample_count * sizeof(float));
    if (!f32) return NULL;
    convert_pcm16_to_f32(pcm16, f32, sample_count);
    const char *json = tinyasr_session_push(s, f32, (size_t)sample_count);
    if (f32 != stk) free(f32);
    return json ? (*env)->NewStringUTF(env, json) : NULL;
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionFinish(JNIEnv *env, jobject thiz, jlong session) {
    (void)thiz;
    if (!session) return NULL;
    const char *json = tinyasr_session_finish((tinyasr_session *)(intptr_t)session);
    return json ? (*env)->NewStringUTF(env, json) : NULL;
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionFree(JNIEnv *env, jobject thiz, jlong session) {
    (void)env; (void)thiz;
    tinyasr_session_free((tinyasr_session *)(intptr_t)session);
}
