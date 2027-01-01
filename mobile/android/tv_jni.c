#include "tinyasr.h"
#include <jni.h>
#include <pthread.h>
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

typedef struct {
    pthread_mutex_t mu;
    tinyasr_models *m;
    int refs;
    int closed;
} jni_model;

typedef struct {
    pthread_mutex_t mu;
    tinyasr_session *s;
    jni_model *owner;
    tinyvoice_vocab *vocab;
} jni_session;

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

static jni_model *model_lock(jlong handle) {
    jni_model *jm = (jni_model *)(intptr_t)handle;
    if (!jm) return NULL;
    pthread_mutex_lock(&jm->mu);
    if (jm->closed || !jm->m) {
        pthread_mutex_unlock(&jm->mu);
        return NULL;
    }
    return jm;
}

static void model_unlock(jni_model *jm) {
    if (jm) pthread_mutex_unlock(&jm->mu);
}

static jni_session *session_lock(jlong handle) {
    jni_session *js = (jni_session *)(intptr_t)handle;
    if (!js) return NULL;
    pthread_mutex_lock(&js->mu);
    if (!js->s) {
        pthread_mutex_unlock(&js->mu);
        return NULL;
    }
    return js;
}

static void session_unlock(jni_session *js) {
    if (js) pthread_mutex_unlock(&js->mu);
}

static jstring json_or_null(JNIEnv *env, const char *json) {
    return json ? (*env)->NewStringUTF(env, json) : NULL;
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
    if (!path) return 0;
    char err[256] = {0};
    tinyasr_models *m = tinyasr_load_file(path, NULL, err, sizeof(err));
    (*env)->ReleaseStringUTFChars(env, model_path, path);
    if (!m) return 0;
    if (threads > 1) tinyasr_set_threads(m, (uint32_t)threads);
    jni_model *jm = (jni_model *)calloc(1, sizeof(*jm));
    if (!jm) {
        tinyasr_free(m);
        return 0;
    }
    pthread_mutex_init(&jm->mu, NULL);
    jm->m = m;
    return (jlong)(intptr_t)jm;
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeFree(JNIEnv *env, jobject thiz, jlong handle) {
    (void)env; (void)thiz;
    jni_model *jm = (jni_model *)(intptr_t)handle;
    if (!jm) return;
    pthread_mutex_lock(&jm->mu);
    jm->closed = 1;
    tinyasr_models *m = NULL;
    if (jm->refs == 0) {
        m = jm->m;
        jm->m = NULL;
    }
    pthread_mutex_unlock(&jm->mu);
    if (m) tinyasr_free(m);
    if (jm->refs == 0) {
        pthread_mutex_destroy(&jm->mu);
        free(jm);
    }
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSetThreads(JNIEnv *env, jobject thiz, jlong handle, jint threads) {
    (void)env; (void)thiz;
    jni_model *jm = model_lock(handle);
    if (jm && threads >= 1) tinyasr_set_threads(jm->m, (uint32_t)threads);
    model_unlock(jm);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSetPowerMode(JNIEnv *env, jobject thiz, jlong handle, jint mode) {
    (void)env; (void)thiz;
    jni_model *jm = model_lock(handle);
    if (jm) tinyvoice_set_power_mode(jm->m, (int)mode);
    model_unlock(jm);
}

JNIEXPORT jlong JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionNew(JNIEnv *env, jobject thiz, jlong handle, jstring lang, jint beam, jboolean low_cpu) {
    (void)thiz;
    if (!handle || !lang) return 0;
    jni_model *jm = model_lock(handle);
    if (!jm) return 0;
    const char *l = (*env)->GetStringUTFChars(env, lang, NULL);
    char err[256] = {0};
    tinyasr_session *s = tinyasr_session_new(jm->m, l, NULL, (uint32_t)beam, low_cpu ? 1 : 0, err, sizeof(err));
    if (l) (*env)->ReleaseStringUTFChars(env, lang, l);
    if (!s) {
        model_unlock(jm);
        return 0;
    }
    tinyvoice_session_set_instant(s, low_cpu ? 0u : 80u);
    tinyvoice_session_set_vad_skip(s, 1);
    tinyvoice_session_set_second_pass(s, low_cpu ? 0 : 1);
    tinyvoice_session_set_punctuate(s, 1);
    jni_session *js = (jni_session *)calloc(1, sizeof(*js));
    if (!js) {
        tinyasr_session_free(s);
        model_unlock(jm);
        return 0;
    }
    pthread_mutex_init(&js->mu, NULL);
    js->s = s;
    js->owner = jm;
    jm->refs++;
    model_unlock(jm);
    return (jlong)(intptr_t)js;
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

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativePunctuate(JNIEnv *env, jobject thiz, jstring lang, jstring text) {
    (void)thiz;
    if (!text) return NULL;
    const char *t = (*env)->GetStringUTFChars(env, text, NULL);
    if (!t) return NULL;
    const char *l = lang ? (*env)->GetStringUTFChars(env, lang, NULL) : NULL;
    size_t cap = strlen(t) * 2u + 64u;
    if (cap < 256u) cap = 256u;
    char *out = (char *)malloc(cap);
    jstring res = NULL;
    if (out) {
        int n = tinyvoice_punctuate(l, t, out, cap);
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
    jni_model *jm = model_lock(handle);
    jint n = jm ? (jint)tinyasr_lang_count(jm->m) : 0;
    model_unlock(jm);
    return n;
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceEngine_nativeLang(JNIEnv *env, jobject thiz, jlong handle, jint index) {
    (void)thiz;
    jni_model *jm = model_lock(handle);
    const char *lang = jm ? tinyasr_lang(jm->m, (uint32_t)index) : NULL;
    jstring out = lang ? (*env)->NewStringUTF(env, lang) : NULL;
    model_unlock(jm);
    return out;
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetInstant(JNIEnv *env, jobject thiz, jlong session, jint hop_ms) {
    (void)env; (void)thiz;
    jni_session *js = session_lock(session);
    if (js) tinyvoice_session_set_instant(js->s, hop_ms > 0 ? (uint32_t)hop_ms : 0u);
    session_unlock(js);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetVadSkip(JNIEnv *env, jobject thiz, jlong session, jboolean enabled) {
    (void)env; (void)thiz;
    jni_session *js = session_lock(session);
    if (js) tinyvoice_session_set_vad_skip(js->s, enabled ? 1 : 0);
    session_unlock(js);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetAutoCommit(JNIEnv *env, jobject thiz, jlong session, jboolean enabled) {
    (void)env; (void)thiz;
    jni_session *js = session_lock(session);
    if (js) tinyvoice_session_set_auto_commit(js->s, enabled ? 1 : 0);
    session_unlock(js);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetMaxUtteranceMs(JNIEnv *env, jobject thiz, jlong session, jint max_ms) {
    (void)env; (void)thiz;
    jni_session *js = session_lock(session);
    if (js) tinyvoice_session_set_max_utterance_ms(js->s, max_ms > 0 ? (uint32_t)max_ms : 0u);
    session_unlock(js);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetVadAggressiveness(JNIEnv *env, jobject thiz, jlong session, jint level) {
    (void)env; (void)thiz;
    jni_session *js = session_lock(session);
    if (js) tinyvoice_session_set_vad_aggressiveness(js->s, (int)level);
    session_unlock(js);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetSecondPass(JNIEnv *env, jobject thiz, jlong session, jboolean enabled) {
    (void)env; (void)thiz;
    jni_session *js = session_lock(session);
    if (js) tinyvoice_session_set_second_pass(js->s, enabled ? 1 : 0);
    session_unlock(js);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetPunctuate(JNIEnv *env, jobject thiz, jlong session, jboolean enabled) {
    (void)env; (void)thiz;
    jni_session *js = session_lock(session);
    if (js) tinyvoice_session_set_punctuate(js->s, enabled ? 1 : 0);
    session_unlock(js);
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetContext(
    JNIEnv *env, jobject thiz, jlong session, jstring title, jstring description, jstring caption, jfloat score) {
    (void)thiz;
    jni_session *js = session_lock(session);
    if (!js) return;
    const char *ct = title ? (*env)->GetStringUTFChars(env, title, NULL) : NULL;
    const char *cd = description ? (*env)->GetStringUTFChars(env, description, NULL) : NULL;
    const char *cc = caption ? (*env)->GetStringUTFChars(env, caption, NULL) : NULL;
    tinyasr_session_set_context(js->s, ct, cd, cc, (float)score);
    if (ct) (*env)->ReleaseStringUTFChars(env, title, ct);
    if (cd) (*env)->ReleaseStringUTFChars(env, description, cd);
    if (cc) (*env)->ReleaseStringUTFChars(env, caption, cc);
    session_unlock(js);
}

JNIEXPORT jlong JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeVocabCreate(JNIEnv *env, jobject thiz) {
    (void)env; (void)thiz;
    return (jlong)(intptr_t)tinyvoice_vocab_create();
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeVocabFree(JNIEnv *env, jobject thiz, jlong vocab) {
    (void)env; (void)thiz;
    tinyvoice_vocab_free((tinyvoice_vocab *)(intptr_t)vocab);
}

JNIEXPORT jboolean JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeVocabLoadFile(JNIEnv *env, jobject thiz, jlong vocab, jstring path) {
    (void)thiz;
    tinyvoice_vocab *v = (tinyvoice_vocab *)(intptr_t)vocab;
    if (!v || !path) return JNI_FALSE;
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    char err[160] = {0};
    int ok = p ? tinyvoice_vocab_load_file(v, p, err, sizeof err) : 0;
    if (p) (*env)->ReleaseStringUTFChars(env, path, p);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeVocabAdd(JNIEnv *env, jobject thiz, jlong vocab, jstring lang, jstring spoken, jstring output, jfloat boost) {
    (void)thiz;
    tinyvoice_vocab *v = (tinyvoice_vocab *)(intptr_t)vocab;
    if (!v || !spoken || !output) return JNI_FALSE;
    const char *l = lang ? (*env)->GetStringUTFChars(env, lang, NULL) : NULL;
    const char *s = (*env)->GetStringUTFChars(env, spoken, NULL);
    const char *o = (*env)->GetStringUTFChars(env, output, NULL);
    int ok = (s && o) ? tinyvoice_vocab_add(v, l, s, o, (float)boost) : 0;
    if (l) (*env)->ReleaseStringUTFChars(env, lang, l);
    if (s) (*env)->ReleaseStringUTFChars(env, spoken, s);
    if (o) (*env)->ReleaseStringUTFChars(env, output, o);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionSetVocab(JNIEnv *env, jobject thiz, jlong session, jlong vocab) {
    (void)env; (void)thiz;
    jni_session *js = session_lock(session);
    if (js) {
        js->vocab = (tinyvoice_vocab *)(intptr_t)vocab;
        tinyvoice_session_set_vocab(js->s, js->vocab);
    }
    session_unlock(js);
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionPush(JNIEnv *env, jobject thiz, jlong session, jfloatArray pcm, jint count) {
    (void)thiz;
    jni_session *js = session_lock(session);
    if (!js || !pcm || count <= 0) {
        session_unlock(js);
        return NULL;
    }
    jsize len = (*env)->GetArrayLength(env, pcm);
    if (count > len) {
        session_unlock(js);
        return NULL;
    }
    jfloat *buf = (*env)->GetFloatArrayElements(env, pcm, NULL);
    if (!buf) {
        session_unlock(js);
        return NULL;
    }
    const char *json = tinyasr_session_push(js->s, buf, (size_t)count);
    (*env)->ReleaseFloatArrayElements(env, pcm, buf, JNI_ABORT);
    jstring out = json_or_null(env, json);
    session_unlock(js);
    return out;
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionPushPcm16Direct(
    JNIEnv *env, jobject thiz, jlong session, jobject direct_buf, jint sample_count) {
    (void)thiz;
    jni_session *js = session_lock(session);
    if (!js || !direct_buf || sample_count <= 0) {
        session_unlock(js);
        return NULL;
    }
    const int16_t *pcm16 = (const int16_t *)(*env)->GetDirectBufferAddress(env, direct_buf);
    if (!pcm16) {
        session_unlock(js);
        return NULL;
    }
    jlong cap = (*env)->GetDirectBufferCapacity(env, direct_buf);
    if (cap < (jlong)sample_count * 2) {
        session_unlock(js);
        return NULL;
    }

    float stk[2048];
    float *f32 = (sample_count <= 2048) ? stk : (float *)malloc((size_t)sample_count * sizeof(float));
    if (!f32) {
        session_unlock(js);
        return NULL;
    }
    convert_pcm16_to_f32(pcm16, f32, sample_count);
    const char *json = tinyasr_session_push(js->s, f32, (size_t)sample_count);
    if (f32 != stk) free(f32);
    jstring out = json_or_null(env, json);
    session_unlock(js);
    return out;
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionFinish(JNIEnv *env, jobject thiz, jlong session) {
    (void)thiz;
    jni_session *js = session_lock(session);
    if (!js) return NULL;
    const char *json = tinyasr_session_finish(js->s);
    jstring out = json_or_null(env, json);
    session_unlock(js);
    return out;
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionFree(JNIEnv *env, jobject thiz, jlong session) {
    (void)env; (void)thiz;
    jni_session *js = (jni_session *)(intptr_t)session;
    if (!js) return;
    pthread_mutex_lock(&js->mu);
    tinyasr_session *s = js->s;
    js->s = NULL;
    pthread_mutex_unlock(&js->mu);
    if (s) tinyasr_session_free(s);
    jni_model *jm = js->owner;
    if (jm) {
        pthread_mutex_lock(&jm->mu);
        if (jm->refs > 0) jm->refs--;
        tinyasr_models *m = NULL;
        int destroy = 0;
        if (jm->closed && jm->refs == 0) {
            m = jm->m;
            jm->m = NULL;
            destroy = 1;
        }
        pthread_mutex_unlock(&jm->mu);
        if (m) tinyasr_free(m);
        if (destroy) {
            pthread_mutex_destroy(&jm->mu);
            free(jm);
        }
    }
    pthread_mutex_destroy(&js->mu);
    free(js);
}
