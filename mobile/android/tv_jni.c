#include "tinyasr.h"
#include <jni.h>
#include <stdint.h>

JNIEXPORT jlong JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeLoad(JNIEnv *env, jobject thiz, jstring model_path, jint threads) {
    (void)thiz;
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

JNIEXPORT jlong JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionNew(JNIEnv *env, jobject thiz, jlong handle, jstring lang, jint beam) {
    (void)thiz;
    const char *l = (*env)->GetStringUTFChars(env, lang, NULL);
    char err[256] = {0};
    tinyasr_session *s = tinyasr_session_new((tinyasr_models *)(intptr_t)handle, l, NULL, (uint32_t)beam, 0, err, sizeof(err));
    if (s) {
        tinyvoice_session_set_instant(s, 80u);
        tinyvoice_session_set_vad_skip(s, 1);
    }
    (*env)->ReleaseStringUTFChars(env, lang, l);
    return (jlong)(intptr_t)s;
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionPush(JNIEnv *env, jobject thiz, jlong session, jfloatArray pcm, jint count) {
    (void)thiz;
    tinyasr_session *s = (tinyasr_session *)(intptr_t)session;
    if (!s || count <= 0) return NULL;
    jfloat *buf = (*env)->GetFloatArrayElements(env, pcm, NULL);
    const char *json = tinyasr_session_push(s, buf, (size_t)count);
    (*env)->ReleaseFloatArrayElements(env, pcm, buf, JNI_ABORT);
    return json ? (*env)->NewStringUTF(env, json) : NULL;
}

JNIEXPORT jstring JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionFinish(JNIEnv *env, jobject thiz, jlong session) {
    (void)thiz;
    const char *json = tinyasr_session_finish((tinyasr_session *)(intptr_t)session);
    return json ? (*env)->NewStringUTF(env, json) : NULL;
}

JNIEXPORT void JNICALL
Java_dev_tinyvoice_TinyVoiceTranscriber_nativeSessionFree(JNIEnv *env, jobject thiz, jlong session) {
    (void)env; (void)thiz;
    tinyasr_session_free((tinyasr_session *)(intptr_t)session);
}
