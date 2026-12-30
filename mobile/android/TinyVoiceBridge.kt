package dev.tinyvoice

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Process
import kotlin.concurrent.thread

/**
 * Lightweight Android voice-to-type wrapper around libtinyvoice.so (Telegram TinyASR .tzf).
 * Feed recognized partial/commit text directly into an EditText or InputMethodService.
 */
class TinyVoiceTranscriber(
    private val modelPath: String,
    private val lang: String = "en",
    private val onTextUpdate: (text: String, isFinal: Boolean) -> Unit
) {
    private var modelHandle: Long = 0L
    @Volatile private var recording = false

    companion object {
        init { System.loadLibrary("tinyvoice") }
        const val SAMPLE_RATE = 16000
    }

    external fun nativeLoad(modelPath: String, threads: Int): Long
    external fun nativeFree(handle: Long)
    external fun nativeSessionNew(handle: Long, lang: String, beam: Int): Long
    external fun nativeSessionPush(session: Long, pcm: FloatArray, count: Int): String?
    external fun nativeSessionFinish(session: Long): String?
    external fun nativeSessionFree(session: Long)

    fun start(bigCores: Int = 2): Boolean {
        if (modelHandle == 0L) {
            modelHandle = nativeLoad(modelPath, bigCores.coerceAtLeast(1))
            if (modelHandle == 0L) return false
        }
        recording = true
        thread(start = true, priority = Thread.MAX_PRIORITY, name = "TinyVoiceASR") {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            runCaptureLoop()
        }
        return true
    }

    fun stop() {
        recording = false
    }

    fun release() {
        recording = false
        if (modelHandle != 0L) {
            nativeFree(modelHandle)
            modelHandle = 0L
        }
    }

    @SuppressLint("MissingPermission")
    private fun runCaptureLoop() {
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
            minBuf.coerceAtLeast(SAMPLE_RATE / 2)
        )
        val session = nativeSessionNew(modelHandle, lang, 4)
        if (session == 0L) { recorder.release(); return }

        val shortBuf = ShortArray(1280) // 80 ms chunks for instant voice-to-type
        val floatBuf = FloatArray(1280)
        recorder.startRecording()
        try {
            while (recording) {
                val read = recorder.read(shortBuf, 0, shortBuf.size)
                if (read > 0) {
                    for (i in 0 until read) floatBuf[i] = shortBuf[i] / 32768.0f
                    val ev = nativeSessionPush(session, floatBuf, read)
                    if (!ev.isNullOrEmpty() && ev != "[]") {
                        onTextUpdate(ev, false)
                    }
                }
            }
            val fin = nativeSessionFinish(session)
            if (!fin.isNullOrEmpty()) onTextUpdate(fin, true)
        } finally {
            recorder.stop()
            recorder.release()
            nativeSessionFree(session)
        }
    }
}
