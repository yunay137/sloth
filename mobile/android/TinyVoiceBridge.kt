package dev.tinyvoice

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Process
import android.os.SystemClock
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

/**
 * Lightweight Android hands-free live voice-to-type wrapper around libtinyvoice.so.
 * Features:
 *   - Zero-copy direct ByteBuffer PCM16 path with native NEON s16->f32 conversion
 *   - Sub-chunk speculative lookahead (avg <= 5 ms compute per 80 ms hop on SM8850)
 *   - Auto-commit on silence pauses (no Stop button required!)
 *   - Live per-hop compute latency callback
 */
class TinyVoiceTranscriber(
    private val modelPath: String,
    private val lang: String = "en",
    private val instantHopMs: Int = 80,
    private val beam: Int = 4,
    private val vadSkip: Boolean = true,
    private val autoCommit: Boolean = true,
    private val lowCpu: Boolean = false,
    private val onError: ((String) -> Unit)? = null,
    private val onLatency: ((hopMs: Double) -> Unit)? = null,
    private val onTextUpdate: (text: String, isFinal: Boolean) -> Unit
) {
    private var modelHandle: Long = 0L
    @Volatile private var recording = false
    private var captureThread: Thread? = null

    companion object {
        init { System.loadLibrary("tinyvoice") }
        const val SAMPLE_RATE = 16000
    }

    external fun nativeApiVersion(): Int
    external fun nativeBackendName(): String
    external fun nativeLoad(modelPath: String, threads: Int): Long
    external fun nativeFree(handle: Long)
    external fun nativeSessionNew(handle: Long, lang: String, beam: Int, lowCpu: Boolean): Long
    external fun nativeSessionSetInstant(session: Long, hopMs: Int)
    external fun nativeSessionSetVadSkip(session: Long, enabled: Boolean)
    external fun nativeSessionSetAutoCommit(session: Long, enabled: Boolean)
    external fun nativeSessionPush(session: Long, pcm: FloatArray, count: Int): String?
    external fun nativeSessionPushPcm16Direct(session: Long, directBuf: ByteBuffer, sampleCount: Int): String?
    external fun nativeSessionFinish(session: Long): String?
    external fun nativeSessionFree(session: Long)

    fun backendName(): String = nativeBackendName()
    fun isRunning(): Boolean = recording

    fun start(bigCores: Int = 2): Boolean {
        if (recording) return true
        if (modelHandle == 0L) {
            modelHandle = nativeLoad(modelPath, bigCores.coerceAtLeast(1))
            if (modelHandle == 0L) {
                onError?.invoke("Failed to load model: $modelPath")
                return false
            }
        }
        recording = true
        captureThread = thread(start = true, priority = Thread.MAX_PRIORITY, name = "TinyVoiceASR") {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            runCaptureLoop()
        }
        return true
    }

    fun stop() {
        recording = false
        joinCaptureThread()
    }

    fun release() {
        recording = false
        joinCaptureThread()
        if (modelHandle != 0L) {
            nativeFree(modelHandle)
            modelHandle = 0L
        }
    }

    private fun joinCaptureThread() {
        val worker = captureThread ?: return
        if (worker !== Thread.currentThread()) {
            try {
                worker.join()
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        if (captureThread === worker) captureThread = null
    }

    @SuppressLint("MissingPermission")
    private fun runCaptureLoop() {
        val hopMs = if (lowCpu || instantHopMs <= 0) 320 else instantHopMs.coerceIn(40, 320)
        val chunkSamples = (SAMPLE_RATE * hopMs) / 1000
        val chunkBytes = chunkSamples * 2
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuf <= 0) {
            onError?.invoke("AudioRecord.getMinBufferSize failed: $minBuf")
            recording = false
            return
        }
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
            minBuf.coerceAtLeast(chunkBytes * 4)
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            onError?.invoke("AudioRecord failed to initialize")
            recording = false
            return
        }

        val session = nativeSessionNew(modelHandle, lang, beam.coerceAtLeast(1), lowCpu)
        if (session == 0L) {
            recorder.release()
            onError?.invoke("Failed to create TinyVoice session for lang=$lang")
            recording = false
            return
        }
        nativeSessionSetInstant(session, if (lowCpu) 0 else instantHopMs.coerceAtLeast(0))
        nativeSessionSetVadSkip(session, vadSkip)
        nativeSessionSetAutoCommit(session, autoCommit)

        val directBuf = ByteBuffer.allocateDirect(chunkBytes).order(ByteOrder.LITTLE_ENDIAN)
        recorder.startRecording()
        try {
            while (recording) {
                directBuf.clear()
                val bytesRead = recorder.read(directBuf, chunkBytes, AudioRecord.READ_BLOCKING)
                val samples = bytesRead / 2
                if (samples > 0) {
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    val ev = nativeSessionPushPcm16Direct(session, directBuf, samples)
                    val hopMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                    if (!ev.isNullOrEmpty() && ev != "[]") {
                        onLatency?.invoke(hopMs)
                        val isCommit = ev.contains("\"type\":\"commit\"")
                        onTextUpdate(ev, isCommit)
                    }
                }
            }
            val fin = nativeSessionFinish(session)
            if (!fin.isNullOrEmpty() && fin != "[]") onTextUpdate(fin, true)
        } finally {
            try { recorder.stop() } catch (_: IllegalStateException) {}
            recorder.release()
            nativeSessionFree(session)
            recording = false
        }
    }
}
