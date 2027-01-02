package dev.tinyvoice

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AutomaticGainControl
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.os.Process
import android.os.SystemClock
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

/**
 * Lightweight Android hands-free live voice-to-type wrapper around libtinyvoice.so.
 * Features:
 *   - Zero-copy direct ByteBuffer PCM16 path with native NEON s16->f32 conversion
 *   - Processor-adaptive & battery-aware power modes (zero worker spin-wait in battery saver)
 *   - Mid-session power/thermal downgrade without dropping audio
 *   - Hardware NoiseSuppressor + AutomaticGainControl when available
 *   - Automatic silence auto-stop to prevent battery drain if the mic is left open
 *   - Auto-commit on silence pauses & bounded max utterance length
 */
class TinyVoiceTranscriber(
    private val modelPath: String,
    private val lang: String = "en",
    private val instantHopMs: Int = 80,
    private val beam: Int = 4,
    private val vadSkip: Boolean = true,
    private val autoCommit: Boolean = true,
    private val lowCpu: Boolean = false,
    private val powerMode: Int = POWER_BALANCED,
    private val vadAggressiveness: Int = 1,
    private val maxUtteranceMs: Int = 20_000,
    private val silenceAutoStopMs: Long = 0L,
    private val useAudioEffects: Boolean = true,
    private val contextHint: String? = null,
    private val appTitle: String? = null,
    private val vocabPaths: List<String> = emptyList(),
    private val learnedPairs: List<Pair<String, String>> = emptyList(),
    private val secondPass: Boolean = !lowCpu,
    private val appContext: Context? = null,
    private val onError: ((String) -> Unit)? = null,
    private val onLatency: ((hopMs: Double) -> Unit)? = null,
    private val onAutoStopped: (() -> Unit)? = null,
    private val onTextUpdate: (text: String, isFinal: Boolean) -> Unit,
    private val onLevel: ((Float) -> Unit)? = null
) {
    private var modelHandle: Long = 0L
    @Volatile private var recording = false
    @Volatile private var currentPowerMode = powerMode
    @Volatile private var currentInstantHopMs = if (lowCpu) 0 else instantHopMs.coerceAtLeast(0)
    @Volatile private var currentVadAggressiveness = vadAggressiveness.coerceIn(0, 2)
    @Volatile private var profileDirty = false
    private var captureThread: Thread? = null

    companion object {
        init { System.loadLibrary("tinyvoice") }
        const val SAMPLE_RATE = 16000
        const val POWER_PERFORMANCE = 0
        const val POWER_BALANCED = 1
        const val POWER_BATTERY_SAVER = 2
    }

    external fun nativeApiVersion(): Int
    external fun nativeBackendName(): String
    external fun nativeLoad(modelPath: String, threads: Int): Long
    external fun nativeFree(handle: Long)
    external fun nativeSetThreads(handle: Long, threads: Int)
    external fun nativeSetPowerMode(handle: Long, mode: Int)
    external fun nativeSessionNew(handle: Long, lang: String, beam: Int, lowCpu: Boolean): Long
    external fun nativeSessionSetInstant(session: Long, hopMs: Int)
    external fun nativeSessionSetVadSkip(session: Long, enabled: Boolean)
    external fun nativeSessionSetAutoCommit(session: Long, enabled: Boolean)
    external fun nativeSessionSetMaxUtteranceMs(session: Long, maxMs: Int)
    external fun nativeSessionSetVadAggressiveness(session: Long, level: Int)
    external fun nativeSessionSetSecondPass(session: Long, enabled: Boolean)
    external fun nativeSessionSetPunctuate(session: Long, enabled: Boolean)
    external fun nativeVocabCreate(): Long
    external fun nativeVocabFree(vocab: Long)
    external fun nativeVocabLoadFile(vocab: Long, path: String): Boolean
    external fun nativeVocabAdd(vocab: Long, lang: String?, spoken: String, output: String, boost: Float): Boolean
    external fun nativeSessionSetVocab(session: Long, vocab: Long)
    external fun nativeSessionSetContext(
        session: Long,
        title: String?,
        description: String?,
        caption: String?,
        score: Float
    )
    external fun nativeSessionPush(session: Long, pcm: FloatArray, count: Int): String?
    external fun nativeSessionPushPcm16Direct(session: Long, directBuf: ByteBuffer, sampleCount: Int): String?
    external fun nativeSessionFinish(session: Long): String?
    external fun nativeSessionFree(session: Long)

    fun backendName(): String = nativeBackendName()
    fun isRunning(): Boolean = recording

    /**
     * Dynamically adapts power mode, speculative hop rate, and VAD aggressiveness during an active
     * session (e.g. when Android Battery Saver turns on or the phone starts throttling thermally).
     * Applied synchronously on the capture thread to avoid cross-thread session lifetime races.
     */
    fun updatePowerProfile(newPowerMode: Int, newInstantHopMs: Int, newVadAggressiveness: Int) {
        currentPowerMode = newPowerMode.coerceIn(POWER_PERFORMANCE, POWER_BATTERY_SAVER)
        currentInstantHopMs = newInstantHopMs.coerceAtLeast(0)
        currentVadAggressiveness = newVadAggressiveness.coerceIn(0, 2)
        profileDirty = true
    }

    fun start(bigCores: Int = 2): Boolean {
        if (recording) return true
        val threads = bigCores.coerceAtLeast(1)
        if (modelHandle == 0L) {
            modelHandle = nativeLoad(modelPath, threads)
            if (modelHandle == 0L) {
                onError?.invoke("Failed to load model: $modelPath")
                return false
            }
        } else {
            nativeSetThreads(modelHandle, threads)
        }
        nativeSetPowerMode(modelHandle, currentPowerMode)
        recording = true
        val threadPriority =
            if (currentPowerMode == POWER_BATTERY_SAVER) Thread.NORM_PRIORITY else Thread.MAX_PRIORITY
        captureThread = thread(start = true, priority = threadPriority, name = "TinyVoiceASR") {
            val osPriority =
                if (currentPowerMode == POWER_BATTERY_SAVER) {
                    Process.THREAD_PRIORITY_AUDIO
                } else {
                    Process.THREAD_PRIORITY_URGENT_AUDIO
                }
            Process.setThreadPriority(osPriority)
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

    private fun requestAudioFocus(): Pair<AudioManager, AudioFocusRequest?>? {
        val ctx = appContext ?: return null
        val am = ctx.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return null
        return try {
            if (Build.VERSION.SDK_INT >= 26) {
                val attrs =
                    AudioAttributes
                        .Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                val req =
                    AudioFocusRequest
                        .Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_EXCLUSIVE)
                        .setAudioAttributes(attrs)
                        .setWillPauseWhenDucked(false)
                        .build()
                am.requestAudioFocus(req)
                am to req
            } else {
                am to null
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun abandonAudioFocus(focus: Pair<AudioManager, AudioFocusRequest?>?) {
        if (focus == null) return
        try {
            if (Build.VERSION.SDK_INT >= 26 && focus.second != null) {
                focus.first.abandonAudioFocusRequest(focus.second!!)
            }
        } catch (_: Exception) {
            // Best-effort cleanup.
        }
    }

    @SuppressLint("MissingPermission")
    private fun runCaptureLoop() {
        val hopMs = if (lowCpu || currentInstantHopMs <= 0) 320 else currentInstantHopMs.coerceIn(40, 320)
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
        preferBluetoothMic(recorder)

        var noiseSuppressor: NoiseSuppressor? = null
        var agc: AutomaticGainControl? = null
        if (useAudioEffects) {
            val sessionId = recorder.audioSessionId
            if (NoiseSuppressor.isAvailable()) {
                noiseSuppressor = runCatching {
                    NoiseSuppressor.create(sessionId)?.apply { enabled = true }
                }.getOrNull()
            }
            if (AutomaticGainControl.isAvailable()) {
                agc = runCatching {
                    AutomaticGainControl.create(sessionId)?.apply { enabled = true }
                }.getOrNull()
            }
        }

        val session = nativeSessionNew(modelHandle, lang, beam.coerceAtLeast(1), lowCpu)
        if (session == 0L) {
            runCatching { noiseSuppressor?.release() }
            runCatching { agc?.release() }
            recorder.release()
            onError?.invoke("Failed to create TinyVoice session for lang=$lang")
            recording = false
            return
        }
        nativeSessionSetInstant(session, currentInstantHopMs)
        nativeSessionSetVadSkip(session, vadSkip)
        nativeSessionSetAutoCommit(session, autoCommit)
        nativeSessionSetMaxUtteranceMs(session, maxUtteranceMs.coerceAtLeast(0))
        nativeSessionSetVadAggressiveness(session, currentVadAggressiveness)
        nativeSessionSetSecondPass(session, secondPass && !lowCpu)
        nativeSessionSetPunctuate(session, true)
        profileDirty = false
        val vocab = nativeVocabCreate()
        if (vocab != 0L) {
            for (path in vocabPaths) nativeVocabLoadFile(vocab, path)
            for ((spoken, output) in learnedPairs) {
                nativeVocabAdd(vocab, lang, spoken, output, 2.2f)
            }
            nativeSessionSetVocab(session, vocab)
        }
        if (!contextHint.isNullOrBlank() || !appTitle.isNullOrBlank()) {
            nativeSessionSetContext(session, appTitle, null, contextHint, 1.2f)
        }

        val audioFocus = requestAudioFocus()
        val directBuf = ByteBuffer.allocateDirect(chunkBytes).order(ByteOrder.LITTLE_ENDIAN)
        var lastActivityMs = SystemClock.elapsedRealtime()
        var autoStopped = false

        recorder.startRecording()
        try {
            while (recording) {
                if (profileDirty) {
                    profileDirty = false
                    nativeSetPowerMode(modelHandle, currentPowerMode)
                    nativeSessionSetInstant(session, currentInstantHopMs)
                    nativeSessionSetVadAggressiveness(session, currentVadAggressiveness)
                }
                directBuf.clear()
                val bytesRead = recorder.read(directBuf, chunkBytes, AudioRecord.READ_BLOCKING)
                val samples = bytesRead / 2
                if (samples > 0) {
                    onLevel?.let { sink ->
                        var sum = 0.0
                        val shorts = samples.coerceAtMost(320)
                        for (i in 0 until shorts) {
                            val s = directBuf.getShort(i * 2).toInt()
                            sum += (s * s).toDouble()
                        }
                        val rms = kotlin.math.sqrt(sum / shorts.coerceAtLeast(1)) / 32768.0
                        sink((rms * 4.0).toFloat().coerceIn(0f, 1f))
                    }
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    val ev = nativeSessionPushPcm16Direct(session, directBuf, samples)
                    val elapsedMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                    if (!ev.isNullOrEmpty() && ev != "[]") {
                        lastActivityMs = SystemClock.elapsedRealtime()
                        onLatency?.invoke(elapsedMs)
                        val isCommit = ev.contains("\"type\":\"commit\"")
                        onTextUpdate(ev, isCommit)
                    } else if (silenceAutoStopMs > 0L) {
                        val idleMs = SystemClock.elapsedRealtime() - lastActivityMs
                        if (idleMs >= silenceAutoStopMs) {
                            autoStopped = true
                            recording = false
                            break
                        }
                    }
                }
            }
            val fin = nativeSessionFinish(session)
            if (!fin.isNullOrEmpty() && fin != "[]") onTextUpdate(fin, true)
        } finally {
            try { recorder.stop() } catch (_: IllegalStateException) {}
            runCatching { noiseSuppressor?.release() }
            runCatching { agc?.release() }
            recorder.release()
            abandonAudioFocus(audioFocus)
            nativeSessionFree(session)
            if (vocab != 0L) nativeVocabFree(vocab)
            recording = false
            if (autoStopped) {
                onAutoStopped?.invoke()
            }
        }
    }

    private fun preferBluetoothMic(recorder: AudioRecord) {
        val ctx = appContext ?: return
        val am = ctx.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
        try {
            if (Build.VERSION.SDK_INT >= 31) {
                val devices = am.availableCommunicationDevices
                val bt = devices.firstOrNull {
                    it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                        it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
                }
                if (bt != null) {
                    am.setCommunicationDevice(bt)
                    recorder.setPreferredDevice(bt)
                    return
                }
            }
            @Suppress("DEPRECATION")
            if (am.isBluetoothScoAvailableOffCall) {
                am.startBluetoothSco()
                am.isBluetoothScoOn = true
            }
            val inputs = am.getDevices(AudioManager.GET_DEVICES_INPUTS)
            val sco = inputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
            if (sco != null) recorder.setPreferredDevice(sco)
        } catch (_: Exception) {
            // Keep the default microphone if a headset route is unavailable.
        }
    }
}
