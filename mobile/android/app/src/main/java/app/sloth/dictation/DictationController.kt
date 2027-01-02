package app.sloth.dictation

import android.content.Context
import android.os.Handler
import android.os.Looper
import app.sloth.SlothPrefs
import app.sloth.device.AdaptiveConfig
import app.sloth.device.DeviceProfile
import app.sloth.device.PowerStateMonitor
import app.sloth.packs.LanguagePackStore
import app.sloth.learn.EditLearner
import app.sloth.punct.EnginePunctuator
import app.sloth.punct.Punctuator
import dev.tinyvoice.TinyVoiceEngine
import dev.tinyvoice.TinyVoiceTranscriber

class DictationController(
    private val context: Context,
    private val onVisibleText: (String, Boolean) -> Unit,
    private val onError: (String) -> Unit,
    private val onStopped: (String) -> Unit,
    private val onProfileChanged: ((AdaptiveConfig) -> Unit)? = null,
    private val onLevel: ((Float) -> Unit)? = null,
    private val punctuator: Punctuator = EnginePunctuator()
) {
    private val main = Handler(Looper.getMainLooper())
    private val composer = StreamingComposer()
    private var transcriber: TinyVoiceTranscriber? = null
    private var powerMonitor: PowerStateMonitor? = null
    private var lastVisible = ""
    private var idleUnloadRunnable: Runnable? = null

    var activeConfig: AdaptiveConfig? = null
        private set

    val isRunning: Boolean get() = transcriber?.isRunning() == true

    fun start(contextHint: String? = null): Boolean {
        if (isRunning) return true
        cancelIdleUnload()
        val store = LanguagePackStore(context)
        val pack = store.selected()
        if (pack == null) {
            onError("Import a .tzf language pack first")
            return false
        }
        val prefs = SlothPrefs(context)
        val lang = prefs.sessionLang.ifBlank { pack.languages.first() }
        val config = DeviceProfile.resolve(context, prefs.powerPreference)
        activeConfig = config
        onProfileChanged?.invoke(config)

        composer.reset()
        lastVisible = ""
        val modelPath = pack.file(java.io.File(context.filesDir, "packs")).absolutePath
        val engine =
            TinyVoiceTranscriber(
                modelPath = modelPath,
                lang = lang,
                instantHopMs = config.instantHopMs,
                beam = config.beam,
                vadSkip = true,
                autoCommit = true,
                lowCpu = config.lowCpu,
                powerMode = config.powerMode,
                vadAggressiveness = config.vadAggressiveness,
                maxUtteranceMs = config.maxUtteranceMs,
                silenceAutoStopMs = config.silenceAutoStopMs,
                useAudioEffects = config.useAudioEffects,
                contextHint = contextHint?.takeLast(160),
                appTitle = contextHint?.substringBefore(' ')?.take(80),
                vocabPaths = vocabFiles(context),
                learnedPairs = EditLearner.load(context),
                secondPass = !config.lowCpu,
                appContext = context.applicationContext,
                onError = { msg -> main.post { onError(msg) } },
                onAutoStopped = { main.post { handleAutoStopped(lang) } },
                onTextUpdate = { json, _ -> main.post { handleJson(json, lang) } },
                onLevel = { level -> main.post { onLevel?.invoke(level) } }
            )
        transcriber = engine
        val started = engine.start(config.threads)
        if (!started) {
            transcriber = null
            return false
        }
        startPowerMonitoring(prefs)
        return true
    }

    fun stop() {
        stopPowerMonitoring()
        val engine = transcriber ?: return
        engine.stop()
        val prefs = SlothPrefs(context)
        val lang = prefs.sessionLang
        val finalText = formatOutput(composer.visibleText(), lang, isFinal = true, prefs = prefs)
        val unloadMs = activeConfig?.idleUnloadMs ?: 0L
        if (unloadMs <= 0L) {
            engine.release()
            transcriber = null
        } else {
            scheduleIdleUnload(unloadMs)
        }
        onStopped(finalText)
    }

    fun release() {
        cancelIdleUnload()
        stopPowerMonitoring()
        transcriber?.release()
        transcriber = null
    }

    private fun handleAutoStopped(lang: String) {
        stopPowerMonitoring()
        val prefs = SlothPrefs(context)
        val finalText = formatOutput(composer.visibleText(), lang, isFinal = true, prefs = prefs)
        val unloadMs = activeConfig?.idleUnloadMs ?: 0L
        if (unloadMs <= 0L) {
            transcriber?.release()
            transcriber = null
        } else {
            scheduleIdleUnload(unloadMs)
        }
        onStopped(finalText)
    }

    private fun startPowerMonitoring(prefs: SlothPrefs) {
        stopPowerMonitoring()
        val caps = DeviceProfile.probeCapabilities(context)
        val monitor =
            PowerStateMonitor(context) { snapshot ->
                val updated = DeviceProfile.resolveConfig(caps, snapshot, prefs.powerPreference)
                val prev = activeConfig
                if (prev == null ||
                    prev.powerMode != updated.powerMode ||
                    prev.instantHopMs != updated.instantHopMs ||
                    prev.vadAggressiveness != updated.vadAggressiveness
                ) {
                    activeConfig = updated
                    transcriber?.updatePowerProfile(
                        newPowerMode = updated.powerMode,
                        newInstantHopMs = updated.instantHopMs,
                        newVadAggressiveness = updated.vadAggressiveness
                    )
                    main.post { onProfileChanged?.invoke(updated) }
                }
            }
        monitor.start()
        powerMonitor = monitor
    }

    private fun stopPowerMonitoring() {
        powerMonitor?.stop()
        powerMonitor = null
    }

    private fun scheduleIdleUnload(delayMs: Long) {
        cancelIdleUnload()
        val task =
            Runnable {
                if (transcriber?.isRunning() != true) {
                    transcriber?.release()
                    transcriber = null
                }
            }
        idleUnloadRunnable = task
        main.postDelayed(task, delayMs)
    }

    private fun cancelIdleUnload() {
        idleUnloadRunnable?.let { main.removeCallbacks(it) }
        idleUnloadRunnable = null
    }

    private fun formatOutput(raw: String, lang: String, isFinal: Boolean, prefs: SlothPrefs): String {
        if (raw.isBlank()) return raw
        val normalized = if (prefs.smartFormattingEnabled) TinyVoiceEngine.formatItn(lang, raw) else raw
        return punctuator.restore(normalized, lang, isFinal)
    }

    private fun handleJson(json: String, lang: String) {
        for (event in AsrEventParser.parse(json)) {
            composer.apply(event)
        }
        val raw = composer.visibleText()
        val prefs = SlothPrefs(context)
        val restored = if (raw.isBlank()) raw else formatOutput(raw, lang, isFinal = false, prefs = prefs)
        if (restored != lastVisible) {
            lastVisible = restored
            onVisibleText(restored, false)
        }
    }

    companion object {
        fun vocabFiles(context: Context): List<String> {
            val dir = java.io.File(context.filesDir, "vocab").apply { mkdirs() }
            val names = listOf("apps-tech-v1.tvocab", "names-v1.tvocab")
            val out = ArrayList<String>()
            for (name in names) {
                val dest = java.io.File(dir, name)
                if (!dest.isFile) {
                    runCatching {
                        context.assets.open("vocab/$name").use { input ->
                            dest.outputStream().use { output -> input.copyTo(output) }
                        }
                    }
                }
                if (dest.isFile) out += dest.absolutePath
            }
            return out
        }
    }
}
