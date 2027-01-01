package app.sloth.dictation

import android.content.Context
import android.os.Handler
import android.os.Looper
import app.sloth.SlothPrefs
import app.sloth.device.DeviceProfile
import app.sloth.packs.LanguagePackStore
import app.sloth.punct.PlaceholderPunctuator
import app.sloth.punct.Punctuator
import dev.tinyvoice.TinyVoiceTranscriber

class DictationController(
    private val context: Context,
    private val onVisibleText: (String, Boolean) -> Unit,
    private val onError: (String) -> Unit,
    private val onStopped: (String) -> Unit,
    private val punctuator: Punctuator = PlaceholderPunctuator()
) {
    private val main = Handler(Looper.getMainLooper())
    private val composer = StreamingComposer()
    private var transcriber: TinyVoiceTranscriber? = null
    private var lastVisible = ""

    val isRunning: Boolean get() = transcriber?.isRunning() == true

    fun start(): Boolean {
        if (isRunning) return true
        val store = LanguagePackStore(context)
        val pack = store.selected()
        if (pack == null) {
            onError("Import a .tzf language pack first")
            return false
        }
        val prefs = SlothPrefs(context)
        val lang = prefs.sessionLang.ifBlank { pack.languages.first() }
        composer.reset()
        lastVisible = ""
        val lowCpu = DeviceProfile.isLowEnd(context)
        val engine =
            TinyVoiceTranscriber(
                modelPath = pack.file(java.io.File(context.filesDir, "packs")).absolutePath,
                lang = lang,
                instantHopMs = DeviceProfile.instantHopMs(context),
                beam = 4,
                lowCpu = lowCpu,
                onError = { msg -> main.post { onError(msg) } },
                onTextUpdate = { json, _ -> main.post { handleJson(json, lang) } }
            )
        transcriber = engine
        return engine.start(DeviceProfile.threads(context))
    }

    fun stop() {
        val engine = transcriber ?: return
        engine.stop()
        val lang = SlothPrefs(context).sessionLang
        val finalText = punctuator.restore(composer.visibleText(), lang, true)
        transcriber = null
        onStopped(finalText)
    }

    fun release() {
        transcriber?.release()
        transcriber = null
    }

    private fun handleJson(json: String, lang: String) {
        for (event in AsrEventParser.parse(json)) {
            composer.apply(event)
        }
        val raw = composer.visibleText()
        val restored = if (raw.isBlank()) raw else punctuator.restore(raw, lang, false)
        if (restored != lastVisible) {
            lastVisible = restored
            onVisibleText(restored, false)
        }
    }
}
