package app.sloth.punct

import dev.tinyvoice.TinyVoiceEngine

/**
 * Restores punctuation and casing for a dictation span.
 */
interface Punctuator {
    fun restore(text: String, lang: String, isFinal: Boolean): String
}

/** Engine-backed punctuation. Partial spans stay unpunctuated so live insertion can revise them. */
class EnginePunctuator : Punctuator {
    override fun restore(text: String, lang: String, isFinal: Boolean): String {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return ""
        if (!isFinal) return trimmed
        return TinyVoiceEngine.punctuate(lang, trimmed)
    }
}
