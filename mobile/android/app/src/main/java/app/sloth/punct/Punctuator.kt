package app.sloth.punct

/**
 * Restores punctuation and casing for a dictation span.
 * The accuracy PR can replace [PlaceholderPunctuator] with an engine-backed implementation.
 */
interface Punctuator {
    fun restore(text: String, lang: String, isFinal: Boolean): String
}

/**
 * Tiny interim rules so the UI is usable before the engine punctuation module lands.
 * It never invents mid-sentence commas.
 */
class PlaceholderPunctuator : Punctuator {
    override fun restore(text: String, lang: String, isFinal: Boolean): String {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return ""
        val cased = capitalizeLatin(trimmed)
        if (!isFinal || endsWithTerminal(cased)) return cased
        val stop = if (isQuestion(cased)) "?" else if (looksIndic(cased) || isIndicLang(lang)) "।" else "."
        return cased + stop
    }

    private fun capitalizeLatin(text: String): String {
        val chars = text.toCharArray()
        var cap = true
        for (i in chars.indices) {
            val c = chars[i]
            if (cap && c in 'a'..'z') {
                chars[i] = c.uppercaseChar()
                cap = false
            } else if (c == '.' || c == '?' || c == '!' || c == '।') {
                cap = true
            } else if (!c.isWhitespace()) {
                cap = false
            }
        }
        return String(chars)
    }

    private fun endsWithTerminal(text: String): Boolean {
        val t = text.trimEnd()
        if (t.isEmpty()) return false
        val last = t.last()
        return last == '.' || last == '?' || last == '!' || last == '।' || last == '॥'
    }

    private fun isQuestion(text: String): Boolean {
        val first = text.trim().substringBefore(' ').lowercase()
        return first in QUESTIONS
    }

    private fun looksIndic(text: String): Boolean = text.any { it.code in 0x0900..0x0D7F }

    private fun isIndicLang(lang: String): Boolean =
        INDIC.any { lang.startsWith(it) }

    companion object {
        private val QUESTIONS = setOf(
            "who", "what", "when", "where", "why", "how",
            "क्या", "कैसे", "कहाँ", "कब", "क्यों", "कौन"
        )
        private val INDIC = listOf("hi", "mr", "ne", "bn", "ta", "te", "kn", "ml", "gu", "pa", "or", "as", "ur")
    }
}
