package app.sloth.packs

/** Short labels for the in-app language picker. Unknown codes stay as-is. */
object LanguageLabels {
    fun label(code: String): String =
        when (code) {
            "en" -> "English"
            "es" -> "Spanish"
            "it" -> "Italian"
            "pt" -> "Portuguese"
            "hi", "hi-Deva" -> "Hindi"
            "mr", "mr-Deva" -> "Marathi"
            "ur" -> "Urdu"
            "bn" -> "Bengali"
            "ta" -> "Tamil"
            "te" -> "Telugu"
            "kn" -> "Kannada"
            "ml" -> "Malayalam"
            "gu" -> "Gujarati"
            "pa" -> "Punjabi"
            "or" -> "Odia"
            "as" -> "Assamese"
            else -> code
        }
}
