package app.sloth.packs

/**
 * Official TinyASR packs used for first-run download.
 * Apache-2.0, from https://huggingface.co/TelegramMessenger/TinyASR
 */
data class OfficialPack(
    val id: String,
    val title: String,
    val fileName: String,
    val url: String,
    val defaultLang: String
)

object OfficialPacks {
    const val BASE = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"

    val ENGLISH =
        OfficialPack(
            id = "en-es-it-pt",
            title = "English",
            fileName = "en-es-it-pt.tzf.gz",
            url = "$BASE/en-es-it-pt.tzf.gz",
            defaultLang = "en"
        )

    val HINDI =
        OfficialPack(
            id = "hi-mr-ur",
            title = "Hindi",
            fileName = "hi-mr-ur.tzf.gz",
            url = "$BASE/hi-mr-ur.tzf.gz",
            defaultLang = "hi"
        )

    val ALL = listOf(ENGLISH, HINDI)
}
