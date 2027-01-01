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
    val defaultLang: String,
    val sha256: String
)

object OfficialPacks {
    const val BASE = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"

    val ENGLISH =
        OfficialPack(
            id = "en-es-it-pt",
            title = "English",
            fileName = "en-es-it-pt.tzf.gz",
            url = "$BASE/en-es-it-pt.tzf.gz",
            defaultLang = "en",
            sha256 = "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20"
        )

    val HINDI =
        OfficialPack(
            id = "hi-mr-ur",
            title = "Hindi",
            fileName = "hi-mr-ur.tzf.gz",
            url = "$BASE/hi-mr-ur.tzf.gz",
            defaultLang = "hi",
            sha256 = "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed"
        )

    val ALL = listOf(ENGLISH, HINDI)
}
