package dev.tinyvoice

/**
 * Model probe helpers that do not start the microphone.
 * Loading uses tinyasr_load_file, which PR #1 hardened against malformed packs.
 */
object TinyVoiceEngine {
    init { System.loadLibrary("tinyvoice") }

    external fun nativeLoad(modelPath: String, threads: Int): Long
    external fun nativeFree(handle: Long)
    external fun nativeLangCount(handle: Long): Int
    external fun nativeLang(handle: Long, index: Int): String?
    external fun nativeBackendName(): String

    data class ProbeResult(
        val ok: Boolean,
        val error: String? = null,
        val languages: List<String> = emptyList()
    )

    fun probe(modelPath: String): ProbeResult {
        val handle = nativeLoad(modelPath, 1)
        if (handle == 0L) {
            return ProbeResult(ok = false, error = "Model failed validation: $modelPath")
        }
        return try {
            val n = nativeLangCount(handle)
            val langs = ArrayList<String>(n)
            for (i in 0 until n) {
                nativeLang(handle, i)?.let { langs.add(it) }
            }
            if (langs.isEmpty()) {
                ProbeResult(ok = false, error = "Model has no languages")
            } else {
                ProbeResult(ok = true, languages = langs)
            }
        } finally {
            nativeFree(handle)
        }
    }
}
