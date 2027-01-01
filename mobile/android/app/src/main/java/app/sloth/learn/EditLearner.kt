package app.sloth.learn

import android.content.Context
import java.io.File

/**
 * On-device learn-from-edits. Corrections stay in app storage and never leave the phone.
 * A later dictation loads these pairs as vocabulary rewrites.
 */
object EditLearner {
    private const val FILE = "learn.tsv"
    private const val MAX = 200

    fun load(context: Context): List<Pair<String, String>> {
        val file = File(context.filesDir, FILE)
        if (!file.isFile) return emptyList()
        return file.readLines().mapNotNull { line ->
            val parts = line.split('\t')
            if (parts.size >= 2 && parts[0].isNotBlank() && parts[1].isNotBlank()) {
                parts[0] to parts[1]
            } else {
                null
            }
        }
    }

    fun remember(context: Context, spoken: String, corrected: String) {
        val src = spoken.trim()
        val dst = corrected.trim()
        if (src.isEmpty() || dst.isEmpty() || src.equals(dst, ignoreCase = true)) return
        if (src.length > 80 || dst.length > 80) return
        val current = load(context).toMutableList()
        current.removeAll { it.first.equals(src, ignoreCase = true) }
        current.add(0, src to dst)
        while (current.size > MAX) current.removeAt(current.lastIndex)
        File(context.filesDir, FILE).writeText(current.joinToString("\n") { "${it.first}\t${it.second}" })
    }
}
