package app.sloth.learn

import android.content.Context
import app.sloth.dictation.FieldComposer
import app.sloth.dictation.FieldSnapshot
import java.io.File

/**
 * On-device learn-from-edits. Corrections stay in app storage and never leave the phone.
 * Only a short, local correction of the dictated span is remembered.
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
        val pair = correction(spoken, corrected) ?: return
        val current = load(context).toMutableList()
        current.removeAll { it.first.equals(pair.first, ignoreCase = true) }
        current.add(0, pair)
        while (current.size > MAX) current.removeAt(current.lastIndex)
        File(context.filesDir, FILE).writeText(current.joinToString("\n") { "${it.first}\t${it.second}" })
    }

    fun dictatedSpan(snapshot: FieldSnapshot, fieldAfter: String): String? {
        val prefix = snapshot.prefix
        val suffix = snapshot.suffix
        if (!fieldAfter.startsWith(prefix) || !fieldAfter.endsWith(suffix)) return null
        if (fieldAfter.length < prefix.length + suffix.length) return null
        return fieldAfter.substring(prefix.length, fieldAfter.length - suffix.length).trim()
    }

    fun correction(spoken: String, corrected: String): Pair<String, String>? {
        val src = spoken.trim()
        val dst = corrected.trim()
        if (src.isEmpty() || dst.isEmpty() || src == dst) return null
        if (src.length > 80 || dst.length > 80) return null
        val srcWords = src.split(Regex("\\s+"))
        val dstWords = dst.split(Regex("\\s+"))
        if (srcWords.size == dstWords.size) {
            val diffs = srcWords.indices.filter { srcWords[it] != dstWords[it] }
            if (diffs.size == 1) {
                val from = srcWords[diffs[0]].trim { !it.isLetterOrDigit() }
                val to = dstWords[diffs[0]].trim { !it.isLetterOrDigit() }
                if (from.length >= 2 && to.isNotEmpty()) return from to to
            }
        }
        if (srcWords.size in 1..6 && dstWords.size in 1..6) return src to dst
        return null
    }

    fun expectedField(snapshot: FieldSnapshot, spoken: String): String =
        FieldComposer.render(snapshot, spoken).text
}
