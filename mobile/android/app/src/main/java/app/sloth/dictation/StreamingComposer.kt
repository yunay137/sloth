package app.sloth.dictation

/**
 * Holds committed dictation plus the live partial span.
 * Partial updates replace the previous partial instead of appending, so the
 * field never duplicates or flickers between hops.
 */
class StreamingComposer {
    private val committed = StringBuilder()
    private var partial: String = ""

    fun reset() {
        committed.setLength(0)
        partial = ""
    }

    fun apply(event: AsrEvent) {
        when (event) {
            is AsrEvent.Partial -> {
                partial = AsrEventParser.joinWords(event.open + event.tail)
            }
            is AsrEvent.Commit -> {
                val piece = AsrEventParser.joinWords(event.words)
                if (piece.isNotEmpty()) {
                    if (committed.isNotEmpty() && !committed.last().isWhitespace()) {
                        committed.append(' ')
                    }
                    committed.append(piece)
                }
                partial = ""
            }
        }
    }

    fun committedText(): String = committed.toString()

    fun visibleText(): String {
        val c = committed.toString()
        return when {
            partial.isEmpty() -> c
            c.isEmpty() -> partial
            c.last().isWhitespace() -> c + partial
            else -> "$c $partial"
        }
    }
}

data class FieldSnapshot(
    val prefix: String,
    val suffix: String
)

data class FieldRender(
    val text: String,
    val cursor: Int
)

object FieldComposer {
    fun render(snapshot: FieldSnapshot, dictated: String): FieldRender {
        val spacerBefore =
            snapshot.prefix.isNotEmpty() &&
                dictated.isNotEmpty() &&
                !snapshot.prefix.last().isWhitespace() &&
                dictated.first() !in ",.?!:;।॥"
        val spacerAfter =
            snapshot.suffix.isNotEmpty() &&
                dictated.isNotEmpty() &&
                !snapshot.suffix.first().isWhitespace() &&
                dictated.last() !in " \n"
        val mid =
            buildString {
                if (spacerBefore) append(' ')
                append(dictated)
                if (spacerAfter) append(' ')
            }
        val text = snapshot.prefix + mid + snapshot.suffix
        val cursor = snapshot.prefix.length + mid.length - if (spacerAfter) 1 else 0
        return FieldRender(text, cursor.coerceIn(0, text.length))
    }
}
