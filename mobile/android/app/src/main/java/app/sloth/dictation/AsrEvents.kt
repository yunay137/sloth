package app.sloth.dictation

data class AsrWord(
    val text: String
)

sealed class AsrEvent {
    data class Partial(
        val open: List<AsrWord>,
        val tail: List<AsrWord>
    ) : AsrEvent()

    data class Commit(
        val words: List<AsrWord>
    ) : AsrEvent()
}

object AsrEventParser {
    fun parse(json: String): List<AsrEvent> {
        val events = mutableListOf<AsrEvent>()
        val trimmed = json.trim()
        if (trimmed.isEmpty() || trimmed == "[]") return events
        val objects = splitTopObjects(trimmed)
        for (obj in objects) {
            when {
                obj.contains("\"type\":\"partial\"") || obj.contains("\"type\": \"partial\"") -> {
                    events += AsrEvent.Partial(wordsIn(obj, "open"), wordsIn(obj, "tail"))
                }
                obj.contains("\"type\":\"commit\"") || obj.contains("\"type\": \"commit\"") -> {
                    events += AsrEvent.Commit(wordsIn(obj, "words"))
                }
            }
        }
        return events
    }

    fun joinWords(words: List<AsrWord>): String {
        if (words.isEmpty()) return ""
        val sb = StringBuilder()
        for (w in words) {
            val t = w.text.trim()
            if (t.isEmpty()) continue
            if (sb.isNotEmpty() && !sb.last().isWhitespace() && t[0] !in ",.?!:;।॥") {
                sb.append(' ')
            }
            sb.append(t)
        }
        return sb.toString()
    }

    private fun wordsIn(obj: String, key: String): List<AsrWord> {
        val marker = "\"$key\""
        val idx = obj.indexOf(marker)
        if (idx < 0) return emptyList()
        val start = obj.indexOf('[', idx)
        if (start < 0) return emptyList()
        val end = matchingBracket(obj, start)
        if (end < 0) return emptyList()
        val body = obj.substring(start + 1, end)
        val out = mutableListOf<AsrWord>()
        var i = 0
        while (i < body.length) {
            val tIdx = body.indexOf("\"text\"", i)
            if (tIdx < 0) break
            val colon = body.indexOf(':', tIdx)
            val q1 = body.indexOf('"', colon + 1)
            if (q1 < 0) break
            val text = readJsonString(body, q1)
            out += AsrWord(text.first)
            i = text.second
        }
        return out
    }

    private fun readJsonString(s: String, quoteIndex: Int): Pair<String, Int> {
        val sb = StringBuilder()
        var i = quoteIndex + 1
        while (i < s.length) {
            val c = s[i]
            if (c == '\\' && i + 1 < s.length) {
                sb.append(s[i + 1])
                i += 2
                continue
            }
            if (c == '"') return sb.toString() to (i + 1)
            sb.append(c)
            i++
        }
        return sb.toString() to s.length
    }

    private fun matchingBracket(s: String, start: Int): Int {
        var depth = 0
        for (i in start until s.length) {
            when (s[i]) {
                '[' -> depth++
                ']' -> {
                    depth--
                    if (depth == 0) return i
                }
            }
        }
        return -1
    }

    private fun splitTopObjects(arrayJson: String): List<String> {
        val inner = arrayJson.trim().removePrefix("[").removeSuffix("]")
        val out = mutableListOf<String>()
        var depth = 0
        var start = -1
        for (i in inner.indices) {
            when (inner[i]) {
                '{' -> {
                    if (depth == 0) start = i
                    depth++
                }
                '}' -> {
                    depth--
                    if (depth == 0 && start >= 0) {
                        out += inner.substring(start, i + 1)
                        start = -1
                    }
                }
            }
        }
        return out
    }
}
