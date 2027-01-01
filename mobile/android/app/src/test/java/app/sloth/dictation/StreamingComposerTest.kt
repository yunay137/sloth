package app.sloth.dictation

import org.junit.Assert.assertEquals
import org.junit.Test

class StreamingComposerTest {
    @Test
    fun partialsReplaceInsteadOfAppending() {
        val c = StreamingComposer()
        c.apply(AsrEvent.Partial(listOf(AsrWord("hel")), emptyList()))
        assertEquals("hel", c.visibleText())
        c.apply(AsrEvent.Partial(listOf(AsrWord("hello")), emptyList()))
        assertEquals("hello", c.visibleText())
        c.apply(AsrEvent.Commit(listOf(AsrWord("Hello."))))
        assertEquals("Hello.", c.visibleText())
        c.apply(AsrEvent.Partial(listOf(AsrWord("how")), listOf(AsrWord("are"))))
        assertEquals("Hello. how are", c.visibleText())
    }

    @Test
    fun fieldComposerPreservesPrefixSuffixAndCursor() {
        val snap = FieldSnapshot(prefix = "Hi ", suffix = " there")
        val rendered = FieldComposer.render(snap, "friend")
        assertEquals("Hi friend there", rendered.text)
        assertEquals("Hi friend".length, rendered.cursor)
    }

    @Test
    fun parserReadsPartialAndCommit() {
        val partial =
            """[{"type":"partial","open":[{"text":"Hello","start":0.1,"end":0.2}],""" +
                """"tail":[{"text":"there","start":0.2,"end":0.3}]}]"""
        val events = AsrEventParser.parse(partial)
        val p = events.single() as AsrEvent.Partial
        assertEquals("Hello there", AsrEventParser.joinWords(p.open + p.tail))

        val commit = """[{"type":"commit","words":[{"text":"Hello,","start":0.1,"end":0.2},{"text":"world.","start":0.2,"end":0.4}]}]"""
        val c = AsrEventParser.parse(commit).single() as AsrEvent.Commit
        assertEquals("Hello, world.", AsrEventParser.joinWords(c.words))
    }
}
