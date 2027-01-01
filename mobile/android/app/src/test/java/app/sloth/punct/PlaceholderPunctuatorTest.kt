package app.sloth.punct

import org.junit.Assert.assertEquals
import org.junit.Test

class PlaceholderPunctuatorTest {
    private val p = PlaceholderPunctuator()

    @Test
    fun addsTerminalStopAndCapitalizesLatin() {
        assertEquals("Hello there.", p.restore("hello there", "en", true))
        assertEquals("What time is it?", p.restore("what time is it", "en", true))
        assertEquals("Hello there", p.restore("hello there", "en", false))
    }

    @Test
    fun usesDandaForIndicFinals() {
        assertEquals("नमस्ते दुनिया।", p.restore("नमस्ते दुनिया", "hi", true))
    }
}
