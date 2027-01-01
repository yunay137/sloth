package app.sloth.punct

import org.junit.Assert.assertEquals
import org.junit.Test

class EnginePunctuatorTest {
    private val p = EnginePunctuator()

    @Test
    fun partialsStayUnpunctuated() {
        assertEquals("hello there", p.restore("hello there", "en", isFinal = false))
    }
}
