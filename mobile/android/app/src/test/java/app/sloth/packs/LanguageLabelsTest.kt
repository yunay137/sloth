package app.sloth.packs

import org.junit.Assert.assertEquals
import org.junit.Test

class LanguageLabelsTest {
    @Test
    fun namesKnownLanguages() {
        assertEquals("English", LanguageLabels.label("en"))
        assertEquals("Hindi", LanguageLabels.label("hi-Deva"))
        assertEquals("Tamil", LanguageLabels.label("ta"))
    }

    @Test
    fun keepsUnknownCodes() {
        assertEquals("xx", LanguageLabels.label("xx"))
    }
}
