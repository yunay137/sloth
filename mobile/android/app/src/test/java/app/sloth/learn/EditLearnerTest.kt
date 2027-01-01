package app.sloth.learn

import app.sloth.dictation.FieldSnapshot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class EditLearnerTest {
    @Test
    fun learnsASingleCorrectedWord() {
        assertEquals("priya" to "Priya", EditLearner.correction("call priya", "call Priya"))
    }

    @Test
    fun learnsAShortPhraseRewrite() {
        assertEquals("chat gpt" to "ChatGPT", EditLearner.correction("chat gpt", "ChatGPT"))
    }

    @Test
    fun ignoresUnchangedOrHugeEdits() {
        assertNull(EditLearner.correction("hello there", "hello there"))
        assertEquals("hello" to "Hello", EditLearner.correction("hello", "Hello"))
        assertNull(EditLearner.correction("a".repeat(90), "b"))
    }

    @Test
    fun extractsOnlyTheDictatedSpan() {
        val snap = FieldSnapshot(prefix = "Note: ", suffix = " Thanks")
        assertEquals("call Priya", EditLearner.dictatedSpan(snap, "Note: call Priya Thanks"))
        assertNull(EditLearner.dictatedSpan(snap, "Something else"))
    }
}
