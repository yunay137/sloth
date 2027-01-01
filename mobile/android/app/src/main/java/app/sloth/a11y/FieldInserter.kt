package app.sloth.a11y

import android.content.ClipData
import android.content.ClipboardManager
import android.os.Bundle
import android.view.accessibility.AccessibilityNodeInfo
import app.sloth.dictation.FieldComposer
import app.sloth.dictation.FieldSnapshot

object FieldInserter {
    fun snapshot(node: AccessibilityNodeInfo): FieldSnapshot {
        val text = node.text?.toString().orEmpty()
        val start = node.textSelectionStart.coerceAtLeast(0).coerceAtMost(text.length)
        val end = node.textSelectionEnd.coerceAtLeast(0).coerceAtMost(text.length)
        val a = minOf(start, end)
        val b = maxOf(start, end)
        return FieldSnapshot(prefix = text.substring(0, a), suffix = text.substring(b))
    }

    fun apply(
        node: AccessibilityNodeInfo,
        snapshot: FieldSnapshot,
        dictated: String,
        clipboard: ClipboardManager
    ): Boolean {
        val rendered = FieldComposer.render(snapshot, dictated)
        if (node.text?.toString() == rendered.text) return true
        val args =
            Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, rendered.text)
            }
        if (node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
            val sel =
                Bundle().apply {
                    putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, rendered.cursor)
                    putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, rendered.cursor)
                }
            node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, sel)
            return true
        }
        clipboard.setPrimaryClip(ClipData.newPlainText("sloth", rendered.text))
        node.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        val sel =
            Bundle().apply {
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, 0)
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, node.text?.length ?: 0)
            }
        node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, sel)
        return node.performAction(AccessibilityNodeInfo.ACTION_PASTE)
    }

    fun isBlocked(node: AccessibilityNodeInfo): Boolean {
        if (node.isPassword) return true
        return !node.isEditable
    }
}
