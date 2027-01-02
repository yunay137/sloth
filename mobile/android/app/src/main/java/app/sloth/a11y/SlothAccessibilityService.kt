package app.sloth.a11y

import android.accessibilityservice.AccessibilityService
import android.content.ClipboardManager
import android.graphics.Rect
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import app.sloth.SlothPrefs
import app.sloth.dictation.DictationController
import app.sloth.overlay.OverlayController
import app.sloth.service.DictationMicService

class SlothAccessibilityService : AccessibilityService() {
    private lateinit var overlay: OverlayController
    private lateinit var prefs: SlothPrefs
    private var dictation: DictationController? = null
    private var focused: AccessibilityNodeInfo? = null
    private var pendingLearn: PendingLearn? = null

    private data class PendingLearn(
        val snapshot: app.sloth.dictation.FieldSnapshot,
        val spoken: String
    )

    override fun onServiceConnected() {
        instance = this
        prefs = SlothPrefs(this)
        overlay = OverlayController(this)
        overlay.onBubbleTap = { toggleDictation() }
        overlay.onBubbleDismiss = {
            overlay.hideBubble()
            prefs.overlayEnabled = false
        }
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (!prefs.overlayEnabled) {
            overlay.hideBubble()
            return
        }
        refreshFocus()
        maybeLearnFromEdit(event)
    }

    override fun onInterrupt() {
        stopDictation()
        overlay.hideBubble()
        overlay.hideCreature()
    }

    override fun onDestroy() {
        stopDictation()
        overlay.hideBubble()
        overlay.hideCreature()
        if (instance === this) instance = null
        super.onDestroy()
    }

    private fun refreshFocus() {
        val root = rootInActiveWindow
        val node = root?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        val imeTop = keyboardTop()
        val keyboardVisible = imeTop < resources.displayMetrics.heightPixels - 8
        if (node != null && node.isEditable && !FieldInserter.isBlocked(node) && keyboardVisible) {
            focused = node
            overlay.showBubble(imeTop)
        } else if (dictation?.isRunning != true) {
            overlay.hideBubble()
            overlay.hideCreature()
        }
    }

    private fun keyboardTop(): Int {
        val wins = windows ?: return resources.displayMetrics.heightPixels
        for (w in wins) {
            if (w.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD) {
                val r = Rect()
                w.getBoundsInScreen(r)
                if (r.height() > 80) return r.top
            }
        }
        return resources.displayMetrics.heightPixels
    }

    private fun toggleDictation() {
        if (dictation?.isRunning == true) {
            stopDictation()
        } else {
            startDictation()
        }
    }

    private fun startDictation() {
        val node = focused ?: rootInActiveWindow?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        if (node == null || FieldInserter.isBlocked(node)) {
            return
        }
        val snap = FieldInserter.snapshot(node)
        val clipboard = getSystemService(ClipboardManager::class.java)
        DictationMicService.start(this)
        val controller =
            DictationController(
                context = this,
                onVisibleText = { text, _ ->
                    val live = focused ?: node
                    FieldInserter.apply(live, snap, text, clipboard)
                    val cfg = dictation?.activeConfig
                    if (cfg == null || cfg.enableCreatureAnimation) {
                        val bounds = Rect()
                        live.getBoundsInScreen(bounds)
                        overlay.showCreature(cursorBounds(live, bounds))
                    } else {
                        overlay.hideCreature()
                    }
                },
                onError = {
                    overlay.hideCreature()
                    DictationMicService.stop(this)
                },
                onStopped = { text ->
                    val live = focused ?: node
                    FieldInserter.apply(live, snap, text, clipboard)
                    overlay.hideCreature()
                    DictationMicService.stop(this)
                    pendingLearn =
                        if (text.isNotBlank()) PendingLearn(snap, text) else null
                },
                onProfileChanged = { cfg ->
                    if (!cfg.enableCreatureAnimation) {
                        overlay.hideCreature()
                    }
                },
                onLevel = { level -> overlay.setListening(true, level) }
            )
        dictation = controller
        val appName = node.packageName?.toString()
        if (!controller.start(contextHint = listOfNotNull(appName, snap.prefix).joinToString(" ").takeLast(160))) {
            dictation = null
            overlay.setListening(false)
            DictationMicService.stop(this)
        } else {
            overlay.setListening(true)
        }
    }

    private fun stopDictation() {
        dictation?.stop()
        dictation?.release()
        dictation = null
        overlay.setListening(false)
        overlay.hideCreature()
        DictationMicService.stop(this)
    }

    private fun maybeLearnFromEdit(event: AccessibilityEvent?) {
        val pending = pendingLearn ?: return
        if (event?.eventType != AccessibilityEvent.TYPE_VIEW_TEXT_CHANGED) return
        val field = event.source?.text?.toString() ?: focused?.text?.toString().orEmpty()
        val span = app.sloth.learn.EditLearner.dictatedSpan(pending.snapshot, field) ?: return
        if (span.equals(pending.spoken.trim(), ignoreCase = true)) return
        app.sloth.learn.EditLearner.remember(this, pending.spoken, span)
        pendingLearn = null
    }

    private fun cursorBounds(node: AccessibilityNodeInfo, field: Rect): Rect {
        val extras = node.extras
        val left = extras?.getInt("android.view.accessibility.extra.EXTRA_DATA_TEXT_CHARACTER_LOCATION_KEY", -1) ?: -1
        if (left >= 0) {
            return Rect(field.left + left, field.top, field.left + left + 8, field.bottom)
        }
        val text = node.text?.toString().orEmpty()
        val sel = node.textSelectionEnd.coerceAtLeast(0)
        val frac = if (text.isEmpty()) 0f else (sel.toFloat() / text.length.coerceAtLeast(1))
        val x = field.left + (field.width() * frac).toInt()
        return Rect(x, field.bottom - 8, x + 8, field.bottom)
    }

    companion object {
        @Volatile var instance: SlothAccessibilityService? = null
    }
}
