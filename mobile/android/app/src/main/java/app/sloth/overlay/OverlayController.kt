package app.sloth.overlay

import android.accessibilityservice.AccessibilityService
import android.graphics.PixelFormat
import android.graphics.Rect
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.ImageView
import app.sloth.R
import app.sloth.SlothPrefs
import app.sloth.device.DeviceProfile

class OverlayController(
    private val service: AccessibilityService
) {
    private val wm = service.getSystemService(WindowManager::class.java)
    private val prefs = SlothPrefs(service)
    private var bubble: ImageView? = null
    private var creature: PixelCreatureView? = null
    private var bubbleParams: WindowManager.LayoutParams? = null
    var onBubbleTap: (() -> Unit)? = null
    var onBubbleDismiss: (() -> Unit)? = null

    fun showBubble(keyboardTop: Int) {
        if (bubble != null) {
            updateBubbleY(keyboardTop)
            return
        }
        val view =
            ImageView(service).apply {
                setImageResource(R.drawable.sloth_anim_bubble_idle)
                scaleType = ImageView.ScaleType.FIT_CENTER
                setBackgroundColor(0x00000000)
                post {
                    (drawable as? android.graphics.drawable.AnimationDrawable)?.start()
                }
                contentDescription = service.getString(R.string.bubble_desc)
            }
        val size = (64 * service.resources.displayMetrics.density).toInt()
        val params = overlayParams(size, size)
        val dm = service.resources.displayMetrics
        params.x = if (prefs.bubbleX != Int.MIN_VALUE) prefs.bubbleX else dm.widthPixels - size - 24
        params.y = if (prefs.bubbleY != Int.MIN_VALUE) prefs.bubbleY else (keyboardTop - size - 16).coerceAtLeast(24)
        attachDrag(view, params)
        wm.addView(view, params)
        bubble = view
        bubbleParams = params
    }

    fun hideBubble() {
        bubble?.let { runCatching { wm.removeView(it) } }
        bubble = null
        bubbleParams = null
    }

    fun showCreature(bounds: Rect) {
        if (!prefs.creatureEnabled) return
        if (!DeviceProfile.resolve(service, prefs.powerPreference).enableCreatureAnimation) return
        if (creature == null) {
            val view = PixelCreatureView(service)
            val size = (48 * service.resources.displayMetrics.density).toInt()
            val params =
                overlayParams(size, size).apply {
                    flags = flags or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                }
            wm.addView(view, params)
            creature = view
        }
        val params = creature?.layoutParams as? WindowManager.LayoutParams ?: return
        params.x = bounds.left
        params.y = (bounds.top - params.height).coerceAtLeast(0)
        creature?.let { wm.updateViewLayout(it, params) }
        creature?.constructing = true
    }

    fun hideCreature() {
        creature?.constructing = false
        creature?.let { runCatching { wm.removeView(it) } }
        creature = null
    }

    fun setConstructing(active: Boolean) {
        creature?.constructing = active
    }

    private fun updateBubbleY(keyboardTop: Int) {
        val params = bubbleParams ?: return
        if (prefs.bubbleY != Int.MIN_VALUE) return
        val size = params.height
        params.y = (keyboardTop - size - 16).coerceAtLeast(24)
        bubble?.let { wm.updateViewLayout(it, params) }
    }

    private fun overlayParams(w: Int, h: Int): WindowManager.LayoutParams =
        WindowManager
            .LayoutParams(
                w,
                h,
                WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                    WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
                PixelFormat.TRANSLUCENT
            ).apply {
                gravity = Gravity.TOP or Gravity.START
            }

    private fun attachDrag(view: View, params: WindowManager.LayoutParams) {
        var downX = 0f
        var downY = 0f
        var startX = 0
        var startY = 0
        var dragged = false
        var longPress = false
        view.setOnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downX = ev.rawX
                    downY = ev.rawY
                    startX = params.x
                    startY = params.y
                    dragged = false
                    longPress = false
                    view.postDelayed({
                        if (!dragged) {
                            longPress = true
                            onBubbleDismiss?.invoke()
                        }
                    }, 600)
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (ev.rawX - downX).toInt()
                    val dy = (ev.rawY - downY).toInt()
                    if (kotlin.math.abs(dx) > 8 || kotlin.math.abs(dy) > 8) {
                        dragged = true
                        params.x = startX + dx
                        params.y = startY + dy
                        wm.updateViewLayout(view, params)
                    }
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    if (dragged) {
                        prefs.bubbleX = params.x
                        prefs.bubbleY = params.y
                    } else if (!longPress) {
                        onBubbleTap?.invoke()
                    }
                    true
                }
                else -> false
            }
        }
    }
}
