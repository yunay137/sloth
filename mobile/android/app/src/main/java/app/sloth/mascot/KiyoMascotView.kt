package app.sloth.mascot

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import app.sloth.device.DeviceProfile
import kotlin.math.sin

/**
 * Vector Kiyo cat: pointed ears, ring eyes, no mouth.
 * Idle bob, blink, glance, and ear twitch stay on a ~24 fps timer.
 * Listening adds a cyan glow pulse and one orbiting ring.
 */
class KiyoMascotView
    @JvmOverloads
    constructor(
        context: Context,
        attrs: AttributeSet? = null
    ) : View(context, attrs) {
        enum class Mood { IDLE, LISTENING }

        var mood: Mood = Mood.IDLE
            set(value) {
                if (field != value) {
                    field = value
                    invalidate()
                }
            }

        /** 0 quiet .. 1 loud. Cheap RMS from the capture loop. */
        var voiceLevel: Float = 0f
            set(value) {
                field = value.coerceIn(0f, 1f)
            }

        private val reduced = DeviceProfile.reducedMotion(context)
        private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
        }
        private val head = Path()
        private val leftEar = Path()
        private val rightEar = Path()
        private val started = SystemClock.uptimeMillis()
        private val tick =
            object : Runnable {
                override fun run() {
                    if (!isAttachedToWindow || reduced) return
                    invalidate()
                    postDelayed(this, 42)
                }
            }

        override fun onAttachedToWindow() {
            super.onAttachedToWindow()
            if (!reduced) post(tick)
        }

        override fun onDetachedFromWindow() {
            removeCallbacks(tick)
            super.onDetachedFromWindow()
        }

        override fun onDraw(canvas: Canvas) {
            val w = width.toFloat().coerceAtLeast(1f)
            val h = height.toFloat().coerceAtLeast(1f)
            val t = if (reduced) 0f else (SystemClock.uptimeMillis() - started) / 1000f
            val listening = mood == Mood.LISTENING
            val bob = if (reduced || listening) 0f else sin(t * 2.1f) * h * 0.028f
            val blink = blinkAmount(t)
            val glance = if (reduced) 0f else sin(t * 0.55f) * 0.18f
            val twitch = if (reduced) 0f else earTwitch(t)

            canvas.save()
            canvas.translate(0f, bob)
            val s = minOf(w, h)
            canvas.translate((w - s) / 2f, (h - s) / 2f)
            canvas.scale(s / 100f, s / 100f)

            buildHead(head)
            if (listening) {
                val pulse = 0.45f + 0.55f * (0.5f + 0.5f * sin(t * 4.2f))
                stroke.color = CYAN
                stroke.strokeWidth = 3.2f + voiceLevel * 2.4f
                stroke.alpha = (90 + 120 * pulse).toInt().coerceIn(0, 255)
                canvas.drawPath(head, stroke)
                drawOrbit(canvas, t)
            } else {
                stroke.color = CYAN
                stroke.strokeWidth = 2.2f
                stroke.alpha = 150
                canvas.drawPath(head, stroke)
            }

            fill.color = PINK
            fill.alpha = 255
            canvas.drawPath(head, fill)

            canvas.save()
            canvas.rotate(-twitch * 8f, 28f, 30f)
            buildInnerEar(leftEar, left = true)
            fill.color = PURPLE
            canvas.drawPath(leftEar, fill)
            canvas.restore()

            canvas.save()
            canvas.rotate(twitch * 6f, 72f, 30f)
            buildInnerEar(rightEar, left = false)
            fill.color = PURPLE
            canvas.drawPath(rightEar, fill)
            canvas.restore()

            drawEye(canvas, 36f, 58f, blink, glance, listening)
            drawEye(canvas, 64f, 58f, blink, glance, listening)
            canvas.restore()
        }

        private fun drawOrbit(canvas: Canvas, t: Float) {
            val oval = RectF(8f, 62f, 92f, 92f)
            stroke.color = CYAN
            stroke.strokeWidth = 2.4f
            stroke.alpha = 210
            canvas.save()
            canvas.rotate((t * 70f) % 360f, 50f, 76f)
            canvas.drawArc(oval, 200f, 150f, false, stroke)
            stroke.color = PINK
            stroke.alpha = 180
            canvas.drawArc(oval, 20f, 70f, false, stroke)
            canvas.restore()
        }

        private fun drawEye(
            canvas: Canvas,
            cx: Float,
            cy: Float,
            blink: Float,
            glance: Float,
            listening: Boolean
        ) {
            val open = (1f - blink).coerceIn(0.08f, 1f)
            val grow = if (listening) 1f + voiceLevel * 0.12f else 1f
            canvas.save()
            canvas.scale(grow, open * grow, cx, cy)
            stroke.color = if (listening) CYAN else RING
            stroke.strokeWidth = 4.6f
            stroke.alpha = 255
            canvas.drawCircle(cx, cy, 11.2f, stroke)
            fill.color = PUPIL
            fill.alpha = 255
            canvas.drawCircle(cx + glance * 3.2f, cy + 0.6f, 4.4f, fill)
            canvas.restore()
        }

        private fun blinkAmount(t: Float): Float {
            if (reduced) return 0f
            val phase = t % 3.6f
            return if (phase > 3.42f) ((phase - 3.42f) / 0.18f).coerceAtMost(1f) else 0f
        }

        private fun earTwitch(t: Float): Float {
            val phase = t % 5.4f
            return if (phase > 5.15f) sin((phase - 5.15f) / 0.25f * Math.PI).toFloat() else 0f
        }

        companion object {
            const val PINK = 0xFFFF4EAE.toInt()
            const val PURPLE = 0xFF7A3FE0.toInt()
            const val CYAN = 0xFF3DFFE0.toInt()
            const val RING = 0xFFFFF6FB.toInt()
            const val PUPIL = 0xFF1A1020.toInt()

            fun buildHead(path: Path) {
                path.reset()
                path.moveTo(20f, 40f)
                path.lineTo(15f, 16f)
                path.quadTo(18f, 4f, 30f, 16f)
                path.lineTo(40f, 34f)
                path.quadTo(50f, 28f, 60f, 34f)
                path.lineTo(70f, 16f)
                path.quadTo(82f, 4f, 85f, 16f)
                path.lineTo(80f, 40f)
                path.cubicTo(96f, 50f, 95f, 76f, 78f, 90f)
                path.cubicTo(64f, 100f, 36f, 100f, 22f, 90f)
                path.cubicTo(5f, 76f, 4f, 50f, 20f, 40f)
                path.close()
            }

            fun buildInnerEar(path: Path, left: Boolean) {
                path.reset()
                if (left) {
                    path.moveTo(24f, 34f)
                    path.lineTo(22f, 18f)
                    path.lineTo(34f, 30f)
                } else {
                    path.moveTo(76f, 34f)
                    path.lineTo(78f, 18f)
                    path.lineTo(66f, 30f)
                }
                path.close()
            }
        }
    }
