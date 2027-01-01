package app.sloth.overlay

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.os.SystemClock
import android.view.View
import app.sloth.device.DeviceProfile

/**
 * Cheap sprite-sheet renderer driven by [SpriteManifest].
 * No animation libraries. Honors reduced-motion by freezing on the idle frame.
 */
class PixelCreatureView(
    context: Context
) : View(context) {
    private val manifest = SpriteManifestLoader.load(context)
    private val sheet: Bitmap = decodeDrawable(manifest.sheet)
    private val star: Bitmap = decodeDrawable(manifest.star)
    private val paint = Paint().apply { isFilterBitmap = false }
    private val stars = ArrayDeque<Star>()
    private var clipFrame = 0
    private var lastTick = 0L
    private val reduced = DeviceProfile.reducedMotion(context)
    var constructing: Boolean = false
        set(value) {
            field = value
            invalidate()
        }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val size = (48 * resources.displayMetrics.density).toInt()
        setMeasuredDimension(size, size)
    }

    override fun onDraw(canvas: Canvas) {
        val now = SystemClock.uptimeMillis()
        val clip = if (constructing && !reduced) manifest.clip("build") else manifest.clip("idle")
        if (!reduced && constructing && now - lastTick > clip.frameMs) {
            clipFrame = (clipFrame + 1) % clip.frames.size.coerceAtLeast(1)
            lastTick = now
            if (clipFrame == 1 || clipFrame == 3) spawnStar()
        }
        val sheetIndex = clip.frames.getOrElse(if (reduced) 0 else clipFrame) { 0 }
        val fw = manifest.frameWidth
        val fh = manifest.frameHeight
        val src = Rect(sheetIndex * fw, 0, sheetIndex * fw + fw, fh)
        val dst = Rect(0, height / 4, width, height)
        canvas.drawBitmap(sheet, src, dst, paint)

        val it = stars.iterator()
        while (it.hasNext()) {
            val s = it.next()
            val age = now - s.born
            if (age > 700) {
                it.remove()
                continue
            }
            paint.alpha = (255 * (1f - age / 700f)).toInt().coerceIn(0, 255)
            canvas.drawBitmap(star, s.x, s.y - age / 18f, paint)
        }
        paint.alpha = 255
        if (!reduced && (constructing || stars.isNotEmpty())) {
            postInvalidateOnAnimation()
        }
    }

    private fun spawnStar() {
        if (stars.size > 8) stars.removeFirst()
        stars.addLast(Star(width * 0.55f, height * 0.2f, SystemClock.uptimeMillis()))
    }

    private fun decodeDrawable(name: String): Bitmap {
        val id = resources.getIdentifier(name, "drawable", context.packageName)
        return BitmapFactory.decodeResource(resources, id)
    }

    private data class Star(
        val x: Float,
        val y: Float,
        val born: Long
    )
}
