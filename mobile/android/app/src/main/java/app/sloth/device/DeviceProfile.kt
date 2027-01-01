package app.sloth.device

import android.app.ActivityManager
import android.content.Context
import android.os.Build

object DeviceProfile {
    fun isLowEnd(context: Context): Boolean {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mem = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mem)
        val ramMb = mem.totalMem / (1024 * 1024)
        val cores = Runtime.getRuntime().availableProcessors()
        val lowRam = am.isLowRamDevice
        return lowRam || ramMb < 3072 || cores <= 4
    }

    fun threads(context: Context): Int {
        val cores = Runtime.getRuntime().availableProcessors()
        return if (isLowEnd(context)) 1 else cores.coerceAtMost(2)
    }

    fun instantHopMs(context: Context): Int = if (isLowEnd(context)) 0 else 80

    fun reducedMotion(context: Context): Boolean =
        try {
            android.provider.Settings.Global.getFloat(
                context.contentResolver,
                android.provider.Settings.Global.ANIMATOR_DURATION_SCALE,
                1f
            ) == 0f
        } catch (_: Exception) {
            false
        }

    fun abiSummary(): String = Build.SUPPORTED_ABIS.joinToString()
}
