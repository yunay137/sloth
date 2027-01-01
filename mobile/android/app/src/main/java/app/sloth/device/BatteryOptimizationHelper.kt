package app.sloth.device

import android.app.ActivityManager
import android.app.usage.UsageStatsManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings

enum class OemBatteryFamily(
    val displayName: String,
    val guidance: String
) {
    STOCK_ANDROID(
        "Android",
        "Sloth works in Optimized and Battery Saver modes with zero background polling. If the keyboard bubble disappears while typing, set Sloth battery usage to Unrestricted."
    ),
    XIAOMI_MIUI_HYPEROS(
        "Xiaomi / HyperOS / MIUI",
        "MIUI/HyperOS can stop accessibility bubbles in the background. If the bubble disappears, open App Info -> Battery saver -> No restrictions and enable Autostart."
    ),
    SAMSUNG_ONEUI(
        "Samsung One UI",
        "Samsung Adaptive Battery can put rarely opened apps into Deep Sleep. If the bubble stops appearing, open App Info -> Battery -> Unrestricted."
    ),
    OPPO_ONEPLUS_REALME(
        "OnePlus / Oppo / Realme",
        "ColorOS/OxygenOS battery optimization may suspend accessibility overlays. If the bubble stops showing, set Battery usage -> Allow background activity."
    ),
    VIVO_IQOO(
        "Vivo / iQOO",
        "Funtouch/OriginOS can restrict accessibility services. If the bubble disappears, open App Info -> Battery -> High background power consumption."
    ),
    HUAWEI_HONOR(
        "Huawei / Honor",
        "EMUI/MagicOS App Launch can close accessibility helpers. If the bubble disappears, open App Launch -> Manage manually -> enable Auto-launch and Run in background."
    )
}

data class BatteryOptimizationStatus(
    val isIgnoringOptimizations: Boolean,
    val isBackgroundRestricted: Boolean,
    val isStandbyRestricted: Boolean,
    val isBatterySaverOn: Boolean,
    val oemFamily: OemBatteryFamily
) {
    fun summary(): String =
        when {
            isBackgroundRestricted -> "Restricted (OS may pause the keyboard bubble)"
            isStandbyRestricted -> "Standby restricted (bubble may sleep when idle)"
            isBatterySaverOn -> "Battery Saver active (Sloth switched to ultra-low power)"
            isIgnoringOptimizations -> "Unrestricted (bubble stays responsive)"
            else -> "Optimized (compatible; zero idle battery drain)"
        }
}

/**
 * Inspects Android Doze, App Standby, Background Restriction, and OEM battery managers,
 * and opens Play-Store-compliant battery settings without requesting disallowed permissions.
 */
object BatteryOptimizationHelper {
    fun detectOemFamily(manufacturer: String?, brand: String? = null): OemBatteryFamily {
        val m = "${manufacturer.orEmpty()} ${brand.orEmpty()}".lowercase()
        return when {
            "xiaomi" in m || "redmi" in m || "poco" in m -> OemBatteryFamily.XIAOMI_MIUI_HYPEROS
            "samsung" in m -> OemBatteryFamily.SAMSUNG_ONEUI
            "oneplus" in m || "oppo" in m || "realme" in m -> OemBatteryFamily.OPPO_ONEPLUS_REALME
            "vivo" in m || "iqoo" in m -> OemBatteryFamily.VIVO_IQOO
            "huawei" in m || "honor" in m -> OemBatteryFamily.HUAWEI_HONOR
            else -> OemBatteryFamily.STOCK_ANDROID
        }
    }

    fun inspect(context: Context): BatteryOptimizationStatus {
        val app = context.applicationContext
        val pm = app.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val am = app.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager

        val ignoring = pm?.isIgnoringBatteryOptimizations(app.packageName) == true
        val saver = pm?.isPowerSaveMode == true
        val bgRestricted =
            if (Build.VERSION.SDK_INT >= 28) {
                am?.isBackgroundRestricted == true
            } else {
                false
            }
        val standbyRestricted =
            if (Build.VERSION.SDK_INT >= 28) {
                val usm = app.getSystemService(Context.USAGE_STATS_SERVICE) as? UsageStatsManager
                val bucket = runCatching { usm?.appStandbyBucket ?: 0 }.getOrDefault(0)
                bucket >= UsageStatsManager.STANDBY_BUCKET_RARE
            } else {
                false
            }

        return BatteryOptimizationStatus(
            isIgnoringOptimizations = ignoring,
            isBackgroundRestricted = bgRestricted,
            isStandbyRestricted = standbyRestricted,
            isBatterySaverOn = saver,
            oemFamily = detectOemFamily(Build.MANUFACTURER, Build.BRAND)
        )
    }

    /**
     * Opens the system battery settings screen cleanly (Play-Store compliant — does NOT request
     * REQUEST_IGNORE_BATTERY_OPTIMIZATIONS). Falls back to App Details if unavailable on an OEM ROM.
     */
    fun openBatterySettings(context: Context) {
        val candidates =
            listOf(
                Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS),
                Intent(
                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.fromParts("package", context.packageName, null)
                )
            )
        for (intent in candidates) {
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            val resolved = intent.resolveActivity(context.packageManager)
            if (resolved != null) {
                val opened = runCatching { context.startActivity(intent) }.isSuccess
                if (opened) return
            }
        }
    }
}
