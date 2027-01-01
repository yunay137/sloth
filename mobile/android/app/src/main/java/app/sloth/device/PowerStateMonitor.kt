package app.sloth.device

import android.app.ActivityManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager

/**
 * On-demand listener for Android Battery Saver, battery percentage/charging state,
 * and thermal throttling status. Registered only while dictation or settings UI is active —
 * zero background polling and zero wake locks when idle.
 */
class PowerStateMonitor(
    context: Context,
    private val onChange: (PowerSnapshot) -> Unit
) {
    private val appContext = context.applicationContext
    private var started = false
    private var thermalListener: Any? = null

    private val receiver =
        object : BroadcastReceiver() {
            override fun onReceive(ctx: Context?, intent: Intent?) {
                onChange(snapshot(appContext))
            }
        }

    fun start() {
        if (started) return
        started = true
        val filter =
            IntentFilter().apply {
                addAction(PowerManager.ACTION_POWER_SAVE_MODE_CHANGED)
                addAction(Intent.ACTION_BATTERY_CHANGED)
                addAction(Intent.ACTION_BATTERY_LOW)
                addAction(Intent.ACTION_BATTERY_OKAY)
            }
        if (Build.VERSION.SDK_INT >= 33) {
            appContext.registerReceiver(receiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            appContext.registerReceiver(receiver, filter)
        }
        if (Build.VERSION.SDK_INT >= 29) {
            val pm = appContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
            if (pm != null) {
                val listener =
                    PowerManager.OnThermalStatusChangedListener {
                        onChange(snapshot(appContext))
                    }
                runCatching {
                    pm.addThermalStatusListener(listener)
                    thermalListener = listener
                }
            }
        }
    }

    fun stop() {
        if (!started) return
        started = false
        runCatching { appContext.unregisterReceiver(receiver) }
        if (Build.VERSION.SDK_INT >= 29) {
            val pm = appContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
            val listener = thermalListener as? PowerManager.OnThermalStatusChangedListener
            if (pm != null && listener != null) {
                runCatching { pm.removeThermalStatusListener(listener) }
            }
            thermalListener = null
        }
    }

    companion object {
        fun snapshot(context: Context): PowerSnapshot {
            val app = context.applicationContext
            val pm = app.getSystemService(Context.POWER_SERVICE) as? PowerManager
            val am = app.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager

            val batterySaverOn = pm?.isPowerSaveMode == true
            val bgRestricted =
                if (Build.VERSION.SDK_INT >= 28) {
                    am?.isBackgroundRestricted == true
                } else {
                    false
                }

            val batteryIntent = runCatching {
                app.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            }.getOrNull()
            val level = batteryIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
            val scale = batteryIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
            val pct =
                if (level >= 0 && scale > 0) ((level * 100) / scale).coerceIn(0, 100) else 100
            val status = batteryIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
            val plugged = batteryIntent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
            val charging =
                plugged != 0 ||
                    status == BatteryManager.BATTERY_STATUS_CHARGING ||
                    status == BatteryManager.BATTERY_STATUS_FULL

            val thermal =
                if (Build.VERSION.SDK_INT >= 29 && pm != null) {
                    mapThermalStatus(pm.currentThermalStatus)
                } else {
                    ThermalLevel.NOMINAL
                }

            return PowerSnapshot(
                batterySaverOn = batterySaverOn,
                batteryPct = pct,
                isCharging = charging,
                thermalLevel = thermal,
                backgroundRestricted = bgRestricted
            )
        }

        fun mapThermalStatus(status: Int): ThermalLevel =
            when {
                status >= PowerManager.THERMAL_STATUS_SEVERE -> ThermalLevel.SEVERE
                status == PowerManager.THERMAL_STATUS_MODERATE -> ThermalLevel.MODERATE
                status == PowerManager.THERMAL_STATUS_LIGHT -> ThermalLevel.LIGHT
                else -> ThermalLevel.NOMINAL
            }
    }
}
