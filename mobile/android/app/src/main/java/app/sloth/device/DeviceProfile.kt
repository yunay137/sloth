package app.sloth.device

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import dev.tinyvoice.TinyVoiceEngine
import dev.tinyvoice.TinyVoiceTranscriber

enum class ProcessorTier(val label: String) {
    ULTRA_LOW("Ultra-light"),
    LOW("Efficiency"),
    MID("Balanced"),
    HIGH("Performance")
}

enum class PowerPreference(val key: String) {
    AUTO("auto"),
    ACCURACY("accuracy"),
    BATTERY_SAVER("battery_saver");

    companion object {
        fun fromKey(key: String?): PowerPreference =
            values().firstOrNull { it.key == key } ?: AUTO
    }
}

enum class ThermalLevel {
    NOMINAL,
    LIGHT,
    MODERATE,
    SEVERE
}

data class DeviceCapabilities(
    val cpuCores: Int,
    val bigCores: Int,
    val maxKhz: Int,
    val simdFlags: Int,
    val ramMb: Long,
    val isLowRam: Boolean,
    val arch: String,
    val socModel: String,
    val backendName: String
) {
    val hasNeon: Boolean get() = (simdFlags and TinyVoiceEngine.SIMD_NEON) != 0
    val hasDotProd: Boolean get() = (simdFlags and TinyVoiceEngine.SIMD_DOTPROD) != 0
    val hasFp16: Boolean get() = (simdFlags and TinyVoiceEngine.SIMD_FP16) != 0
    val hasI8mm: Boolean get() = (simdFlags and TinyVoiceEngine.SIMD_I8MM) != 0
    val hasAvx2: Boolean get() = (simdFlags and TinyVoiceEngine.SIMD_AVX2) != 0

    fun simdSummary(): String =
        when {
            hasI8mm -> "ARM64 NEON + I8MM"
            hasDotProd -> "ARM64 NEON + DotProd"
            hasNeon && arch == "arm64" -> "ARM64 NEON (v8.0)"
            hasNeon -> "ARMv7 NEON"
            hasAvx2 -> "x86_64 AVX2 + FMA"
            else -> backendName
        }
}

data class PowerSnapshot(
    val batterySaverOn: Boolean = false,
    val batteryPct: Int = 100,
    val isCharging: Boolean = false,
    val thermalLevel: ThermalLevel = ThermalLevel.NOMINAL,
    val backgroundRestricted: Boolean = false
) {
    val isLowBattery: Boolean get() = !isCharging && batteryPct in 1..15
    val isModerateBattery: Boolean get() = !isCharging && batteryPct in 16..25
}

data class AdaptiveConfig(
    val tier: ProcessorTier,
    val powerMode: Int,
    val threads: Int,
    val beam: Int,
    val instantHopMs: Int,
    val lowCpu: Boolean,
    val vadAggressiveness: Int,
    val maxUtteranceMs: Int,
    val silenceAutoStopMs: Long,
    val idleUnloadMs: Long,
    val enableCreatureAnimation: Boolean,
    val useAudioEffects: Boolean,
    val reason: String
)

object DeviceProfile {
    @Volatile private var cachedCaps: DeviceCapabilities? = null

    /**
     * Pure processor & memory tier classification (unit-tested independently of Android APIs).
     */
    fun classifyTier(caps: DeviceCapabilities): ProcessorTier {
        if (caps.isLowRam || caps.ramMb < 2048L) return ProcessorTier.ULTRA_LOW
        if (caps.arch == "armv7" || (caps.cpuCores <= 4 && !caps.hasDotProd && !caps.hasAvx2)) {
            return ProcessorTier.ULTRA_LOW
        }
        val arm64NoDotProd = caps.arch == "arm64" && !caps.hasDotProd
        if (caps.ramMb < 3584L || arm64NoDotProd || (caps.maxKhz in 1..1_900_000)) {
            return ProcessorTier.LOW
        }
        val hasFastSimd = caps.hasDotProd || caps.hasI8mm || caps.hasAvx2
        val flagshipCpu = caps.cpuCores >= 8 && (caps.bigCores >= 2 || caps.maxKhz >= 2_500_000)
        if (hasFastSimd && caps.ramMb >= 6144L && flagshipCpu) {
            return ProcessorTier.HIGH
        }
        return ProcessorTier.MID
    }

    /**
     * Selects the optimal runtime engine configuration for the device's processor capabilities,
     * live battery/thermal state, and user preference.
     */
    fun resolveConfig(
        caps: DeviceCapabilities,
        power: PowerSnapshot,
        preference: PowerPreference = PowerPreference.AUTO
    ): AdaptiveConfig {
        val tier = classifyTier(caps)

        val base =
            when (tier) {
                ProcessorTier.HIGH ->
                    AdaptiveConfig(
                        tier = tier,
                        powerMode = TinyVoiceTranscriber.POWER_BALANCED,
                        threads = caps.bigCores.coerceIn(2, 3),
                        beam = 4,
                        instantHopMs = 80,
                        lowCpu = false,
                        vadAggressiveness = 1,
                        maxUtteranceMs = 25_000,
                        silenceAutoStopMs = 20_000L,
                        idleUnloadMs = 120_000L,
                        enableCreatureAnimation = true,
                        useAudioEffects = true,
                        reason = "Auto (${tier.label})"
                    )
                ProcessorTier.MID ->
                    AdaptiveConfig(
                        tier = tier,
                        powerMode = TinyVoiceTranscriber.POWER_BALANCED,
                        threads = 2.coerceAtMost(caps.cpuCores.coerceAtLeast(1)),
                        beam = 2,
                        instantHopMs = 100,
                        lowCpu = false,
                        vadAggressiveness = 1,
                        maxUtteranceMs = 20_000,
                        silenceAutoStopMs = 15_000L,
                        idleUnloadMs = 60_000L,
                        enableCreatureAnimation = true,
                        useAudioEffects = true,
                        reason = "Auto (${tier.label})"
                    )
                ProcessorTier.LOW ->
                    AdaptiveConfig(
                        tier = tier,
                        powerMode = TinyVoiceTranscriber.POWER_BALANCED,
                        threads = 1,
                        beam = 1,
                        instantHopMs = 160,
                        lowCpu = false,
                        vadAggressiveness = 1,
                        maxUtteranceMs = 15_000,
                        silenceAutoStopMs = 12_000L,
                        idleUnloadMs = 30_000L,
                        enableCreatureAnimation = false,
                        useAudioEffects = true,
                        reason = "Auto (${tier.label})"
                    )
                ProcessorTier.ULTRA_LOW ->
                    AdaptiveConfig(
                        tier = tier,
                        powerMode = TinyVoiceTranscriber.POWER_BATTERY_SAVER,
                        threads = 1,
                        beam = 1,
                        instantHopMs = 0,
                        lowCpu = true,
                        vadAggressiveness = 2,
                        maxUtteranceMs = 12_000,
                        silenceAutoStopMs = 10_000L,
                        idleUnloadMs = 0L,
                        enableCreatureAnimation = false,
                        useAudioEffects = false,
                        reason = "Auto (${tier.label})"
                    )
            }

        // Hard safety / battery-saver overrides: always respect OS Battery Saver, critical battery,
        // moderate+ thermal throttling, or explicit user Battery Saver mode.
        val forceBatterySaver =
            preference == PowerPreference.BATTERY_SAVER ||
                power.batterySaverOn ||
                power.isLowBattery ||
                power.thermalLevel == ThermalLevel.MODERATE ||
                power.thermalLevel == ThermalLevel.SEVERE

        if (forceBatterySaver) {
            val reason =
                when {
                    power.thermalLevel == ThermalLevel.SEVERE || power.thermalLevel == ThermalLevel.MODERATE ->
                        "Thermal protection (cool-down mode)"
                    power.batterySaverOn -> "Android Battery Saver active"
                    power.isLowBattery -> "Low battery (${power.batteryPct}%)"
                    else -> "Battery saver mode"
                }
            return base.copy(
                powerMode = TinyVoiceTranscriber.POWER_BATTERY_SAVER,
                threads = 1,
                beam = 1,
                instantHopMs = 0,
                lowCpu = true,
                vadAggressiveness = 2,
                maxUtteranceMs = minOf(base.maxUtteranceMs, 15_000),
                silenceAutoStopMs = 10_000L,
                idleUnloadMs = 0L,
                enableCreatureAnimation = false,
                reason = reason
            )
        }

        // Soft adaptation for light thermal warmth, background restriction, or 16-25% battery.
        if (power.thermalLevel == ThermalLevel.LIGHT || power.isModerateBattery || power.backgroundRestricted) {
            val relaxedHop = if (base.instantHopMs == 0 || tier == ProcessorTier.LOW) 0 else 160
            val reason =
                when {
                    power.thermalLevel == ThermalLevel.LIGHT -> "Warm device (throttled)"
                    power.isModerateBattery -> "Conserving battery (${power.batteryPct}%)"
                    else -> "Background-restricted battery profile"
                }
            return base.copy(
                powerMode = TinyVoiceTranscriber.POWER_BALANCED,
                threads = minOf(base.threads, 2),
                beam = minOf(base.beam, 2),
                instantHopMs = relaxedHop,
                lowCpu = relaxedHop == 0,
                vadAggressiveness = 1,
                silenceAutoStopMs = 12_000L,
                idleUnloadMs = minOf(base.idleUnloadMs, 15_000L),
                enableCreatureAnimation = false,
                reason = reason
            )
        }

        // User explicitly requested maximum accuracy (when thermals and battery allow it).
        if (preference == PowerPreference.ACCURACY) {
            val perfMode =
                if (power.isCharging && (tier == ProcessorTier.HIGH || tier == ProcessorTier.MID)) {
                    TinyVoiceTranscriber.POWER_PERFORMANCE
                } else {
                    TinyVoiceTranscriber.POWER_BALANCED
                }
            val boostedThreads =
                when (tier) {
                    ProcessorTier.HIGH -> caps.bigCores.coerceIn(2, 4)
                    ProcessorTier.MID -> 2.coerceAtMost(caps.cpuCores.coerceAtLeast(1))
                    ProcessorTier.LOW -> 2.coerceAtMost(caps.cpuCores.coerceAtLeast(1))
                    ProcessorTier.ULTRA_LOW -> 1
                }
            val boostedBeam =
                when (tier) {
                    ProcessorTier.HIGH, ProcessorTier.MID -> 4
                    ProcessorTier.LOW -> 2
                    ProcessorTier.ULTRA_LOW -> 1
                }
            val boostedHop =
                when (tier) {
                    ProcessorTier.HIGH, ProcessorTier.MID -> 80
                    ProcessorTier.LOW -> 120
                    ProcessorTier.ULTRA_LOW -> 0
                }
            return base.copy(
                powerMode = perfMode,
                threads = boostedThreads,
                beam = boostedBeam,
                instantHopMs = boostedHop,
                lowCpu = tier == ProcessorTier.ULTRA_LOW,
                vadAggressiveness = 0,
                reason = if (power.isCharging) "Best accuracy (charging)" else "Best accuracy"
            )
        }

        return base
    }

    fun probeCapabilities(context: Context): DeviceCapabilities {
        cachedCaps?.let { return it }
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mem = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mem)
        val ramMb = (mem.totalMem / (1024L * 1024L)).coerceAtLeast(512L)
        val native = TinyVoiceEngine.cpuCapabilities()
        val socModel =
            if (Build.VERSION.SDK_INT >= 31) {
                Build.SOC_MODEL.takeUnless { it.isNullOrBlank() || it == Build.UNKNOWN } ?: Build.HARDWARE
            } else {
                Build.HARDWARE
            }
        val caps =
            DeviceCapabilities(
                cpuCores = native.cpuCores,
                bigCores = native.bigCores,
                maxKhz = native.maxKhz,
                simdFlags = native.simdFlags,
                ramMb = ramMb,
                isLowRam = am.isLowRamDevice,
                arch = native.arch,
                socModel = socModel ?: "unknown",
                backendName = native.backendName
            )
        cachedCaps = caps
        return caps
    }

    fun resolve(
        context: Context,
        preference: PowerPreference = PowerPreference.AUTO
    ): AdaptiveConfig =
        resolveConfig(
            caps = probeCapabilities(context),
            power = PowerStateMonitor.snapshot(context),
            preference = preference
        )

    fun isLowEnd(context: Context): Boolean {
        val tier = classifyTier(probeCapabilities(context))
        return tier == ProcessorTier.ULTRA_LOW || tier == ProcessorTier.LOW
    }

    fun threads(context: Context): Int = resolve(context).threads

    fun instantHopMs(context: Context): Int = resolve(context).instantHopMs

    fun reducedMotion(context: Context): Boolean {
        val systemReduced =
            try {
                android.provider.Settings.Global.getFloat(
                    context.contentResolver,
                    android.provider.Settings.Global.ANIMATOR_DURATION_SCALE,
                    1f
                ) == 0f
            } catch (_: Exception) {
                false
            }
        if (systemReduced) return true
        return !resolve(context).enableCreatureAnimation
    }

    fun abiSummary(): String = Build.SUPPORTED_ABIS.joinToString()
}
