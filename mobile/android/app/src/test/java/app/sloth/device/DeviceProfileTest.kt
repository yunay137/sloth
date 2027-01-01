package app.sloth.device

import dev.tinyvoice.TinyVoiceEngine
import dev.tinyvoice.TinyVoiceTranscriber
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceProfileTest {
    private val flagshipCaps =
        DeviceCapabilities(
            cpuCores = 8,
            bigCores = 4,
            maxKhz = 3_200_000,
            simdFlags = TinyVoiceEngine.SIMD_NEON or TinyVoiceEngine.SIMD_DOTPROD or TinyVoiceEngine.SIMD_FP16,
            ramMb = 12_288L,
            isLowRam = false,
            arch = "arm64",
            socModel = "SM8650",
            backendName = "arm64-neon-dotprod"
        )

    private val midCaps =
        DeviceCapabilities(
            cpuCores = 8,
            bigCores = 2,
            maxKhz = 2_200_000,
            simdFlags = TinyVoiceEngine.SIMD_NEON or TinyVoiceEngine.SIMD_DOTPROD,
            ramMb = 4_096L,
            isLowRam = false,
            arch = "arm64",
            socModel = "SM6375",
            backendName = "arm64-neon-dotprod"
        )

    private val budgetArm64NoDotProd =
        DeviceCapabilities(
            cpuCores = 8,
            bigCores = 4,
            maxKhz = 2_000_000,
            simdFlags = TinyVoiceEngine.SIMD_NEON,
            ramMb = 4_096L,
            isLowRam = false,
            arch = "arm64",
            socModel = "MT6765",
            backendName = "arm64-neon"
        )

    private val ultraLowCaps =
        DeviceCapabilities(
            cpuCores = 4,
            bigCores = 4,
            maxKhz = 1_500_000,
            simdFlags = TinyVoiceEngine.SIMD_NEON,
            ramMb = 1_536L,
            isLowRam = true,
            arch = "armv7",
            socModel = "MT6739",
            backendName = "scalar-c11"
        )

    @Test
    fun classifiesProcessorTiersAccurately() {
        assertEquals(ProcessorTier.HIGH, DeviceProfile.classifyTier(flagshipCaps))
        assertEquals(ProcessorTier.MID, DeviceProfile.classifyTier(midCaps))
        assertEquals(ProcessorTier.LOW, DeviceProfile.classifyTier(budgetArm64NoDotProd))
        assertEquals(ProcessorTier.ULTRA_LOW, DeviceProfile.classifyTier(ultraLowCaps))
    }

    @Test
    fun selectsBestFeaturesPerProcessorCapability() {
        val nominal = PowerSnapshot(batterySaverOn = false, batteryPct = 85, isCharging = false)

        val highCfg = DeviceProfile.resolveConfig(flagshipCaps, nominal, PowerPreference.AUTO)
        assertEquals(ProcessorTier.HIGH, highCfg.tier)
        assertEquals(3, highCfg.threads)
        assertEquals(4, highCfg.beam)
        assertEquals(80, highCfg.instantHopMs)
        assertFalse(highCfg.lowCpu)
        assertTrue(highCfg.enableCreatureAnimation)

        val midCfg = DeviceProfile.resolveConfig(midCaps, nominal, PowerPreference.AUTO)
        assertEquals(ProcessorTier.MID, midCfg.tier)
        assertEquals(2, midCfg.threads)
        assertEquals(2, midCfg.beam)
        assertEquals(100, midCfg.instantHopMs)

        val lowCfg = DeviceProfile.resolveConfig(budgetArm64NoDotProd, nominal, PowerPreference.AUTO)
        assertEquals(ProcessorTier.LOW, lowCfg.tier)
        assertEquals(1, lowCfg.threads)
        assertEquals(1, lowCfg.beam)
        assertEquals(160, lowCfg.instantHopMs)
        assertFalse(lowCfg.enableCreatureAnimation)

        val ultraCfg = DeviceProfile.resolveConfig(ultraLowCaps, nominal, PowerPreference.AUTO)
        assertEquals(ProcessorTier.ULTRA_LOW, ultraCfg.tier)
        assertEquals(TinyVoiceTranscriber.POWER_BATTERY_SAVER, ultraCfg.powerMode)
        assertEquals(1, ultraCfg.threads)
        assertEquals(0, ultraCfg.instantHopMs)
        assertTrue(ultraCfg.lowCpu)
        assertEquals(0L, ultraCfg.idleUnloadMs)
    }

    @Test
    fun androidBatterySaverForcesZeroDrainProfileEvenOnFlagship() {
        val saverPower = PowerSnapshot(batterySaverOn = true, batteryPct = 60, isCharging = false)
        val cfg = DeviceProfile.resolveConfig(flagshipCaps, saverPower, PowerPreference.ACCURACY)

        assertEquals(TinyVoiceTranscriber.POWER_BATTERY_SAVER, cfg.powerMode)
        assertEquals(1, cfg.threads)
        assertEquals(1, cfg.beam)
        assertEquals(0, cfg.instantHopMs)
        assertTrue(cfg.lowCpu)
        assertEquals(2, cfg.vadAggressiveness)
        assertFalse(cfg.enableCreatureAnimation)
        assertEquals(0L, cfg.idleUnloadMs)
    }

    @Test
    fun thermalThrottlingStepsDownGracefully() {
        val lightWarm = PowerSnapshot(batteryPct = 70, thermalLevel = ThermalLevel.LIGHT)
        val lightCfg = DeviceProfile.resolveConfig(flagshipCaps, lightWarm, PowerPreference.AUTO)
        assertEquals(2, lightCfg.threads)
        assertEquals(160, lightCfg.instantHopMs)
        assertFalse(lightCfg.enableCreatureAnimation)

        val hot = PowerSnapshot(batteryPct = 70, thermalLevel = ThermalLevel.MODERATE)
        val hotCfg = DeviceProfile.resolveConfig(flagshipCaps, hot, PowerPreference.AUTO)
        assertEquals(TinyVoiceTranscriber.POWER_BATTERY_SAVER, hotCfg.powerMode)
        assertEquals(1, hotCfg.threads)
        assertEquals(0, hotCfg.instantHopMs)
    }

    @Test
    fun lowBatteryConservesPowerUnlessCharging() {
        val lowUnplugged = PowerSnapshot(batteryPct = 12, isCharging = false)
        val lowCfg = DeviceProfile.resolveConfig(flagshipCaps, lowUnplugged, PowerPreference.AUTO)
        assertEquals(TinyVoiceTranscriber.POWER_BATTERY_SAVER, lowCfg.powerMode)
        assertEquals(1, lowCfg.threads)

        val lowCharging = PowerSnapshot(batteryPct = 12, isCharging = true)
        val chargingCfg = DeviceProfile.resolveConfig(flagshipCaps, lowCharging, PowerPreference.ACCURACY)
        assertEquals(TinyVoiceTranscriber.POWER_PERFORMANCE, chargingCfg.powerMode)
        assertEquals(4, chargingCfg.beam)
        assertEquals(4, chargingCfg.threads)
    }

    @Test
    fun backgroundRestrictedAdaptsToLighterFootprint() {
        val restricted = PowerSnapshot(batteryPct = 80, backgroundRestricted = true)
        val cfg = DeviceProfile.resolveConfig(flagshipCaps, restricted, PowerPreference.AUTO)
        assertEquals(2, cfg.threads)
        assertEquals(160, cfg.instantHopMs)
        assertFalse(cfg.enableCreatureAnimation)
    }
}
