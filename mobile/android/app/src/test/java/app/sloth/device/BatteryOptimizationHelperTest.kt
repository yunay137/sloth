package app.sloth.device

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class BatteryOptimizationHelperTest {
    @Test
    fun detectsMajorOemBatteryManagers() {
        assertEquals(
            OemBatteryFamily.XIAOMI_MIUI_HYPEROS,
            BatteryOptimizationHelper.detectOemFamily("Xiaomi", "Redmi")
        )
        assertEquals(
            OemBatteryFamily.XIAOMI_MIUI_HYPEROS,
            BatteryOptimizationHelper.detectOemFamily("POCO")
        )
        assertEquals(
            OemBatteryFamily.SAMSUNG_ONEUI,
            BatteryOptimizationHelper.detectOemFamily("samsung")
        )
        assertEquals(
            OemBatteryFamily.OPPO_ONEPLUS_REALME,
            BatteryOptimizationHelper.detectOemFamily("OnePlus")
        )
        assertEquals(
            OemBatteryFamily.OPPO_ONEPLUS_REALME,
            BatteryOptimizationHelper.detectOemFamily("realme")
        )
        assertEquals(
            OemBatteryFamily.VIVO_IQOO,
            BatteryOptimizationHelper.detectOemFamily("vivo", "iQOO")
        )
        assertEquals(
            OemBatteryFamily.HUAWEI_HONOR,
            BatteryOptimizationHelper.detectOemFamily("HONOR")
        )
        assertEquals(
            OemBatteryFamily.STOCK_ANDROID,
            BatteryOptimizationHelper.detectOemFamily("Google", "Pixel")
        )
    }

    @Test
    fun summarizesBatteryOptimizationStatesClearly() {
        val optimized =
            BatteryOptimizationStatus(
                isIgnoringOptimizations = false,
                isBackgroundRestricted = false,
                isStandbyRestricted = false,
                isBatterySaverOn = false,
                oemFamily = OemBatteryFamily.STOCK_ANDROID
            )
        assertTrue(optimized.summary().contains("Optimized"))

        val restricted = optimized.copy(isBackgroundRestricted = true)
        assertTrue(restricted.summary().contains("Restricted"))

        val saver = optimized.copy(isBatterySaverOn = true)
        assertTrue(saver.summary().contains("Battery Saver"))
    }
}
