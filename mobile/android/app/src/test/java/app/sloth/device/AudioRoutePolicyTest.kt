package app.sloth.device

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AudioRoutePolicyTest {
    @Test
    fun usesHardwareEffectsWhenTheTierAllowsThem() {
        assertTrue(AudioRoutePolicy.effectsEnabled(useAudioEffects = true, hardwareAvailable = true))
        assertFalse(AudioRoutePolicy.effectsEnabled(useAudioEffects = true, hardwareAvailable = false))
        assertFalse(AudioRoutePolicy.effectsEnabled(useAudioEffects = false, hardwareAvailable = true))
    }

    @Test
    fun prefersABluetoothHeadsetWhenOneIsPresent() {
        assertTrue(AudioRoutePolicy.preferBluetooth(headsetConnected = true))
        assertFalse(AudioRoutePolicy.preferBluetooth(headsetConnected = false))
    }
}
