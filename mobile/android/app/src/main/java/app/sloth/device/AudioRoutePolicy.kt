package app.sloth.device

/** Pure policy helpers for microphone routing and hardware audio effects. */
object AudioRoutePolicy {
    fun effectsEnabled(useAudioEffects: Boolean, hardwareAvailable: Boolean): Boolean =
        useAudioEffects && hardwareAvailable

    fun preferBluetooth(headsetConnected: Boolean): Boolean = headsetConnected
}
