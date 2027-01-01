package app.sloth.onboarding

import org.junit.Assert.assertEquals
import org.junit.Test

class OnboardingFlowTest {
    @Test
    fun asksForMicrophoneFirst() {
        assertEquals(OnboardingStep.MIC, OnboardingFlow.current(false, false, false))
        assertEquals(1, OnboardingFlow.index(OnboardingStep.MIC))
    }

    @Test
    fun asksForBubbleAfterMicrophone() {
        assertEquals(OnboardingStep.ACCESSIBILITY, OnboardingFlow.current(true, false, false))
        assertEquals(2, OnboardingFlow.index(OnboardingStep.ACCESSIBILITY))
    }

    @Test
    fun asksForPackAfterPermissions() {
        assertEquals(OnboardingStep.PACK, OnboardingFlow.current(true, true, false))
        assertEquals(3, OnboardingFlow.index(OnboardingStep.PACK))
    }

    @Test
    fun finishesWhenSetupIsComplete() {
        assertEquals(OnboardingStep.DONE, OnboardingFlow.current(true, true, true))
    }
}
