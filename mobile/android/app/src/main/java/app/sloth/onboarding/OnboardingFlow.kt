package app.sloth.onboarding

/**
 * First-run setup in three friendly steps: microphone, bubble, then a language pack.
 */
enum class OnboardingStep {
    MIC,
    ACCESSIBILITY,
    PACK,
    DONE
}

object OnboardingFlow {
    fun current(micGranted: Boolean, accessibilityOn: Boolean, hasPack: Boolean): OnboardingStep =
        when {
            !micGranted -> OnboardingStep.MIC
            !accessibilityOn -> OnboardingStep.ACCESSIBILITY
            !hasPack -> OnboardingStep.PACK
            else -> OnboardingStep.DONE
        }

    fun index(step: OnboardingStep): Int =
        when (step) {
            OnboardingStep.MIC -> 1
            OnboardingStep.ACCESSIBILITY -> 2
            OnboardingStep.PACK -> 3
            OnboardingStep.DONE -> 3
        }
}
