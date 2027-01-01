package app.sloth

import android.content.Context
import app.sloth.device.PowerPreference

class SlothPrefs(
    context: Context
) {
    private val prefs = context.applicationContext.getSharedPreferences("sloth", Context.MODE_PRIVATE)

    var overlayEnabled: Boolean
        get() = prefs.getBoolean(KEY_OVERLAY, true)
        set(value) {
            prefs.edit().putBoolean(KEY_OVERLAY, value).apply()
        }

    var creatureEnabled: Boolean
        get() = prefs.getBoolean(KEY_CREATURE, true)
        set(value) {
            prefs.edit().putBoolean(KEY_CREATURE, value).apply()
        }

    var smartFormattingEnabled: Boolean
        get() = prefs.getBoolean(KEY_SMART_FORMAT, true)
        set(value) {
            prefs.edit().putBoolean(KEY_SMART_FORMAT, value).apply()
        }

    var powerPreference: PowerPreference
        get() = PowerPreference.fromKey(prefs.getString(KEY_POWER_PREF, PowerPreference.AUTO.key))
        set(value) {
            prefs.edit().putString(KEY_POWER_PREF, value.key).apply()
        }

    var selectedPackId: String?
        get() = prefs.getString(KEY_PACK, null)
        set(value) {
            prefs.edit().putString(KEY_PACK, value).apply()
        }

    var sessionLang: String
        get() = prefs.getString(KEY_LANG, "en") ?: "en"
        set(value) {
            prefs.edit().putString(KEY_LANG, value).apply()
        }

    var notesPackage: String?
        get() = prefs.getString(KEY_NOTES, null)
        set(value) {
            prefs.edit().putString(KEY_NOTES, value).apply()
        }

    var bubbleX: Int
        get() = prefs.getInt(KEY_BX, Int.MIN_VALUE)
        set(value) {
            prefs.edit().putInt(KEY_BX, value).apply()
        }

    var bubbleY: Int
        get() = prefs.getInt(KEY_BY, Int.MIN_VALUE)
        set(value) {
            prefs.edit().putInt(KEY_BY, value).apply()
        }

    var onboardingDone: Boolean
        get() = prefs.getBoolean(KEY_ONBOARD, false)
        set(value) {
            prefs.edit().putBoolean(KEY_ONBOARD, value).apply()
        }

    companion object {
        private const val KEY_OVERLAY = "overlay"
        private const val KEY_CREATURE = "creature"
        private const val KEY_SMART_FORMAT = "smart_format"
        private const val KEY_POWER_PREF = "power_pref"
        private const val KEY_PACK = "pack"
        private const val KEY_LANG = "lang"
        private const val KEY_NOTES = "notes"
        private const val KEY_BX = "bx"
        private const val KEY_BY = "by"
        private const val KEY_ONBOARD = "onboard"
    }
}
