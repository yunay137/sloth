package app.sloth.notes

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import app.sloth.SlothPrefs

/**
 * Android has no universal default notes app.
 *
 * Order:
 * 1. Android 14+ ACTION_CREATE_NOTE, which the notes role holder can handle.
 * 2. A notes package the user picked once (remembered).
 * 3. A share sheet so the user can pick a target; the chosen package is remembered
 *    when it is a single explicit component.
 */
object NoteSink {
    const val ACTION_CREATE_NOTE = "android.intent.action.CREATE_NOTE"
    const val EXTRA_NAME = "android.intent.extra.TEXT"

    fun createNoteIntent(context: Context, text: String): Intent {
        val prefs = SlothPrefs(context)
        if (Build.VERSION.SDK_INT >= 34) {
            val create =
                Intent(ACTION_CREATE_NOTE).apply {
                    putExtra(Intent.EXTRA_TEXT, text)
                    putExtra(
                        Intent.EXTRA_TITLE,
                        text
                            .lineSequence()
                            .firstOrNull()
                            .orEmpty()
                            .take(48)
                    )
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
            if (create.resolveActivity(context.packageManager) != null) {
                return create
            }
        }
        val remembered = prefs.notesPackage
        if (!remembered.isNullOrBlank()) {
            val send = shareIntent(text).setPackage(remembered)
            if (send.resolveActivity(context.packageManager) != null) {
                send.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                return send
            }
        }
        return Intent.createChooser(shareIntent(text), "Save note").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    }

    fun shareIntent(text: String): Intent =
        Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, text)
            putExtra(Intent.EXTRA_SUBJECT, "Sloth note")
        }

    fun rememberIfExplicit(context: Context, intent: Intent?) {
        val pkg = intent?.component?.packageName ?: intent?.`package` ?: return
        if (pkg != context.packageName) {
            SlothPrefs(context).notesPackage = pkg
        }
    }

    fun notesCandidates(context: Context): List<Pair<String, String>> {
        val pm = context.packageManager
        val send = shareIntent("probe")
        return pm
            .queryIntentActivities(send, PackageManager.MATCH_DEFAULT_ONLY)
            .map { it.activityInfo.packageName to it.loadLabel(pm).toString() }
            .distinctBy { it.first }
            .sortedBy { it.second.lowercase() }
    }
}
