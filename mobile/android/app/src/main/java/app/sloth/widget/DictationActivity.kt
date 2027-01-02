package app.sloth.widget

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import app.sloth.R
import app.sloth.dictation.DictationController
import app.sloth.mascot.KiyoMascotView
import app.sloth.notes.NoteSink

class DictationActivity : AppCompatActivity() {
    private lateinit var status: TextView
    private lateinit var live: TextView
    private lateinit var mascot: KiyoMascotView
    private var controller: DictationController? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        AppCompatDelegate.setDefaultNightMode(AppCompatDelegate.MODE_NIGHT_YES)
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_dictation)
        status = findViewById(R.id.dictation_status)
        live = findViewById(R.id.dictation_live)
        mascot = findViewById(R.id.dictation_mascot)
        findViewById<Button>(R.id.dictation_stop).setOnClickListener { finishDictation() }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), 7)
            status.text = getString(R.string.need_mic)
            return
        }
        startDictation()
    }

    private fun startDictation() {
        val c =
            DictationController(
                context = this,
                onVisibleText = { text, _ -> live.text = text },
                onError = { msg -> status.text = msg },
                onStopped = { text ->
                    mascot.mood = KiyoMascotView.Mood.IDLE
                    if (text.isNotBlank()) {
                        startActivity(NoteSink.createNoteIntent(this, text))
                    }
                    finish()
                },
                onLevel = { level -> mascot.voiceLevel = level }
            )
        controller = c
        val started = c.start()
        mascot.mood = if (started) KiyoMascotView.Mood.LISTENING else KiyoMascotView.Mood.IDLE
        status.text = if (started) getString(R.string.listening) else getString(R.string.need_pack)
    }

    private fun finishDictation() {
        controller?.stop()
        controller?.release()
        controller = null
    }

    override fun onDestroy() {
        controller?.release()
        super.onDestroy()
    }

    companion object {
        const val EXTRA_FROM_WIDGET = "from_widget"
    }
}
