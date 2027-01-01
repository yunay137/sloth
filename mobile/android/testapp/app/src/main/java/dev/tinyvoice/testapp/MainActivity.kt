package dev.tinyvoice.testapp

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import dev.tinyvoice.TinyVoiceTranscriber
import java.io.File

class MainActivity : AppCompatActivity() {
    private lateinit var status: TextView
    private lateinit var transcript: TextView
    private var transcriber: TinyVoiceTranscriber? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        status = TextView(this).apply { text = "TinyVoice test app" }
        transcript = TextView(this).apply { text = "" }
        val start = Button(this).apply {
            text = "Start"
            setOnClickListener { startCapture() }
        }
        val stop = Button(this).apply {
            text = "Stop"
            setOnClickListener { stopCapture() }
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 32, 32, 32)
            addView(status)
            addView(start)
            addView(stop)
            addView(ScrollView(this@MainActivity).apply { addView(transcript) })
        }
        setContentView(root)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), 1)
        }
    }

    private fun modelFile(): File {
        val candidates = listOf(
            File(filesDir, "model.tzf"),
            File("/data/local/tmp/model.tzf")
        )
        return candidates.firstOrNull { it.isFile } ?: candidates[0]
    }

    private fun startCapture() {
        if (transcriber?.isRunning() == true) return
        val model = modelFile()
        if (!model.isFile) {
            status.text = "Place a .tzf model at ${model.absolutePath}"
            return
        }
        val engine = TinyVoiceTranscriber(
            modelPath = model.absolutePath,
            lang = "en",
            onError = { msg -> runOnUiThread { status.text = msg } },
            onTextUpdate = { text, isFinal ->
                runOnUiThread {
                    transcript.append(text)
                    transcript.append(if (isFinal) "\n" else "\n")
                }
            }
        )
        transcriber = engine
        status.text = if (engine.start()) "Listening (${engine.backendName()})" else "Failed to start"
    }

    private fun stopCapture() {
        transcriber?.stop()
        status.text = "Stopped"
    }

    override fun onDestroy() {
        transcriber?.release()
        transcriber = null
        super.onDestroy()
    }
}
