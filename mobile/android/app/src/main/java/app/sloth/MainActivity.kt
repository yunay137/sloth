package app.sloth

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import app.sloth.mascot.KiyoMascotView
import app.sloth.onboarding.OnboardingFlow
import app.sloth.onboarding.OnboardingStep
import com.google.android.material.card.MaterialCardView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import app.sloth.a11y.SlothAccessibilityService
import app.sloth.device.BatteryOptimizationHelper
import app.sloth.device.DeviceProfile
import app.sloth.device.PowerPreference
import app.sloth.device.PowerStateMonitor
import app.sloth.dictation.DictationController
import app.sloth.dictation.FieldComposer
import app.sloth.dictation.FieldSnapshot
import app.sloth.notes.NoteSink
import app.sloth.packs.LanguageLabels
import app.sloth.packs.LanguagePackStore
import app.sloth.packs.OfficialPack
import app.sloth.packs.OfficialPacks
import app.sloth.packs.PackDownloader
import com.google.android.material.button.MaterialButton
import com.google.android.material.materialswitch.MaterialSwitch

class MainActivity : AppCompatActivity() {
    private lateinit var prefs: SlothPrefs
    private lateinit var store: LanguagePackStore
    private lateinit var status: TextView
    private lateinit var deviceSummary: TextView
    private lateinit var packList: TextView
    private lateinit var langSpinner: Spinner
    private lateinit var powerSpinner: Spinner
    private lateinit var testBox: EditText
    private lateinit var dictate: MaterialButton
    private lateinit var onboardCard: MaterialCardView
    private lateinit var onboardArt: KiyoMascotView
    private lateinit var statusDetail: TextView
    private lateinit var restrictedButton: MaterialButton
    private lateinit var errorBanner: TextView
    private lateinit var languageEmpty: TextView
    private lateinit var onboardContinue: MaterialButton
    private lateinit var onboardProgress: TextView
    private lateinit var onboardTitle: TextView
    private lateinit var onboardBody: TextView
    private lateinit var mascot: KiyoMascotView
    private var testController: DictationController? = null
    private var testSnapshot: FieldSnapshot? = null
    private var uiPowerMonitor: PowerStateMonitor? = null

    private val pickPack =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
            if (uri == null) return@registerForActivityResult
            store.importFromUri(uri, uri.lastPathSegment).fold(
                onSuccess = {
                    toast("Added ${it.name}")
                    refreshPacks()
                    refreshStatus()
                },
                onFailure = { showError(it.message ?: getString(R.string.error_import)) }
            )
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        AppCompatDelegate.setDefaultNightMode(AppCompatDelegate.MODE_NIGHT_YES)
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        prefs = SlothPrefs(this)
        store = LanguagePackStore(this)
        status = findViewById(R.id.status)
        deviceSummary = findViewById(R.id.device_summary)
        packList = findViewById(R.id.pack_list)
        langSpinner = findViewById(R.id.lang_spinner)
        powerSpinner = findViewById(R.id.power_spinner)
        testBox = findViewById(R.id.test_box)
        dictate = findViewById(R.id.btn_dictate)
        onboardCard = findViewById(R.id.onboard_card)
        onboardArt = findViewById(R.id.onboard_art)
        statusDetail = findViewById(R.id.status_detail)
        restrictedButton = findViewById(R.id.btn_onboard_restricted)
        errorBanner = findViewById(R.id.error_banner)
        languageEmpty = findViewById(R.id.language_empty)
        onboardContinue = findViewById(R.id.btn_onboard_continue)
        onboardProgress = findViewById(R.id.onboard_progress)
        onboardTitle = findViewById(R.id.onboard_title)
        onboardBody = findViewById(R.id.onboard_body)
        mascot = findViewById(R.id.mascot)
        findViewById<MaterialButton>(R.id.btn_onboard_continue).setOnClickListener { continueOnboarding() }
        restrictedButton.setOnClickListener {
            startActivity(
                Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).setData(Uri.parse("package:$packageName"))
            )
        }
        findViewById<MaterialButton>(R.id.btn_onboard_skip).setOnClickListener {
            prefs.onboardingDone = true
            refreshOnboarding()
        }

        dictate.setOnClickListener { toggleDictation() }
        findViewById<MaterialButton>(R.id.btn_mic).setOnClickListener { requestMic() }
        findViewById<MaterialButton>(R.id.btn_a11y).setOnClickListener {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }
        findViewById<MaterialButton>(R.id.btn_download_en).setOnClickListener {
            downloadPack(OfficialPacks.ENGLISH)
        }
        findViewById<MaterialButton>(R.id.btn_download_hi).setOnClickListener {
            downloadPack(OfficialPacks.HINDI)
        }
        findViewById<MaterialButton>(R.id.btn_import).setOnClickListener {
            pickPack.launch(arrayOf("application/octet-stream", "application/gzip", "*/*"))
        }
        findViewById<MaterialButton>(R.id.btn_delete_pack).setOnClickListener {
            store.selected()?.let {
                store.delete(it.id)
                refreshPacks()
            }
        }
        findViewById<MaterialSwitch>(R.id.toggle_overlay).apply {
            isChecked = prefs.overlayEnabled
            setOnCheckedChangeListener { _, checked -> prefs.overlayEnabled = checked }
        }
        findViewById<MaterialSwitch>(R.id.toggle_creature).apply {
            isChecked = prefs.creatureEnabled
            setOnCheckedChangeListener { _, checked -> prefs.creatureEnabled = checked }
        }
        findViewById<MaterialSwitch>(R.id.toggle_smart_format).apply {
            isChecked = prefs.smartFormattingEnabled
            setOnCheckedChangeListener { _, checked -> prefs.smartFormattingEnabled = checked }
        }
        findViewById<MaterialButton>(R.id.btn_battery).setOnClickListener {
            showBatteryOptimizationDialog()
        }
        findViewById<MaterialButton>(R.id.btn_notes).setOnClickListener { pickNotesApp() }

        setupPowerSpinner()
        refreshStatus()
        refreshPacks()
        refreshDeviceSummary()
        refreshOnboarding()
    }

    override fun onResume() {
        super.onResume()
        refreshStatus()
        refreshDeviceSummary()
        refreshOnboarding()
        uiPowerMonitor =
            PowerStateMonitor(this) {
                runOnUiThread { refreshDeviceSummary() }
            }.also { it.start() }
    }

    override fun onPause() {
        uiPowerMonitor?.stop()
        uiPowerMonitor = null
        super.onPause()
    }

    private fun setupPowerSpinner() {
        val options =
            listOf(
                PowerPreference.AUTO to getString(R.string.power_auto),
                PowerPreference.ACCURACY to getString(R.string.power_accuracy),
                PowerPreference.BATTERY_SAVER to getString(R.string.power_battery_saver)
            )
        powerSpinner.adapter =
            ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, options.map { it.second })
        val currentIdx = options.indexOfFirst { it.first == prefs.powerPreference }.coerceAtLeast(0)
        powerSpinner.setSelection(currentIdx)
        powerSpinner.onItemSelectedListener =
            object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onItemSelected(
                    parent: android.widget.AdapterView<*>?,
                    view: android.view.View?,
                    position: Int,
                    id: Long
                ) {
                    prefs.powerPreference = options[position].first
                    refreshDeviceSummary()
                }

                override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
            }
    }

    private fun refreshDeviceSummary() {
        val caps = DeviceProfile.probeCapabilities(this)
        val config = DeviceProfile.resolve(this, prefs.powerPreference)
        val batt = BatteryOptimizationHelper.inspect(this)
        val hopLabel = if (config.instantHopMs > 0) "${config.instantHopMs} ms live" else "chunk mode"
        deviceSummary.text =
            buildString {
                append("${caps.socModel} (${caps.cpuCores} cores, ${caps.simdSummary()})\n")
                append("Profile: ${config.reason} — ${config.threads}T, beam ${config.beam}, $hopLabel\n")
                append("Battery: ${batt.summary()}")
            }
    }

    private fun showBatteryOptimizationDialog() {
        val status = BatteryOptimizationHelper.inspect(this)
        val msg =
            buildString {
                append("Status: ${status.summary()}\n\n")
                append("${status.oemFamily.displayName}:\n")
                append(status.oemFamily.guidance)
            }
        android.app.AlertDialog
            .Builder(this)
            .setTitle(R.string.battery_settings)
            .setMessage(msg)
            .setPositiveButton(R.string.open_battery_settings) { _, _ ->
                BatteryOptimizationHelper.openBatterySettings(this)
            }.setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun requestMic() {
        val needed = mutableListOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS)
        if (android.os.Build.VERSION.SDK_INT >= 31) {
            needed += Manifest.permission.BLUETOOTH_CONNECT
        }
        ActivityCompat.requestPermissions(this, needed.toTypedArray(), 1)
    }

    private fun refreshOnboarding() {
        if (prefs.onboardingDone) {
            hideCard(onboardCard)
            return
        }
        val mic =
            ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
        val step = OnboardingFlow.current(mic, isA11yEnabled(), store.selected() != null)
        if (step == OnboardingStep.DONE) {
            prefs.onboardingDone = true
            hideCard(onboardCard)
            return
        }
        showCard(onboardCard)
        onboardProgress.text = getString(R.string.onboard_progress, OnboardingFlow.index(step))
        restrictedButton.visibility =
            if (step == OnboardingStep.ACCESSIBILITY) android.view.View.VISIBLE else android.view.View.GONE
        onboardContinue.text =
            if (step == OnboardingStep.ACCESSIBILITY) {
                getString(R.string.onboard_a11y_continue)
            } else {
                getString(R.string.onboard_continue)
            }
        onboardArt.mood =
            if (step == OnboardingStep.MIC) KiyoMascotView.Mood.IDLE else KiyoMascotView.Mood.LISTENING
        when (step) {
            OnboardingStep.MIC -> {
                onboardTitle.text = getString(R.string.onboard_mic_title)
                onboardBody.text = getString(R.string.onboard_mic_body)
            }
            OnboardingStep.ACCESSIBILITY -> {
                onboardTitle.text = getString(R.string.onboard_a11y_title)
                onboardBody.text = getString(R.string.onboard_a11y_body)
            }
            OnboardingStep.PACK -> {
                onboardTitle.text = getString(R.string.onboard_pack_title)
                onboardBody.text = getString(R.string.onboard_pack_body)
            }
            OnboardingStep.DONE -> Unit
        }
    }

    private fun continueOnboarding() {
        val mic =
            ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
        when (OnboardingFlow.current(mic, isA11yEnabled(), store.selected() != null)) {
            OnboardingStep.MIC -> requestMic()
            OnboardingStep.ACCESSIBILITY -> startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            OnboardingStep.PACK -> downloadPack(OfficialPacks.ENGLISH)
            OnboardingStep.DONE -> {
                prefs.onboardingDone = true
                refreshOnboarding()
            }
        }
    }

    private fun refreshStatus() {
        if (testController?.isRunning == true) {
            status.text = getString(R.string.listening)
            dictate.text = getString(R.string.stop)
            mascot.mood = KiyoMascotView.Mood.LISTENING
            return
        }
        dictate.text = getString(R.string.dictate)
        mascot.mood = KiyoMascotView.Mood.IDLE
        val mic =
            ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
        val a11y = SlothAccessibilityService.instance != null || isA11yEnabled()
        val pack = store.selected() != null
        status.text =
            when {
                !mic -> getString(R.string.need_mic)
                !pack -> getString(R.string.need_pack)
                !a11y -> getString(R.string.ready_here)
                else -> getString(R.string.ready)
            }
        statusDetail.text =
            listOf(
                getString(if (mic) R.string.status_mic_ok else R.string.status_mic_need),
                getString(if (a11y) R.string.status_a11y_ok else R.string.status_a11y_need),
                getString(if (pack) R.string.status_pack_ok else R.string.status_pack_need)
            ).joinToString("\n")
    }

    private fun isA11yEnabled(): Boolean {
        val enabled = Settings.Secure.getString(contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES)
        return enabled?.contains(packageName) == true
    }

    private fun refreshPacks() {
        val packs = store.list()
        packList.text =
            if (packs.isEmpty()) {
                getString(R.string.no_packs)
            } else {
                packs.joinToString("\n") { p ->
                    val mark = if (p.id == store.selected()?.id) "Selected" else "Tap to use"
                    "$mark: ${p.name}"
                }
            }
        languageEmpty.visibility = if (packs.isEmpty()) android.view.View.VISIBLE else android.view.View.GONE
        packList.setOnClickListener {
            val current = store.selected() ?: return@setOnClickListener
            if (packs.isEmpty()) return@setOnClickListener
            val ids = packs.map { it.id }
            val next = ids[(ids.indexOf(current.id) + 1) % ids.size]
            store.select(next)
            refreshPacks()
        }
        val selected = store.selected()
        val langs = selected?.languages ?: emptyList()
        langSpinner.visibility = if (langs.isEmpty()) android.view.View.GONE else android.view.View.VISIBLE
        langSpinner.isEnabled = langs.isNotEmpty()
        if (langs.isEmpty()) return
        langSpinner.adapter =
            ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, langs.map { LanguageLabels.label(it) })
        langSpinner.setSelection(langs.indexOf(prefs.sessionLang).coerceAtLeast(0))
        langSpinner.setOnItemSelectedListener(
            object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onItemSelected(
                    parent: android.widget.AdapterView<*>?,
                    view: android.view.View?,
                    position: Int,
                    id: Long
                ) {
                    prefs.sessionLang = langs[position]
                }

                override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
            }
        )
    }

    private fun toggleDictation() {
        if (testController?.isRunning == true) {
            status.text = getString(R.string.processing)
            mascot.mood = KiyoMascotView.Mood.IDLE
            testController?.stop()
            testController?.release()
            testController = null
            status.text = getString(R.string.done)
            dictate.text = getString(R.string.dictate)
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED
        ) {
            requestMic()
            return
        }
        val text = testBox.text?.toString().orEmpty()
        val start = testBox.selectionStart.coerceAtLeast(0)
        val end = testBox.selectionEnd.coerceAtLeast(0)
        val snap = FieldSnapshot(text.substring(0, minOf(start, end)), text.substring(maxOf(start, end)))
        testSnapshot = snap
        val controller =
            DictationController(
                context = this,
                onVisibleText = { dictated, _ -> applyDictation(dictated) },
                onError = { toast(it) },
                onStopped = { dictated ->
                    applyDictation(dictated)
                    status.text = getString(R.string.done)
                    dictate.text = getString(R.string.dictate)
                    testController = null
                },
                onProfileChanged = { refreshDeviceSummary() },
                onLevel = { level -> mascot.voiceLevel = level }
            )
        testController = controller
        if (controller.start(contextHint = snap.prefix)) {
            status.text = getString(R.string.listening)
            dictate.text = getString(R.string.stop)
            mascot.mood = KiyoMascotView.Mood.LISTENING
        } else {
            testController = null
            toast(getString(R.string.need_pack))
        }
    }

    private fun applyDictation(dictated: String) {
        val snap = testSnapshot ?: return
        val rendered = FieldComposer.render(snap, dictated)
        testBox.setText(rendered.text)
        testBox.setSelection(rendered.cursor.coerceIn(0, rendered.text.length))
    }

    private fun downloadPack(pack: OfficialPack) {
        status.text = getString(R.string.downloading, pack.title, 0)
        Thread {
            val result =
                runCatching {
                    val file =
                        PackDownloader(this).download(pack) { pct ->
                            runOnUiThread {
                                status.text = getString(R.string.downloading, pack.title, pct)
                            }
                        }
                    store.importFromFile(file, pack.fileName).getOrThrow().also {
                        file.delete()
                    }
                }
            runOnUiThread {
                result.fold(
                    onSuccess = {
                        prefs.sessionLang = pack.defaultLang
                        errorBanner.visibility = android.view.View.GONE
                        toast("${pack.title} is ready")
                        refreshPacks()
                        refreshStatus()
                        refreshOnboarding()
                    },
                    onFailure = {
                        showError(getString(R.string.error_download))
                        refreshStatus()
                    }
                )
            }
        }.start()
    }

    private fun pickNotesApp() {
        val candidates = NoteSink.notesCandidates(this)
        if (candidates.isEmpty()) {
            showError("No notes app is installed.")
            return
        }
        val labels = candidates.map { it.second }.toTypedArray()
        android.app.AlertDialog
            .Builder(this)
            .setTitle(R.string.choose_notes)
            .setItems(labels) { _, which ->
                prefs.notesPackage = candidates[which].first
                toast(candidates[which].second)
            }.show()
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun showError(msg: String) {
        errorBanner.text = msg
        errorBanner.visibility = android.view.View.VISIBLE
        errorBanner.alpha = 0f
        errorBanner.animate().alpha(1f).setDuration(180).start()
    }

    private fun showCard(card: MaterialCardView) {
        if (card.visibility == android.view.View.VISIBLE) return
        card.alpha = 0f
        card.visibility = android.view.View.VISIBLE
        card.animate().alpha(1f).setDuration(180).start()
    }

    private fun hideCard(card: MaterialCardView) {
        if (card.visibility != android.view.View.VISIBLE) return
        card.animate().alpha(0f).setDuration(140).withEndAction {
            card.visibility = android.view.View.GONE
            card.alpha = 1f
        }.start()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        refreshStatus()
        refreshOnboarding()
    }

    override fun onDestroy() {
        uiPowerMonitor?.stop()
        testController?.release()
        super.onDestroy()
    }
}
