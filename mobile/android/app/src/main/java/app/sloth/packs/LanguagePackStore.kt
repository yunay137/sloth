package app.sloth.packs

import android.content.Context
import android.net.Uri
import app.sloth.SlothPrefs
import dev.tinyvoice.TinyVoiceEngine
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

class LanguagePackStore(
    private val context: Context,
    private val validator: PackValidator = EnginePackValidator
) {
    private val dir = File(context.filesDir, "packs").apply { mkdirs() }
    private val indexFile = File(dir, "index.json")
    private val prefs = SlothPrefs(context)

    fun list(): List<LanguagePack> {
        if (!indexFile.isFile) return emptyList()
        val arr = JSONArray(indexFile.readText())
        val out = ArrayList<LanguagePack>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            val langs = o.getJSONArray("languages")
            val langList = ArrayList<String>(langs.length())
            for (j in 0 until langs.length()) langList += langs.getString(j)
            out +=
                InstalledLanguagePack(
                    id = o.getString("id"),
                    name = o.getString("name"),
                    fileName = o.getString("fileName"),
                    languages = langList
                )
        }
        return out.filter { it.file(dir).isFile }
    }

    fun selected(): LanguagePack? {
        val id = prefs.selectedPackId
        val packs = list()
        return packs.firstOrNull { it.id == id } ?: packs.firstOrNull()
    }

    fun select(id: String) {
        prefs.selectedPackId = id
        val pack = list().firstOrNull { it.id == id } ?: return
        if (prefs.sessionLang !in pack.languages) {
            prefs.sessionLang = pack.languages.first()
        }
    }

    fun delete(id: String) {
        val packs = list().toMutableList()
        val pack = packs.firstOrNull { it.id == id } ?: return
        pack.file(dir).delete()
        packs.removeAll { it.id == id }
        writeIndex(packs)
        if (prefs.selectedPackId == id) {
            prefs.selectedPackId = packs.firstOrNull()?.id
        }
    }

    fun importFromUri(uri: Uri, displayName: String?): Result<LanguagePack> {
        val name = (displayName ?: "pack.tzf").substringAfterLast('/')
        val tmp = File(context.cacheDir, "import-${UUID.randomUUID()}.tzf")
        return try {
            context.contentResolver.openInputStream(uri)?.use { input ->
                PackIo.copyMaybeGunzip(input, tmp, MAX_BYTES)
            } ?: return Result.failure(IllegalArgumentException("Could not read the selected file"))
            installValidated(tmp, friendlyName(name))
        } catch (e: Exception) {
            Result.failure(e)
        } finally {
            tmp.delete()
        }
    }

    fun importFromFile(file: File, displayName: String): Result<LanguagePack> {
        val tmp = File(context.cacheDir, "import-${UUID.randomUUID()}.tzf")
        return try {
            file.inputStream().use { input ->
                PackIo.copyMaybeGunzip(input, tmp, MAX_BYTES)
            }
            installValidated(tmp, friendlyName(displayName))
        } catch (e: Exception) {
            Result.failure(e)
        } finally {
            tmp.delete()
        }
    }

    private fun installValidated(tmp: File, name: String): Result<LanguagePack> {
        if (tmp.length() < 16) {
            return Result.failure(IllegalArgumentException("File is too small to be a .tzf model"))
        }
        val magic = ByteArray(4)
        tmp.inputStream().use { it.read(magic) }
        if (!PackIo.isTzf(magic)) {
            return Result.failure(IllegalArgumentException("File is not a TinyASR .tzf pack"))
        }
        val languages = validator.validate(tmp).getOrElse { err ->
            return Result.failure(err)
        }
        val id = UUID.randomUUID().toString()
        val destName = "$id.tzf"
        val dest = File(dir, destName)
        val staging = File(dir, "$destName.part")
        tmp.copyTo(staging, overwrite = true)
        if (dest.exists()) dest.delete()
        if (!staging.renameTo(dest)) {
            staging.copyTo(dest, overwrite = true)
            staging.delete()
        }
        val pack = InstalledLanguagePack(id, name, destName, languages)
        val packs = list().toMutableList()
        packs.removeAll { it.name == name }
        packs += pack
        writeIndex(packs)
        select(id)
        prefs.sessionLang = languages.firstOrNull { it == "en" || it == "hi" } ?: languages.first()
        return Result.success(pack)
    }

    private fun friendlyName(raw: String): String =
        raw.removeSuffix(".gz").removeSuffix(".tzf").ifBlank { "pack" }

    private fun writeIndex(packs: List<LanguagePack>) {
        val arr = JSONArray()
        for (p in packs) {
            arr.put(
                JSONObject()
                    .put("id", p.id)
                    .put("name", p.name)
                    .put("fileName", p.fileName)
                    .put("languages", JSONArray(p.languages))
            )
        }
        indexFile.writeText(arr.toString())
    }

    companion object {
        const val MAX_BYTES = 256L * 1024L * 1024L
    }
}

object EnginePackValidator : PackValidator {
    override fun validate(file: File): Result<List<String>> {
        val probe = TinyVoiceEngine.probe(file.absolutePath)
        return if (probe.ok) Result.success(probe.languages)
        else Result.failure(IllegalArgumentException(probe.error ?: "Model validation failed"))
    }
}
