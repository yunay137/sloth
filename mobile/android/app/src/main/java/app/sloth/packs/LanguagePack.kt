package app.sloth.packs

import java.io.File

/**
 * Installed language pack. The language-coverage PR can add a richer manifest
 * (checksums, LID hints) without changing the UI contract.
 */
interface LanguagePack {
    val id: String
    val name: String
    val fileName: String
    val languages: List<String>
    fun file(dir: File): File
}

data class InstalledLanguagePack(
    override val id: String,
    override val name: String,
    override val fileName: String,
    override val languages: List<String>
) : LanguagePack {
    override fun file(dir: File): File = File(dir, fileName)
}

fun interface PackValidator {
    fun validate(file: File): Result<List<String>>
}
