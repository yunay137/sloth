package app.sloth.packs

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

class PackDownloader(
    private val context: Context
) {
    fun download(
        pack: OfficialPack,
        onProgress: (Int) -> Unit
    ): File {
        val tmp = File(context.cacheDir, pack.fileName + ".part")
        val dest = File(context.cacheDir, pack.fileName)
        val conn = (URL(pack.url).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 20000
            readTimeout = 60000
            setRequestProperty("User-Agent", "Sloth/1.0")
        }
        try {
            conn.connect()
            if (conn.responseCode !in 200..299) {
                throw IllegalStateException("Download failed (${conn.responseCode})")
            }
            val total = conn.contentLengthLong.coerceAtLeast(1L)
            val digest = MessageDigest.getInstance("SHA-256")
            FileOutputStream(tmp).use { output ->
                conn.inputStream.use { input ->
                    val buf = ByteArray(64 * 1024)
                    var readTotal = 0L
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        digest.update(buf, 0, n)
                        output.write(buf, 0, n)
                        readTotal += n
                        onProgress(((readTotal * 100) / total).toInt().coerceIn(0, 100))
                    }
                    output.fd.sync()
                }
            }
            val hex = digest.digest().joinToString("") { b -> "%02x".format(b) }
            if (!hex.equals(pack.sha256, ignoreCase = true)) {
                tmp.delete()
                throw IllegalStateException("Downloaded pack failed SHA-256 verification")
            }
            if (dest.exists()) dest.delete()
            if (!tmp.renameTo(dest)) {
                tmp.copyTo(dest, overwrite = true)
                tmp.delete()
            }
            return dest
        } finally {
            conn.disconnect()
            if (tmp.exists() && tmp != dest) tmp.delete()
        }
    }
}
