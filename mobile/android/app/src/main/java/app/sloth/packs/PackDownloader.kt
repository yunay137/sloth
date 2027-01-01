package app.sloth.packs

import android.content.Context
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

class PackDownloader(
    private val context: Context
) {
    fun download(
        pack: OfficialPack,
        onProgress: (Int) -> Unit
    ): File {
        val dest = File(context.cacheDir, pack.fileName)
        val conn = (URL(pack.url).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 20000
            readTimeout = 30000
            setRequestProperty("User-Agent", "Sloth/0.1")
        }
        try {
            conn.connect()
            if (conn.responseCode !in 200..299) {
                throw IllegalStateException("Download failed (${conn.responseCode})")
            }
            val total = conn.contentLengthLong.coerceAtLeast(1L)
            dest.outputStream().use { output ->
                conn.inputStream.use { input ->
                    val buf = ByteArray(64 * 1024)
                    var readTotal = 0L
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        output.write(buf, 0, n)
                        readTotal += n
                        onProgress(((readTotal * 100) / total).toInt().coerceIn(0, 100))
                    }
                }
            }
            return dest
        } finally {
            conn.disconnect()
        }
    }
}
