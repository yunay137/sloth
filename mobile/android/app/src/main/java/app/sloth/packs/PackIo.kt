package app.sloth.packs

import java.io.File
import java.io.InputStream
import java.util.zip.GZIPInputStream

object PackIo {
    fun isGzip(header: ByteArray): Boolean =
        header.size >= 2 && header[0] == 0x1f.toByte() && header[1] == 0x8b.toByte()

    fun isTzf(header: ByteArray): Boolean =
        header.size >= 3 &&
            header[0] == 'T'.code.toByte() &&
            header[1] == 'Z'.code.toByte() &&
            header[2] == 'F'.code.toByte()

    fun copyMaybeGunzip(input: InputStream, dest: File, maxBytes: Long) {
        val buffered = input.buffered()
        buffered.mark(4)
        val header = ByteArray(4)
        val n = buffered.read(header)
        buffered.reset()
        val stream =
            if (n >= 2 && isGzip(header)) {
                GZIPInputStream(buffered)
            } else {
                buffered
            }
        dest.outputStream().use { output ->
            val buf = ByteArray(64 * 1024)
            var total = 0L
            stream.use { src ->
                while (true) {
                    val read = src.read(buf)
                    if (read <= 0) break
                    total += read
                    if (total > maxBytes) {
                        throw IllegalArgumentException("Pack exceeds 256 MB limit")
                    }
                    output.write(buf, 0, read)
                }
            }
        }
    }
}
