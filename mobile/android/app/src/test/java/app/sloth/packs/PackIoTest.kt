package app.sloth.packs

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import java.util.zip.GZIPOutputStream

class PackIoTest {
    @Test
    fun detectsGzipAndTzfHeaders() {
        assertTrue(PackIo.isGzip(byteArrayOf(0x1f, 0x8b.toByte())))
        assertTrue(PackIo.isTzf("TZF7xxxx".toByteArray()))
        assertFalse(PackIo.isTzf("XXXX".toByteArray()))
    }

    @Test
    fun gunzipsPackBytes() {
        val raw = "TZF1payload-bytes-here".toByteArray()
        val gz = java.io.ByteArrayOutputStream()
        GZIPOutputStream(gz).use { it.write(raw) }
        val dest = File.createTempFile("pack", ".tzf")
        PackIo.copyMaybeGunzip(ByteArrayInputStream(gz.toByteArray()), dest, 1024)
        assertTrue(dest.readBytes().contentEquals(raw))
        dest.delete()
    }
}
