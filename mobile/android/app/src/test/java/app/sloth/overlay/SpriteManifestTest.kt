package app.sloth.overlay

import org.junit.Assert.assertEquals
import org.junit.Test

class SpriteManifestTest {
    @Test
    fun parsesBuildClipFromManifest() {
        val json = """
            {"sheet":"creature_sheet","frameWidth":16,"frameHeight":16,"star":"star_bright",
             "clips":{"idle":{"frames":[0],"frameMs":120},"build":{"frames":[1,2,3,4],"frameMs":90}}}
        """.trimIndent()
        val manifest = SpriteManifestLoader.parse(json)
        assertEquals(listOf(1, 2, 3, 4), manifest.clip("build").frames)
        assertEquals(90, manifest.clip("build").frameMs)
        assertEquals(listOf(0), manifest.clip("idle").frames)
    }
}
