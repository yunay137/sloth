package app.sloth.overlay

import org.junit.Assert.assertEquals
import org.junit.Test

class SpriteManifestTest {
    @Test
    fun parsesBuildClipFromManifest() {
        val json = """
            {"sheet":"sloth_builder_hammer_24","frameWidth":72,"frameHeight":72,"star":"sloth_star_trail_00",
             "clips":{"idle":{"frames":[0],"frameMs":120},"build":{"frames":[0,1,2,3],"frameMs":80}}}
        """.trimIndent()
        val manifest = SpriteManifestLoader.parse(json)
        assertEquals(listOf(0, 1, 2, 3), manifest.clip("build").frames)
        assertEquals(80, manifest.clip("build").frameMs)
        assertEquals(listOf(0), manifest.clip("idle").frames)
    }
}
