package app.sloth.overlay

import android.content.Context
import org.json.JSONObject

data class SpriteClip(
    val name: String,
    val frames: List<Int>,
    val frameMs: Int
)

data class SpriteManifest(
    val sheet: String,
    val frameWidth: Int,
    val frameHeight: Int,
    val clips: Map<String, SpriteClip>,
    val star: String
) {
    fun clip(name: String): SpriteClip = clips[name] ?: clips.getValue("idle")
}

/**
 * Loads the creature sprite manifest from assets. The art PR can replace the
 * JSON and sheet without changing the overlay renderer.
 */
object SpriteManifestLoader {
    const val ASSET_PATH = "sprites/creature.json"

    fun load(context: Context): SpriteManifest {
        return try {
            val json = context.assets.open(ASSET_PATH).bufferedReader().use { it.readText() }
            parse(json)
        } catch (_: Exception) {
            placeholder()
        }
    }

    fun parse(json: String): SpriteManifest {
        val root = JSONObject(json)
        val clipsJson = root.getJSONObject("clips")
        val clips = LinkedHashMap<String, SpriteClip>()
        val keys = clipsJson.keys()
        while (keys.hasNext()) {
            val name = keys.next()
            val obj = clipsJson.getJSONObject(name)
            val framesArr = obj.getJSONArray("frames")
            val frames = ArrayList<Int>(framesArr.length())
            for (i in 0 until framesArr.length()) frames += framesArr.getInt(i)
            clips[name] = SpriteClip(name, frames, obj.optInt("frameMs", 90))
        }
        return SpriteManifest(
            sheet = root.optString("sheet", "creature_sheet"),
            frameWidth = root.optInt("frameWidth", 16),
            frameHeight = root.optInt("frameHeight", 16),
            clips = clips,
            star = root.optString("star", "star_bright")
        )
    }

    fun placeholder(): SpriteManifest = SpriteManifest(
        sheet = "sloth_builder_hammer_24",
        frameWidth = 24,
        frameHeight = 24,
        clips = mapOf(
            "idle" to SpriteClip("idle", listOf(0), 120),
            "build" to SpriteClip("build", listOf(0, 1, 2, 3), 80)
        ),
        star = "sloth_star_trail"
    )
}
