#!/usr/bin/env python3
"""Reproduce every Sloth visual-identity asset from pixel grids and tokens.

Usage:
    python3 design/generate_assets.py
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from character import (  # noqa: E402
    bubble_error,
    bubble_idle,
    bubble_listen,
    bubble_process,
    bubble_success,
    builder_drill,
    builder_hammer,
    builder_idle,
    builder_weld,
    star_image,
)
from pixel import PALETTE  # noqa: E402

OUT = ROOT
SPRITES = OUT / "sprites"
SHEETS = OUT / "sheets"
ICONS = OUT / "icons"
ILLUS = OUT / "illustrations"
PREVIEWS = OUT / "previews"
ANDROID = OUT / "android" / "res"
APP_RES = ROOT.parent / "mobile" / "android" / "sloth-res"

PAPER = (244, 239, 230, 255)
INK = (27, 23, 20, 255)
NIGHT = (22, 19, 16, 255)
BARK = (58, 49, 40, 255)

FONT_REG = "/usr/share/fonts/truetype/macos/Inter-Regular.ttf"
FONT_MED = "/usr/share/fonts/truetype/macos/Inter-Medium.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/macos/Inter-Bold.ttf"
FONT_HI = "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"
FONT_HI_B = "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"
FONT_TA = "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"
FONT_BN = "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", size)


def ensure_dirs() -> None:
    for path in (SPRITES, SHEETS, ICONS, ILLUS, PREVIEWS, ANDROID):
        path.mkdir(parents=True, exist_ok=True)
    for folder in (
        "drawable-nodpi",
        "drawable",
        "mipmap-mdpi",
        "mipmap-hdpi",
        "mipmap-xhdpi",
        "mipmap-xxhdpi",
        "mipmap-xxxhdpi",
        "mipmap-anydpi-v26",
        "values",
        "values-night",
        "anim",
        "raw",
    ):
        (ANDROID / folder).mkdir(parents=True, exist_ok=True)


def save_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "PNG", optimize=True)


def nn(img: Image.Image, scale: int) -> Image.Image:
    if scale == 1:
        return img
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def sheet_from_images(images: list[Image.Image], cols: int | None = None) -> Image.Image:
    cols = cols or len(images)
    rows = math.ceil(len(images) / cols)
    fw, fh = images[0].size
    sheet = Image.new("RGBA", (cols * fw, rows * fh), (0, 0, 0, 0))
    for i, im in enumerate(images):
        sheet.paste(im, ((i % cols) * fw, (i // cols) * fh), im)
    return sheet


ANIMATIONS = []


def register(name: str, images: list[Image.Image], duration_ms: int, loop: bool, fw: int, fh: int) -> dict:
    spec = {
        "name": name,
        "frameWidth": fw,
        "frameHeight": fh,
        "frameCount": len(images),
        "durationMs": duration_ms,
        "loop": loop,
        "frames": [{"index": i, "durationMs": duration_ms} for i in range(len(images))],
    }
    ANIMATIONS.append(spec)
    return spec


def export_anim(name: str, images_1x: list[Image.Image], duration_ms: int, loop: bool, scales=(1, 2, 3, 4)) -> None:
    fw, fh = images_1x[0].size
    register(name, images_1x, duration_ms, loop, fw, fh)
    dest = SPRITES / name
    dest.mkdir(parents=True, exist_ok=True)
    for scale in scales:
        scaled = [nn(im, scale) for im in images_1x]
        for i, im in enumerate(scaled):
            save_png(im, dest / f"{name}_{i:02d}@{scale}x.png")
        sheet = sheet_from_images(scaled)
        save_png(sheet, SHEETS / f"{name}@{scale}x.png")
        if scale == 3:
            save_png(sheet, ANDROID / "drawable-nodpi" / f"sloth_{name}.png")
            for i, im in enumerate(scaled):
                save_png(im, ANDROID / "drawable-nodpi" / f"sloth_{name}_{i:02d}.png")


def build_sprites() -> dict[str, list[Image.Image]]:
    catalog: dict[str, list[Image.Image]] = {}

    idle = [bubble_idle(i).to_image() for i in range(6)]
    catalog["bubble_idle"] = idle
    export_anim("bubble_idle", idle, 180, True)

    for level in (0, 1, 2):
        frames = [bubble_listen(level, i).to_image() for i in range(4)]
        key = f"bubble_listen_l{level}"
        catalog[key] = frames
        export_anim(key, frames, 90, True)

    process = [bubble_process(i).to_image() for i in range(6)]
    catalog["bubble_process"] = process
    export_anim("bubble_process", process, 140, True)

    success = [bubble_success(i).to_image() for i in range(4)]
    catalog["bubble_success"] = success
    export_anim("bubble_success", success, 120, False)

    error = [bubble_error(i).to_image() for i in range(4)]
    catalog["bubble_error"] = error
    export_anim("bubble_error", error, 160, True)

    for size in (16, 24, 32):
        idle_b = [builder_idle(size, i).to_image() for i in range(4)]
        catalog[f"builder_idle_{size}"] = idle_b
        export_anim(f"builder_idle_{size}", idle_b, 200, True)

        hammer = [builder_hammer(size, i).to_image() for i in range(4)]
        catalog[f"builder_hammer_{size}"] = hammer
        export_anim(f"builder_hammer_{size}", hammer, 80, True)

        drill = [builder_drill(size, i).to_image() for i in range(4)]
        catalog[f"builder_drill_{size}"] = drill
        export_anim(f"builder_drill_{size}", drill, 70, True)

        weld = [builder_weld(size, i).to_image() for i in range(6)]
        catalog[f"builder_weld_{size}"] = weld
        export_anim(f"builder_weld_{size}", weld, 70, True)

    stars = [star_image(i) for i in range(6)]
    catalog["star_trail"] = stars
    export_anim("star_trail", stars, 80, False)
    return catalog


def hex_of(rgba) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgba[:3])


def rel_luminance(rgb) -> float:
    def f(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = [f(x) for x in rgb[:3]]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b) -> float:
    l1, l2 = rel_luminance(a), rel_luminance(b)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


TOKENS = {
    "light": {
        "primary": "#6B4A2A",
        "onPrimary": "#FFF8EE",
        "primaryContainer": "#F0D7B8",
        "onPrimaryContainer": "#2A1C10",
        "secondary": "#2F6A66",
        "onSecondary": "#F4FFFD",
        "secondaryContainer": "#CDE6E3",
        "onSecondaryContainer": "#0E2422",
        "tertiary": "#8A4B24",
        "onTertiary": "#FFF6EE",
        "error": "#A33B32",
        "onError": "#FFF6F4",
        "background": "#F7F1E6",
        "onBackground": "#1B1714",
        "surface": "#F7F1E6",
        "onSurface": "#1B1714",
        "surfaceVariant": "#E8DCC8",
        "onSurfaceVariant": "#4A4036",
        "outline": "#7A6C5C",
        "outlineVariant": "#CDBFAE",
        "inverseSurface": "#2A241E",
        "inverseOnSurface": "#F4EFE6",
        "scrim": "#1B1714",
    },
    "dark": {
        "primary": "#E0B57A",
        "onPrimary": "#2A1C10",
        "primaryContainer": "#5A3E24",
        "onPrimaryContainer": "#F6E2C4",
        "secondary": "#8FCCC6",
        "onSecondary": "#0E2422",
        "secondaryContainer": "#1E4542",
        "onSecondaryContainer": "#CDE6E3",
        "tertiary": "#E39A62",
        "onTertiary": "#2A160C",
        "error": "#F0B4AE",
        "onError": "#3B0E0C",
        "background": "#161310",
        "onBackground": "#F4EFE6",
        "surface": "#161310",
        "onSurface": "#F4EFE6",
        "surfaceVariant": "#3A322A",
        "onSurfaceVariant": "#D2C6B6",
        "outline": "#A89884",
        "outlineVariant": "#4A4036",
        "inverseSurface": "#F4EFE6",
        "inverseOnSurface": "#1B1714",
        "scrim": "#000000",
    },
}


def parse_hex(value: str):
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def write_android_values() -> None:
    def colors_xml(scheme: dict, night: bool) -> str:
        lines = ['<?xml version="1.0" encoding="utf-8"?>', "<resources>"]
        prefix = "md_theme_dark_" if night else "md_theme_light_"
        for key, value in scheme.items():
            lines.append(f'    <color name="{prefix}{key}">{value}</color>')
            if not night:
                lines.append(f'    <color name="sloth_{key}">{value}</color>')
        if not night:
            lines.append('    <color name="ic_launcher_background">#3A3128</color>')
            lines.append('    <color name="sloth_star">#F0C45A</color>')
            lines.append('    <color name="sloth_ember">#C45A28</color>')
            lines.append('    <color name="sloth_fur">#8C7356</color>')
            lines.append('    <color name="sloth_cream">#E8D4B0</color>')
            lines.append('    <color name="sloth_ink">#1B1714</color>')
        lines.append("</resources>")
        return "\n".join(lines) + "\n"

    (ANDROID / "values" / "colors.xml").write_text(colors_xml(TOKENS["light"], False), encoding="utf-8")
    (ANDROID / "values-night" / "colors.xml").write_text(colors_xml(TOKENS["dark"], True), encoding="utf-8")

    themes = """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <style name="Theme.Sloth" parent="Theme.Material3.DayNight.NoActionBar">
        <item name="colorPrimary">@color/sloth_primary</item>
        <item name="colorOnPrimary">@color/sloth_onPrimary</item>
        <item name="colorPrimaryContainer">@color/sloth_primaryContainer</item>
        <item name="colorOnPrimaryContainer">@color/sloth_onPrimaryContainer</item>
        <item name="colorSecondary">@color/sloth_secondary</item>
        <item name="colorOnSecondary">@color/sloth_onSecondary</item>
        <item name="colorSecondaryContainer">@color/sloth_secondaryContainer</item>
        <item name="colorOnSecondaryContainer">@color/sloth_onSecondaryContainer</item>
        <item name="colorTertiary">@color/sloth_tertiary</item>
        <item name="colorOnTertiary">@color/sloth_onTertiary</item>
        <item name="colorError">@color/sloth_error</item>
        <item name="colorOnError">@color/sloth_onError</item>
        <item name="android:colorBackground">@color/sloth_background</item>
        <item name="colorSurface">@color/sloth_surface</item>
        <item name="colorOnSurface">@color/sloth_onSurface</item>
        <item name="colorSurfaceVariant">@color/sloth_surfaceVariant</item>
        <item name="colorOnSurfaceVariant">@color/sloth_onSurfaceVariant</item>
        <item name="colorOutline">@color/sloth_outline</item>
        <item name="colorOutlineVariant">@color/sloth_outlineVariant</item>
        <item name="android:navigationBarColor">@color/sloth_surface</item>
        <item name="android:statusBarColor">@color/sloth_surface</item>
        <item name="android:windowLightStatusBar">true</item>
    </style>
</resources>
"""
    themes_night = """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <style name="Theme.Sloth" parent="Theme.Material3.DayNight.NoActionBar">
        <item name="colorPrimary">@color/md_theme_dark_primary</item>
        <item name="colorOnPrimary">@color/md_theme_dark_onPrimary</item>
        <item name="colorPrimaryContainer">@color/md_theme_dark_primaryContainer</item>
        <item name="colorOnPrimaryContainer">@color/md_theme_dark_onPrimaryContainer</item>
        <item name="colorSecondary">@color/md_theme_dark_secondary</item>
        <item name="colorOnSecondary">@color/md_theme_dark_onSecondary</item>
        <item name="colorSecondaryContainer">@color/md_theme_dark_secondaryContainer</item>
        <item name="colorOnSecondaryContainer">@color/md_theme_dark_onSecondaryContainer</item>
        <item name="colorTertiary">@color/md_theme_dark_tertiary</item>
        <item name="colorOnTertiary">@color/md_theme_dark_onTertiary</item>
        <item name="colorError">@color/md_theme_dark_error</item>
        <item name="colorOnError">@color/md_theme_dark_onError</item>
        <item name="android:colorBackground">@color/md_theme_dark_background</item>
        <item name="colorSurface">@color/md_theme_dark_surface</item>
        <item name="colorOnSurface">@color/md_theme_dark_onSurface</item>
        <item name="colorSurfaceVariant">@color/md_theme_dark_surfaceVariant</item>
        <item name="colorOnSurfaceVariant">@color/md_theme_dark_onSurfaceVariant</item>
        <item name="colorOutline">@color/md_theme_dark_outline</item>
        <item name="colorOutlineVariant">@color/md_theme_dark_outlineVariant</item>
        <item name="android:navigationBarColor">@color/md_theme_dark_surface</item>
        <item name="android:statusBarColor">@color/md_theme_dark_surface</item>
        <item name="android:windowLightStatusBar">false</item>
    </style>
</resources>
"""
    (ANDROID / "values" / "themes.xml").write_text(themes, encoding="utf-8")
    (ANDROID / "values-night" / "themes.xml").write_text(themes_night, encoding="utf-8")

    dimens = """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <dimen name="sloth_space_xxs">4dp</dimen>
    <dimen name="sloth_space_xs">8dp</dimen>
    <dimen name="sloth_space_sm">12dp</dimen>
    <dimen name="sloth_space_md">16dp</dimen>
    <dimen name="sloth_space_lg">24dp</dimen>
    <dimen name="sloth_space_xl">32dp</dimen>
    <dimen name="sloth_space_xxl">40dp</dimen>
    <dimen name="sloth_space_xxxl">48dp</dimen>

    <dimen name="sloth_radius_xs">8dp</dimen>
    <dimen name="sloth_radius_sm">12dp</dimen>
    <dimen name="sloth_radius_md">16dp</dimen>
    <dimen name="sloth_radius_lg">24dp</dimen>
    <dimen name="sloth_radius_xl">28dp</dimen>
    <dimen name="sloth_radius_bubble">32dp</dimen>
    <dimen name="sloth_radius_full">999dp</dimen>

    <dimen name="sloth_bubble_size">64dp</dimen>
    <dimen name="sloth_bubble_size_expanded">88dp</dimen>
    <dimen name="sloth_creature_size">48dp</dimen>
    <dimen name="sloth_touch_min">48dp</dimen>
    <dimen name="sloth_icon">24dp</dimen>

    <integer name="sloth_motion_bubble_appear_ms">220</integer>
    <integer name="sloth_motion_bubble_expand_ms">280</integer>
    <integer name="sloth_motion_bubble_dismiss_ms">180</integer>
    <integer name="sloth_motion_creature_step_ms">90</integer>
    <integer name="sloth_motion_tool_frame_ms">80</integer>
    <integer name="sloth_motion_star_fade_ms">80</integer>
    <integer name="sloth_motion_listen_pulse_ms">90</integer>
</resources>
"""
    (ANDROID / "values" / "dimens.xml").write_text(dimens, encoding="utf-8")

    (ANDROID / "anim" / "sloth_emphasized_decelerate.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<pathInterpolator xmlns:android="http://schemas.android.com/apk/res/android"
    android:pathData="M 0,0 C 0.05,0.7 0.1,1 1,1" />
""",
        encoding="utf-8",
    )
    (ANDROID / "anim" / "sloth_emphasized_accelerate.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<pathInterpolator xmlns:android="http://schemas.android.com/apk/res/android"
    android:pathData="M 0,0 C 0.3,0 0.8,0.15 1,1" />
""",
        encoding="utf-8",
    )
    (ANDROID / "anim" / "sloth_standard.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<pathInterpolator xmlns:android="http://schemas.android.com/apk/res/android"
    android:pathData="M 0,0 C 0.2,0 0,1 1,1" />
""",
        encoding="utf-8",
    )

    (ANDROID / "mipmap-anydpi-v26" / "ic_launcher.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/ic_launcher_background" />
    <foreground android:drawable="@drawable/ic_launcher_foreground" />
    <monochrome android:drawable="@drawable/ic_launcher_monochrome" />
</adaptive-icon>
""",
        encoding="utf-8",
    )
    (ANDROID / "mipmap-anydpi-v26" / "ic_launcher_round.xml").write_text(
        (ANDROID / "mipmap-anydpi-v26" / "ic_launcher.xml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )


def write_manifests() -> None:
    palette = {k: hex_of(v) for k, v in PALETTE.items() if v}
    payload = {
        "character": "Vani",
        "baseSizesPx": {"bubble": 32, "builder": [16, 24, 32], "star": 8},
        "filter": "nearest",
        "androidSheetScale": 3,
        "palette": palette,
        "animations": ANIMATIONS,
        "notes": "Slice sheets left-to-right. Prefer @3x frames in drawable-nodpi. Use nearest-neighbour scaling only.",
    }
    (OUT / "frames.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (ANDROID / "raw" / "sloth_frames.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    xml = ['<?xml version="1.0" encoding="utf-8"?>', "<sloth-frames filter=\"nearest\" androidSheetScale=\"3\">"]
    for anim in ANIMATIONS:
        xml.append(
            f'  <animation name="{anim["name"]}" frameWidth="{anim["frameWidth"]}" '
            f'frameHeight="{anim["frameHeight"]}" durationMs="{anim["durationMs"]}" '
            f'loop="{str(anim["loop"]).lower()}" sheet="sloth_{anim["name"]}.png">'
        )
        for fr in anim["frames"]:
            xml.append(f'    <frame index="{fr["index"]}" durationMs="{fr["durationMs"]}" />')
        xml.append("  </animation>")
    xml.append("</sloth-frames>")
    text = "\n".join(xml) + "\n"
    (OUT / "frames.xml").write_text(text, encoding="utf-8")
    (ANDROID / "raw" / "sloth_frames.xml").write_text(text, encoding="utf-8")

    # AnimationDrawable helpers for the default 24px builder and 32px bubble.
    for name in (
        "bubble_idle",
        "bubble_listen_l0",
        "bubble_listen_l1",
        "bubble_listen_l2",
        "bubble_process",
        "bubble_success",
        "bubble_error",
        "builder_idle_24",
        "builder_hammer_24",
        "builder_drill_24",
        "builder_weld_24",
        "star_trail",
    ):
        anim = next(a for a in ANIMATIONS if a["name"] == name)
        lines = [
            '<?xml version="1.0" encoding="utf-8"?>',
            f'<animation-list xmlns:android="http://schemas.android.com/apk/res/android" android:oneshot="{str(not anim["loop"]).lower()}">',
        ]
        for fr in anim["frames"]:
            lines.append(
                f'    <item android:drawable="@drawable/sloth_{name}_{fr["index"]:02d}" android:duration="{fr["durationMs"]}" />'
            )
        lines.append("</animation-list>")
        (ANDROID / "drawable" / f"sloth_anim_{name}.xml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw_round_rect(draw, box, radius, fill):
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def make_icon_face(size: int, bg=None, mono=False, fill_ratio: float = 1.0) -> Image.Image:
    face = bubble_idle(0).to_image()
    target = max(16, int(size * fill_ratio))
    scaled = face.resize((target, target), Image.NEAREST)
    canvas = Image.new("RGBA", (size, size), bg if bg else (0, 0, 0, 0))
    x = (size - scaled.width) // 2
    y = (size - scaled.height) // 2 + max(1, size // 40)
    if mono:
        px = scaled.load()
        for yy in range(scaled.height):
            for xx in range(scaled.width):
                r, g, b, a = px[xx, yy]
                if a:
                    px[xx, yy] = (255, 255, 255, a)
    canvas.paste(scaled, (x, y), scaled)
    return canvas


def build_icons() -> None:
    # Adaptive layers at 432px (xxxhdpi 108dp). Keep the face inside the 66% safe zone.
    fg = make_icon_face(432, fill_ratio=0.62)
    save_png(fg, ICONS / "ic_launcher_foreground.png")
    save_png(fg, ANDROID / "drawable" / "ic_launcher_foreground.png")
    bg = Image.new("RGBA", (432, 432), (58, 49, 40, 255))
    save_png(bg, ICONS / "ic_launcher_background.png")
    save_png(bg, ANDROID / "drawable" / "ic_launcher_background.png")
    mono = make_icon_face(432, mono=True, fill_ratio=0.62)
    save_png(mono, ICONS / "ic_launcher_monochrome.png")
    save_png(mono, ANDROID / "drawable" / "ic_launcher_monochrome.png")

    densities = {
        "mipmap-mdpi": 48,
        "mipmap-hdpi": 72,
        "mipmap-xhdpi": 96,
        "mipmap-xxhdpi": 144,
        "mipmap-xxxhdpi": 192,
    }
    play = Image.new("RGBA", (512, 512), (58, 49, 40, 255))
    face = make_icon_face(512, fill_ratio=0.78)
    play.paste(face, (0, 0), face)
    save_png(play, ICONS / "play_store_512.png")

    for folder, size in densities.items():
        icon = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(icon)
        draw.rounded_rectangle((0, 0, size - 1, size - 1), radius=size // 5, fill=(58, 49, 40, 255))
        face = make_icon_face(size, fill_ratio=0.86)
        icon.paste(face, (0, 0), face)
        save_png(icon, ICONS / f"ic_launcher_{size}.png")
        save_png(icon, ANDROID / folder / "ic_launcher.png")
        save_png(icon, ANDROID / folder / "ic_launcher_round.png")

    # notification / status glyph
    glyph = make_icon_face(96, mono=True)
    save_png(glyph, ICONS / "ic_stat_sloth.png")
    save_png(glyph, ANDROID / "drawable-nodpi" / "ic_stat_sloth.png")


def build_widget() -> None:
    w, h = 320, 160
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=28, fill=(247, 241, 230, 255))
    draw.rounded_rectangle((16, 88, w - 16, 140), radius=16, fill=(232, 220, 200, 255))
    # fake keys
    for i in range(8):
        x = 28 + i * 34
        draw.rounded_rectangle((x, 100, x + 26, 126), radius=6, fill=(247, 241, 230, 255))
    bubble = nn(bubble_idle(0).to_image(), 2)
    img.paste(bubble, (128, 12), bubble)
    draw.text((20, 20), "Sloth", font=font(FONT_MED, 22), fill=INK)
    draw.text((20, 48), "Tap to dictate", font=font(FONT_REG, 14), fill=(74, 64, 54, 255))
    save_png(img, ILLUS / "widget_preview.png")
    save_png(nn(img, 2), ILLUS / "widget_preview@2x.png")
    save_png(img, ANDROID / "drawable-nodpi" / "sloth_widget_preview.png")

    dark = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(dark)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=28, fill=(22, 19, 16, 255))
    d.rounded_rectangle((16, 88, w - 16, 140), radius=16, fill=(58, 50, 42, 255))
    for i in range(8):
        x = 28 + i * 34
        d.rounded_rectangle((x, 100, x + 26, 126), radius=6, fill=(42, 36, 30, 255))
    dark.paste(bubble, (128, 12), bubble)
    d.text((20, 20), "Sloth", font=font(FONT_MED, 22), fill=(244, 239, 230, 255))
    d.text((20, 48), "Tap to dictate", font=font(FONT_REG, 14), fill=(210, 198, 182, 255))
    save_png(dark, ILLUS / "widget_preview_dark.png")
    save_png(dark, ANDROID / "drawable-nodpi" / "sloth_widget_preview_dark.png")


def phone_chrome(draw, box, dark=False):
    x0, y0, x1, y1 = box
    fill = (22, 19, 16, 255) if dark else (247, 241, 230, 255)
    draw.rounded_rectangle(box, radius=28, fill=fill)
    key = (58, 50, 42, 255) if dark else (232, 220, 200, 255)
    cap = (42, 36, 30, 255) if dark else (247, 241, 230, 255)
    draw.rounded_rectangle((x0 + 12, y1 - 78, x1 - 12, y1 - 16), radius=14, fill=key)
    for row, n in enumerate((8, 7, 6)):
        for i in range(n):
            kx = x0 + 22 + i * 22 + row * 8
            ky = y1 - 70 + row * 16
            draw.rounded_rectangle((kx, ky, kx + 16, ky + 12), radius=3, fill=cap)


def build_onboarding() -> None:
    pages = []
    titles = [
        ("Tap the bubble", "A quiet control sits above the keyboard."),
        ("Speak naturally", "Hindi, Tamil, Bengali, and every Indian language."),
        ("Text is built in place", "Vani sets each letter, then the trail fades."),
    ]
    for idx, (title, body) in enumerate(titles):
        img = Image.new("RGBA", (360, 520), PAPER)
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((24, 24, 336, 360), radius=28, fill=(232, 220, 200, 255))
        phone_chrome(draw, (78, 48, 282, 340))
        if idx == 0:
            bubble = nn(bubble_idle(1).to_image(), 3)
            img.paste(bubble, (132, 168), bubble)
            draw.ellipse((168, 250, 196, 278), outline=(47, 106, 102, 255), width=3)
        elif idx == 1:
            bubble = nn(bubble_listen(2, 1).to_image(), 3)
            img.paste(bubble, (132, 132), bubble)
            chips = [("हिन्दी", FONT_HI), ("தமிழ்", FONT_TA), ("বাংলা", FONT_BN), ("English", FONT_REG)]
            x = 40
            for label, fp in chips:
                tw = draw.textlength(label, font=font(fp, 13))
                draw.rounded_rectangle((x, 368, x + tw + 18, 392), radius=12, fill=(205, 230, 227, 255))
                draw.text((x + 9, 372), label, font=font(fp, 13), fill=(14, 36, 34, 255))
                x += tw + 22
        else:
            creature = nn(builder_hammer(24, 2).to_image(), 3)
            img.paste(creature, (150, 168), creature)
            star = nn(star_image(1), 3)
            img.paste(star, (210, 200), star)
            draw.text((108, 214), "नमस्ते", font=font(FONT_HI_B, 22), fill=INK)
        draw.text((28, 412), title, font=font(FONT_BOLD, 26), fill=INK)
        draw.text((28, 450), body, font=font(FONT_REG, 15), fill=(74, 64, 54, 255))
        # pager dots
        for i in range(3):
            cx = 168 + i * 16
            fill = (107, 74, 42, 255) if i == idx else (205, 191, 174, 255)
            draw.ellipse((cx, 492, cx + 8, 500), fill=fill)
        path = ILLUS / f"onboarding_{idx + 1}.png"
        save_png(img, path)
        save_png(img, ANDROID / "drawable-nodpi" / f"sloth_onboarding_{idx + 1}.png")
        pages.append(img)

    strip = Image.new("RGBA", (360 * 3 + 32, 520), PAPER)
    for i, page in enumerate(pages):
        strip.paste(page, (i * 360 + 8, 0))
    save_png(strip, ILLUS / "onboarding_strip.png")


def build_design_sheet(catalog) -> None:
    img = Image.new("RGBA", (1480, 1300), PAPER)
    draw = ImageDraw.Draw(img)
    draw.text((40, 28), "Sloth  ·  Vani", font=font(FONT_BOLD, 40), fill=INK)
    draw.text((40, 80), "One character, two working forms. Limited workshop palette. Pixel charm, adult UI.", font=font(FONT_REG, 18), fill=(74, 64, 54, 255))

    swatches = [
        ("Ink", PALETTE["K"]),
        ("Bark", PALETTE["D"]),
        ("Fur", PALETTE["F"]),
        ("Light", PALETTE["L"]),
        ("Cream", PALETTE["C"]),
        ("Mask", PALETTE["M"]),
        ("Honey", PALETTE["H"]),
        ("Ember", PALETTE["R"]),
        ("Star", PALETTE["S"]),
        ("Teal", PALETTE["T"]),
        ("Error", PALETTE["A"]),
    ]
    x = 40
    for name, col in swatches:
        draw.rounded_rectangle((x, 124, x + 72, 176), radius=10, fill=col)
        draw.text((x, 182), name, font=font(FONT_REG, 12), fill=INK)
        draw.text((x, 198), hex_of(col), font=font(FONT_REG, 11), fill=(74, 64, 54, 255))
        x += 84

    draw.text((40, 236), "Bubble form  ·  32 px", font=font(FONT_MED, 20), fill=INK)
    labels = [
        ("Idle", catalog["bubble_idle"][0]),
        ("Listen", catalog["bubble_listen_l2"][1]),
        ("Process", catalog["bubble_process"][2]),
        ("Success", catalog["bubble_success"][0]),
        ("No mic", catalog["bubble_error"][0]),
    ]
    x = 40
    for name, im in labels:
        big = nn(im, 6)
        img.paste(big, (x, 270), big)
        draw.text((x, 270 + big.height + 8), name, font=font(FONT_REG, 14), fill=INK)
        x += big.width + 36

    draw.text((40, 520), "Builder form  ·  16 / 24 / 32 px", font=font(FONT_MED, 20), fill=INK)
    y = 560
    for size, scale in ((16, 8), (24, 6), (32, 5)):
        x = 40
        draw.text((x, y), f"{size} px", font=font(FONT_MED, 16), fill=INK)
        x = 110
        for key, label in (
            (f"builder_idle_{size}", "idle"),
            (f"builder_hammer_{size}", "hammer"),
            (f"builder_drill_{size}", "drill"),
            (f"builder_weld_{size}", "weld"),
        ):
            big = nn(catalog[key][2 if "hammer" in key or "weld" in key else 1], scale)
            img.paste(big, (x, y), big)
            draw.text((x, y + big.height + 6), label, font=font(FONT_REG, 12), fill=INK)
            x += max(big.width, 80) + 28
        y += size * scale + 36

    draw.text((40, y + 8), "Star trail fade", font=font(FONT_MED, 20), fill=INK)
    x = 40
    for im in catalog["star_trail"]:
        big = nn(im, 8)
        img.paste(big, (x, y + 44), big)
        x += big.width + 12

    draw.text((520, y + 20), "Family marks: eye-mask, cream muzzle, honey claws, taupe fur.", font=font(FONT_REG, 16), fill=(74, 64, 54, 255))
    draw.text((520, y + 50), "Bubble is Vani at rest. Builder is Vani at the cursor.", font=font(FONT_REG, 16), fill=(74, 64, 54, 255))
    draw.text((520, y + 80), "Scale only in integer steps. Never bilinear-filter the sprites.", font=font(FONT_REG, 16), fill=(74, 64, 54, 255))
    save_png(img, SHEETS / "character_design_sheet.png")


def build_contact_sheet(catalog) -> None:
    rows = [
        ("bubble_idle", catalog["bubble_idle"]),
        ("listen l0", catalog["bubble_listen_l0"]),
        ("listen l1", catalog["bubble_listen_l1"]),
        ("listen l2", catalog["bubble_listen_l2"]),
        ("process", catalog["bubble_process"]),
        ("success", catalog["bubble_success"]),
        ("error", catalog["bubble_error"]),
        ("idle 24", catalog["builder_idle_24"]),
        ("hammer 24", catalog["builder_hammer_24"]),
        ("drill 24", catalog["builder_drill_24"]),
        ("weld 24", catalog["builder_weld_24"]),
        ("hammer 16", catalog["builder_hammer_16"]),
        ("weld 32", catalog["builder_weld_32"]),
        ("stars", catalog["star_trail"]),
    ]
    scale = 4
    label_w = 120
    row_h = 32 * scale + 16
    width = label_w + 6 * 32 * scale + 40
    height = 48 + len(rows) * row_h
    img = Image.new("RGBA", (width, height), PAPER)
    draw = ImageDraw.Draw(img)
    draw.text((20, 12), "Sloth sprite contact sheet", font=font(FONT_MED, 22), fill=INK)
    y = 48
    for name, frames in rows:
        draw.text((16, y + 20), name, font=font(FONT_REG, 14), fill=INK)
        x = label_w
        for fr in frames:
            big = nn(fr, scale)
            img.paste(big, (x, y), big)
            x += 32 * scale + 8
        y += row_h
    save_png(img, SHEETS / "contact_sheet.png")


def build_preview(catalog) -> None:
    """Creature builds नमस्ते with a fading star trail."""
    word = "नमस्ते"
    W, H = 480, 270
    frames = []
    letters_shown = 0
    trail = []  # list of [x, y, age]
    creature_x = 70
    tools = ["hammer", "drill", "weld"]

    def canvas_base():
        im = Image.new("RGBA", (W, H), (22, 19, 16, 255))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((24, 24, W - 24, H - 24), radius=24, fill=(32, 28, 24, 255))
        d.rounded_rectangle((40, 168, W - 40, 236), radius=16, fill=(58, 50, 42, 255))
        for i in range(10):
            x = 56 + i * 38
            d.rounded_rectangle((x, 184, x + 28, 216), radius=6, fill=(42, 36, 30, 255))
        d.text((40, 40), "Sloth", font=font(FONT_MED, 18), fill=(224, 181, 122, 255))
        return im, d

    # bubble appear + listen
    for i in range(10):
        im, d = canvas_base()
        bubble = nn(catalog["bubble_idle"][i % 6], 3)
        im.paste(bubble, (192, 56), bubble)
        frames.append(im)
    for i in range(12):
        im, d = canvas_base()
        level = 0 if i < 4 else (1 if i < 8 else 2)
        bubble = nn(catalog[f"bubble_listen_l{level}"][i % 4], 3)
        im.paste(bubble, (192, 56), bubble)
        frames.append(im)

    # build word
    hi = font(FONT_HI_B, 36)
    for step in range(len(word) * 6 + 10):
        im, d = canvas_base()
        shown = word[: min(len(word), step // 6)]
        d.text((56, 96), shown, font=hi, fill=(244, 239, 230, 255))
        caret_x = 56 + int(d.textlength(shown, font=hi)) + 6
        d.rectangle((caret_x, 100, caret_x + 3, 140), fill=(224, 181, 122, 255))
        tool = tools[(step // 6) % 3]
        local = step % 6
        if tool == "hammer":
            spr = catalog["builder_hammer_24"][local % 4]
        elif tool == "drill":
            spr = catalog["builder_drill_24"][local % 4]
        else:
            spr = catalog["builder_weld_24"][local % 6]
        creature = nn(spr, 3)
        cx = min(caret_x + 8, W - 130)
        im.paste(creature, (cx, 86), creature)
        if step % 6 == 2:
            trail.append([caret_x + 4, 118, 0])
        alive = []
        for t in trail:
            age = t[2]
            if age < 6:
                star = nn(catalog["star_trail"][age], 4)
                im.paste(star, (t[0] - age * 3, t[1] - age * 4), star)
                t[2] += 1
                alive.append(t)
        trail = alive
        frames.append(im)

    # success
    for i in range(8):
        im, d = canvas_base()
        d.text((56, 96), word, font=hi, fill=(244, 239, 230, 255))
        bubble = nn(catalog["bubble_success"][i % 4], 3)
        im.paste(bubble, (280, 48), bubble)
        frames.append(im)

    gif_path = PREVIEWS / "vani_builds_namaste.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        optimize=True,
    )

    tmp = PREVIEWS / "_frames"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    for i, fr in enumerate(frames):
        fr.convert("RGB").save(tmp / f"f{i:03d}.png")
    mp4 = PREVIEWS / "vani_builds_namaste.mp4"
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            "12",
            "-i",
            str(tmp / "f%03d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            str(mp4),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.rmtree(tmp)
    save_png(frames[min(52, len(frames) - 1)], PREVIEWS / "preview_still.png")
    save_png(Image.open(SHEETS / "character_design_sheet.png"), PREVIEWS / "character_design_sheet.png")
    save_png(Image.open(SHEETS / "contact_sheet.png"), PREVIEWS / "contact_sheet.png")


def write_docs() -> None:
    light = TOKENS["light"]
    dark = TOKENS["dark"]
    pairs = [
        ("light onSurface / surface", light["onSurface"], light["surface"]),
        ("light onPrimary / primary", light["onPrimary"], light["primary"]),
        ("light onSecondary / secondary", light["onSecondary"], light["secondary"]),
        ("dark onSurface / surface", dark["onSurface"], dark["surface"]),
        ("dark onPrimary / primary", dark["onPrimary"], dark["primary"]),
        ("dark onSecondary / secondary", dark["onSecondary"], dark["secondary"]),
    ]
    contrast_lines = []
    for name, fg, bg in pairs:
        ratio = contrast(parse_hex(fg), parse_hex(bg))
        contrast_lines.append(f"- {name}: {ratio:.2f}:1")

    tokens = {
        "color": TOKENS,
        "type": {
            "displayLarge": {"sizeSp": 57, "lineHeightSp": 64, "weight": 400},
            "headlineMedium": {"sizeSp": 28, "lineHeightSp": 36, "weight": 500},
            "titleLarge": {"sizeSp": 22, "lineHeightSp": 28, "weight": 500},
            "titleMedium": {"sizeSp": 16, "lineHeightSp": 24, "weight": 500},
            "bodyLarge": {"sizeSp": 16, "lineHeightSp": 24, "weight": 400},
            "bodyMedium": {"sizeSp": 14, "lineHeightSp": 20, "weight": 400},
            "labelLarge": {"sizeSp": 14, "lineHeightSp": 20, "weight": 500},
            "labelSmall": {"sizeSp": 11, "lineHeightSp": 16, "weight": 500},
        },
        "spaceDp": [4, 8, 12, 16, 24, 32, 40, 48],
        "radiusDp": {"xs": 8, "sm": 12, "md": 16, "lg": 24, "xl": 28, "bubble": 32},
        "motion": {
            "bubbleAppear": {"durationMs": 220, "easing": "emphasizedDecelerate", "curve": [0.05, 0.7, 0.1, 1.0]},
            "bubbleExpand": {"durationMs": 280, "easing": "emphasizedDecelerate", "curve": [0.05, 0.7, 0.1, 1.0]},
            "bubbleDismiss": {"durationMs": 180, "easing": "emphasizedAccelerate", "curve": [0.3, 0.0, 0.8, 0.15]},
            "creatureMove": {"durationMs": 90, "easing": "linear", "note": "step in whole pixels"},
            "toolFrame": {"durationMs": 80, "easing": "steps"},
            "starFade": {"durationMs": 80, "frames": 6},
        },
    }
    (OUT / "tokens.json").write_text(json.dumps(tokens, indent=2) + "\n", encoding="utf-8")

    guide = f"""# Sloth design system

Refined Material 3 theme for a voice-dictation keyboard companion. Warm paper and bark, not candy colours. Pixel sprites stay nearest-neighbour; chrome stays smooth.

## Character

**Vani** is one sloth in two forms:

- **Bubble** — 32 px face that floats above the keyboard. Tap to dictate.
- **Builder** — 16 / 24 / 32 px worker at the caret, with hammer, drill, and welder.

Shared marks: taupe fur, dark eye-mask, cream muzzle, honey claws.

## Colour

Light and dark roles live in `android/res/values/colors.xml` and `values-night/colors.xml`. Character colours are `sloth_fur`, `sloth_cream`, `sloth_star`, `sloth_ember`, `sloth_ink`.

Contrast checks:

{chr(10).join(contrast_lines)}

All listed pairs meet WCAG AA for body text (4.5:1) or better.

## Type

Use the platform sans (Roboto / Noto). Support every Indian script with Noto fallbacks.

| Role | Size | Line | Weight |
| --- | ---: | ---: | ---: |
| displayLarge | 57 | 64 | 400 |
| headlineMedium | 28 | 36 | 500 |
| titleLarge | 22 | 28 | 500 |
| titleMedium | 16 | 24 | 500 |
| bodyLarge | 16 | 24 | 400 |
| bodyMedium | 14 | 20 | 400 |
| labelLarge | 14 | 20 | 500 |
| labelSmall | 11 | 16 | 500 |

## Space and shape

4 / 8 / 12 / 16 / 24 / 32 / 40 / 48 dp. Corners 8 / 12 / 16 / 24 / 28 dp. Bubble radius 32 dp. Minimum touch target 48 dp.

## Motion

| Event | Duration | Easing |
| --- | ---: | --- |
| Bubble appear | 220 ms | emphasized decelerate `(0.05, 0.7, 0.1, 1)` |
| Bubble expand | 280 ms | emphasized decelerate |
| Bubble dismiss | 180 ms | emphasized accelerate `(0.3, 0, 0.8, 0.15)` |
| Creature step | 90 ms | linear, whole-pixel |
| Tool frame | 80 ms | stepped |
| Star fade | 80 ms × 6 | stepped alpha |

Keep motion short on low-end phones. Prefer translation and alpha. Do not animate sprite filtering.

## Android wiring

Copy `design/android/res` or `mobile/android/sloth-res` into the app module. `Theme.Sloth` expects Material 3 (`Theme.Material3.DayNight.NoActionBar`). Apply the theme, then play `sloth_anim_*` drawables or slice `sloth_*.png` sheets using `res/raw/sloth_frames.json`.
"""
    (OUT / "DESIGN_SYSTEM.md").write_text(guide, encoding="utf-8")

    readme = """# Sloth visual identity

Programmatic pixel art and Material 3 tokens for the Sloth dictation app.

## Rebuild

```bash
python3 design/generate_assets.py
```

Requires Python 3, Pillow, and ffmpeg (for the MP4 preview).

## Layout

- `src/` — pixel canvas and Vani drawing code
- `sprites/` — per-frame PNGs at 1×–4×
- `sheets/` — sprite sheets, design sheet, contact sheet
- `icons/` — adaptive layers and legacy launcher icons
- `illustrations/` — widget previews and onboarding
- `previews/` — GIF/MP4 of Vani building नमस्ते
- `android/res/` — drop-in Android resources (`raw/sloth_frames.json` holds timings)
- `frames.json` / `frames.xml` — timings and sheet layout
- `tokens.json` / `DESIGN_SYSTEM.md` — theme tokens

Android-ready copies also live in `mobile/android/sloth-res/`.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")


def copy_android_pack() -> None:
    if APP_RES.exists():
        shutil.rmtree(APP_RES)
    shutil.copytree(ANDROID, APP_RES)


def size_report() -> None:
    total = 0
    rows = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".png", ".gif", ".mp4", ".json", ".xml", ".md"}:
            n = path.stat().st_size
            total += n
            rows.append((n, str(path.relative_to(OUT))))
    report = ["# Asset size report", "", f"Total under design/: {total / 1024:.1f} KiB", ""]
    for n, name in sorted(rows, reverse=True)[:25]:
        report.append(f"- {n / 1024:.1f} KiB  `{name}`")
    (OUT / "SIZE.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"design assets: {total / 1024:.1f} KiB")


def main() -> None:
    if SPRITES.exists():
        shutil.rmtree(SPRITES)
    if SHEETS.exists():
        shutil.rmtree(SHEETS)
    if ANDROID.exists():
        shutil.rmtree(ANDROID)
    ensure_dirs()
    ANIMATIONS.clear()
    catalog = build_sprites()
    write_android_values()
    write_manifests()
    build_icons()
    build_widget()
    build_onboarding()
    build_design_sheet(catalog)
    build_contact_sheet(catalog)
    build_preview(catalog)
    write_docs()
    copy_android_pack()
    size_report()
    print("generated", len(ANIMATIONS), "animations")


if __name__ == "__main__":
    main()
