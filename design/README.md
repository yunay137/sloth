# Sloth visual identity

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
