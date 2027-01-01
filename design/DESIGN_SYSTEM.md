# Sloth design system

Refined Material 3 theme for a voice-dictation keyboard companion. Warm paper and bark, not candy colours. Pixel sprites stay nearest-neighbour; chrome stays smooth.

## Character

**Vani** is one sloth in two forms:

- **Bubble** — 32 px face that floats above the keyboard. Tap to dictate.
- **Builder** — 16 / 24 / 32 px worker at the caret, with hammer, drill, and welder.

Shared marks: taupe fur, dark eye-mask, cream muzzle, honey claws.

## Colour

Light and dark roles live in `android/res/values/colors.xml` and `values-night/colors.xml`. Character colours are `sloth_fur`, `sloth_cream`, `sloth_star`, `sloth_ember`, `sloth_ink`.

Contrast checks:

- light onSurface / surface: 15.84:1
- light onPrimary / primary: 7.55:1
- light onSecondary / secondary: 6.10:1
- dark onSurface / surface: 16.16:1
- dark onPrimary / primary: 8.69:1
- dark onSecondary / secondary: 8.98:1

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
