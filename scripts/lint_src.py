#!/usr/bin/env python3
"""Fail CI on unsafe realloc assignments and platform APIs in src/."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# Direct realloc() is only allowed inside the tv_realloc helper.
REALLOC_CALL = re.compile(r"\brealloc\s*\(")
UNSAFE_ASSIGN = re.compile(
    r"(?P<lhs>\b[A-Za-z_][A-Za-z0-9_]*(?:\s*(?:->|\.)\s*[A-Za-z_][A-Za-z0-9_]*)*)"
    r"\s*=\s*(?:\([^)]*\)\s*)?(?:tv_)?realloc\s*\(\s*(?P=lhs)\b"
)

PLATFORM_PATTERNS = [
    (re.compile(r'#\s*include\s*[<"]jni\.h[>"]'), "JNI header"),
    (re.compile(r'#\s*include\s*[<"]android/'), "Android NDK header"),
    (re.compile(r'#\s*include\s*[<"]UIKit/'), "iOS UIKit header"),
    (re.compile(r'#\s*include\s*[<"]AVFoundation/'), "iOS AVFoundation header"),
    (re.compile(r'#\s*include\s*[<"]Foundation/'), "Apple Foundation header"),
    # windows.h is allowed: MinGW builds probe CPU count through GetSystemInfo.
    (re.compile(r"\bJNIEnv\b"), "JNIEnv"),
    (re.compile(r"\bJava_"), "JNI symbol"),
    (re.compile(r"\b__android_log"), "Android log API"),
]


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*?$", "", text, flags=re.M)
    return text


def check_file(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    text = strip_comments(raw)
    errors: list[str] = []
    rel = path.relative_to(ROOT).as_posix()

    for i, line in enumerate(text.splitlines(), 1):
        if path.name != "tv_internal.h" and REALLOC_CALL.search(line):
            errors.append(f"{rel}:{i}: direct realloc() is banned; use tv_realloc()")
        if UNSAFE_ASSIGN.search(line):
            errors.append(f"{rel}:{i}: unsafe realloc assignment; keep the old pointer until success")
        for pat, label in PLATFORM_PATTERNS:
            if pat.search(line):
                errors.append(f"{rel}:{i}: platform dependency in src/: {label}")
    return errors


def main() -> int:
    files = sorted(SRC.glob("*.c")) + sorted(SRC.glob("*.h"))
    if not files:
        print("lint_src.py: no sources under src/", file=sys.stderr)
        return 1
    errors: list[str] = []
    for path in files:
        errors.extend(check_file(path))
    if errors:
        print("src lint failed:", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1
    print(f"src lint passed ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
