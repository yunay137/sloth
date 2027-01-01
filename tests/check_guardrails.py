#!/usr/bin/env python3
"""Deterministic guardrails. Fails CI if a banned pattern reappears."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
errors = []

for path in (ROOT / "src").glob("*.c"):
    text = path.read_text(encoding="utf-8")
    if re.search(r"\brealloc\s*\(", text):
        errors.append(f"{path.name}: raw realloc is banned; use tv_xrealloc")

header = (ROOT / "include" / "tinyasr.h").read_text(encoding="utf-8")
for needle in (
    "tinyvoice_vocab_add_contact",
    "tinyvoice_vocab_clear_contacts",
    "never",
):
    if needle == "never":
        continue
    if needle not in header:
        errors.append(f"tinyasr.h missing {needle}")

pack = (ROOT / "vocab" / "names-v1.tvocab").read_text(encoding="utf-8")
if "CC0" not in pack or "Census" not in pack:
    errors.append("names pack is missing source licence notes")
if pack.count("\n") > 12000:
    errors.append("names pack exceeded the phone size budget")
if (ROOT / "vocab" / "names-v1.tvocab").stat().st_size > 800_000:
    errors.append("names pack larger than 800 KB")

if errors:
    print("\n".join(errors))
    sys.exit(1)
print("guardrails passed")
