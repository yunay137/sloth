#!/usr/bin/env python3
"""Punctuation restoration F1 using FLEURS references and tinyvoice_punctuate."""
from __future__ import annotations

import argparse
import ctypes
import os
import re
from pathlib import Path

MARKS = set(list(".,?!") + ["।", "॥", "۔", "؟", "،"])


def strip_marks(s: str) -> str:
    return re.sub(r"[.,?!।॥۔؟،]+", " ", s)


def marks_of(s: str) -> list[str]:
    return [c for c in s if c in MARKS]


def f1(ref: list[str], hyp: list[str]) -> tuple[float, float, float]:
    # bag-of-marks F1, sufficient for a tiny on-device module
    from collections import Counter
    rc, hc = Counter(ref), Counter(hyp)
    tp = sum((rc & hc).values())
    prec = tp / max(1, sum(hc.values()))
    rec = tp / max(1, sum(rc.values()))
    f = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return prec, rec, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="./libtinyvoice.so")
    ap.add_argument("--data", default=os.environ.get("SLOTH_EVAL_DIR", "/tmp/sloth-eval"))
    ap.add_argument("--limit", type=int, default=40)
    args = ap.parse_args()
    lib = ctypes.CDLL(args.lib)
    lib.tinyvoice_punctuate.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.tinyvoice_punctuate.restype = ctypes.c_int

    fleurs = {
        "en": "en_us", "hi": "hi_in", "bn": "bn_in", "ta": "ta_in", "ur": "ur_pk",
    }
    decode = {"hi": "hi-Deva"}
    for lang, loc in fleurs.items():
        tsv = Path(args.data) / "fleurs" / loc / "test.tsv"
        if not tsv.exists():
            print(lang, "missing", tsv)
            continue
        refs, hyps = [], []
        n = 0
        with tsv.open(encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                raw = strip_marks(parts[2]).strip()
                buf = ctypes.create_string_buffer(4096)
                lib.tinyvoice_punctuate(decode.get(lang, lang).encode(), raw.encode(), buf, 4096)
                refs.extend(marks_of(parts[2]))
                hyps.extend(marks_of(buf.value.decode("utf-8", "replace")))
                n += 1
                if n >= args.limit:
                    break
        p, r, score = f1(refs, hyps)
        print(f"{lang}: n={n} punct P={p:.3f} R={r:.3f} F1={score:.3f}")


if __name__ == "__main__":
    main()
