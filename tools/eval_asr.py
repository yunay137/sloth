#!/usr/bin/env python3
"""Tiny WER helper for FLEURS-style TSV + tinyvoice transcripts."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def wer(ref: str, hyp: str) -> float:
    r = normalize(ref).split()
    h = normalize(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = prev if rw == hw else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1] / len(r)


def load_refs(tsv: str) -> dict[str, str]:
    refs = {}
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                refs[parts[1]] = parts[3] or parts[2]
    return refs


def transcribe(cli: str, model: str, lang: str, wav: str, beam: int) -> str:
    cmd = [cli, "--model", model, "--lang", lang, "--audio", wav, "--beam", str(beam), "--threads", "2"]
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    return out.decode("utf-8", "replace").strip()


def latin_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    latin = sum(1 for c in letters if "LATIN" in unicodedata.name(c, ""))
    return latin / len(letters)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="./tinyvoice")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--dir", required=True, help="Directory of wavs plus test.tsv")
    ap.add_argument("--beam", type=int, default=1)
    args = ap.parse_args()
    refs = load_refs(os.path.join(args.dir, "test.tsv"))
    wavs = sorted(w for w in os.listdir(args.dir) if w.endswith(".wav"))
    wers = []
    for wav in wavs:
        path = os.path.join(args.dir, wav)
        hyp = transcribe(args.cli, args.model, args.lang, path, args.beam)
        ref = refs.get(wav, "")
        w = wer(ref, hyp)
        wers.append(w)
        print(f"{wav}\tWER={w:.3f}\tlatin={latin_ratio(hyp):.2f}\tHYP={hyp}\tREF={ref}")
    if wers:
        print(f"MEAN_WER={sum(wers)/len(wers):.3f} n={len(wers)} lang={args.lang} beam={args.beam}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
