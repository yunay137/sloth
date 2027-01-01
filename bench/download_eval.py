#!/usr/bin/env python3
"""Download public FLEURS test splits used by the Sloth WER benchmark.

FLEURS is CC-BY-4.0. Kathbath and IndicVoices are gated on Hugging Face; the
harness can score a local manifest if those corpora are already present.
"""
from __future__ import annotations

import argparse
import os
import tarfile
import urllib.request

FLEURS = {
    "as": "as_in", "bn": "bn_in", "gu": "gu_in", "hi": "hi_in", "kn": "kn_in",
    "ml": "ml_in", "mr": "mr_in", "or": "or_in", "pa": "pa_in", "ta": "ta_in",
    "te": "te_in", "ur": "ur_pk", "en": "en_us",
}


def fetch(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    print("GET", url)
    urllib.request.urlretrieve(url, dest)


def download_fleurs(root: str, langs: list[str]) -> None:
    for lang in langs:
        loc = FLEURS[lang]
        base = os.path.join(root, "fleurs", loc)
        os.makedirs(base, exist_ok=True)
        fetch(
            f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{loc}/test.tsv",
            os.path.join(base, "test.tsv"),
        )
        tgz = os.path.join(base, "test.tar.gz")
        audio_dir = os.path.join(base, "audio", "test")
        if not os.path.isdir(audio_dir):
            fetch(
                f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{loc}/audio/test.tar.gz",
                tgz,
            )
            os.makedirs(os.path.join(base, "audio"), exist_ok=True)
            with tarfile.open(tgz, "r:gz") as tf:
                tf.extractall(os.path.join(base, "audio"))
        n = len([x for x in os.listdir(audio_dir) if x.endswith(".wav")]) if os.path.isdir(audio_dir) else 0
        print(f"{lang}: {n} wavs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("SLOTH_EVAL_DIR", "/tmp/sloth-eval"))
    ap.add_argument("--langs", default="as,bn,gu,hi,kn,ml,mr,or,pa,ta,te,ur,en")
    args = ap.parse_args()
    download_fleurs(args.root, [x.strip() for x in args.langs.split(",") if x.strip()])


if __name__ == "__main__":
    main()
