#!/usr/bin/env python3
"""Create a sloth-langpack v1 directory from a TinyASR .tzf/.tzf.gz or tinylid.bin.

Does not convert IndicConformer / ONNX / Cactus weights into TZF. Those need a
separate backend. This tool only wraps already-exported TinyASR runtime files
with a checksummed manifest so the engine can list and validate them.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import struct
import sys


def sha256_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def read_str(f) -> str:
    n = struct.unpack("<H", f.read(2))[0]
    return f.read(n).decode("utf-8", "replace")


def probe_tzf(path: str) -> dict:
    with open(path, "rb") as f:
        magic = f.read(4)
        if len(magic) != 4 or magic[:3] != b"TZF" or magic[3] not in b"1234567":
            raise SystemExit(f"{path}: not a TZF1-TZF7 file")
        ver = magic[3] - 48
        n_cfg = struct.unpack("<I", f.read(4))[0]
        cfg = {}
        for _ in range(n_cfg):
            k = read_str(f)
            cfg[k] = struct.unpack("<i", f.read(4))[0]
        txt = {}
        if ver >= 3:
            n_txt = struct.unpack("<I", f.read(4))[0]
            for _ in range(n_txt):
                key = read_str(f)
                txt[key] = read_str(f)
        arch = txt.get("arch") or ("zapformer" if cfg.get("arch") == 1 else "zipformer")
        langs = []
        i = 0
        while f"lang.{i}" in txt:
            langs.append(txt[f"lang.{i}"])
            i += 1
        return {"tzf_version": ver, "arch": arch, "langs": langs, "n_langs": cfg.get("n_langs", len(langs))}


def decompress_if_needed(src: str, dst: str) -> None:
    if src.endswith(".gz"):
        with gzip.open(src, "rb") as inn, open(dst, "wb") as out:
            shutil.copyfileobj(inn, out)
    elif os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy2(src, dst)


SCRIPT_HINTS = {
    "hi": "Deva", "hi-Deva": "Deva", "mr": "Deva", "mr-Deva": "Deva",
    "ur": "Arab", "bn": "Beng", "as": "Beng", "gu": "Gujr", "pa": "Guru",
    "or": "Orya", "ta": "Taml", "te": "Telu", "kn": "Knda", "ml": "Mlym",
    "ne": "Deva", "sa": "Deva", "brx": "Deva", "doi": "Deva", "mai": "Deva",
    "kok": "Deva", "mni": "Beng", "sat": "Olck", "sd": "Arab", "ks": "Arab",
    "si": "Sinh", "en": "Latn",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Path to .tzf, .tzf.gz, or tinylid.bin")
    ap.add_argument("--out", required=True, help="Output pack directory")
    ap.add_argument("--id", help="Pack id (default: derived from filename)")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--license", default="Apache-2.0")
    ap.add_argument("--source", default="https://huggingface.co/TelegramMessenger/TinyASR")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    base = os.path.basename(args.src)
    pack_id = args.id or base.replace(".tzf.gz", "").replace(".tzf", "").replace(".bin.gz", "").replace(".bin", "")

    if "tinylid" in base or base.endswith(".bin") or base.endswith(".bin.gz"):
        payload = "tinylid.bin"
        decompress_if_needed(args.src, os.path.join(args.out, payload))
        digest, size = sha256_file(os.path.join(args.out, payload))
        manifest = {
            "format": "sloth-langpack",
            "format_version": 1,
            "id": pack_id if pack_id != "tinylid" else "tinyasr-tinylid",
            "version": args.version,
            "license": args.license,
            "kind": "lid",
            "backend": "tinylid",
            "source": args.source,
            "languages": [],
            "files": [{"role": "lid", "path": payload, "sha256": digest, "size": size}],
        }
    else:
        payload = pack_id + ".tzf"
        decompress_if_needed(args.src, os.path.join(args.out, payload))
        info = probe_tzf(os.path.join(args.out, payload))
        digest, size = sha256_file(os.path.join(args.out, payload))
        backend = "tinyvoice-zipformer" if info["arch"] == "zipformer" else "tinyasr-zapformer"
        languages = []
        for code in info["langs"]:
            languages.append({
                "code": code,
                "script": SCRIPT_HINTS.get(code, ""),
                "output": "native" if code.endswith("-Deva") else "mixed-or-native",
            })
        manifest = {
            "format": "sloth-langpack",
            "format_version": 1,
            "id": pack_id,
            "version": args.version,
            "license": args.license,
            "kind": "asr",
            "backend": backend,
            "arch": info["arch"],
            "tzf_version": info["tzf_version"],
            "source": args.source,
            "languages": languages,
            "files": [{"role": "asr", "path": payload, "sha256": digest, "size": size}],
        }

    man_path = os.path.join(args.out, "pack.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(man_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
