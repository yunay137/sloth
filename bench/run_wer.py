#!/usr/bin/env python3
"""Per-language WER/CER benchmark for the tinyvoice CLI.

Examples:
  python3 bench/run_wer.py --mode ci
  python3 bench/run_wer.py --mode nightly --limit 50
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import normalize_text

LANGS = ["as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te", "ur", "en"]
FLEURS = {
    "as": "as_in", "bn": "bn_in", "gu": "gu_in", "hi": "hi_in", "kn": "kn_in",
    "ml": "ml_in", "mr": "mr_in", "or": "or_in", "pa": "pa_in", "ta": "ta_in",
    "te": "te_in", "ur": "ur_pk", "en": "en_us",
}
MODEL_FOR = {
    "as": "gu-bn-pa-si-or-as.tzf",
    "bn": "bn.tzf",
    "gu": "gu-bn-pa-si-or-as.tzf",
    "hi": "hi-mr-ur.tzf",
    "kn": "ta-te-kn-ml.tzf",
    "ml": "ta-te-kn-ml.tzf",
    "mr": "hi-mr-ur.tzf",
    "or": "gu-bn-pa-si-or-as.tzf",
    "pa": "gu-bn-pa-si-or-as.tzf",
    "ta": "ta-te-kn-ml.tzf",
    "te": "ta-te-kn-ml.tzf",
    "ur": "hi-mr-ur.tzf",
    "en": "en-es-it-pt.tzf",
}
DECODE_LANG = {
    "hi": "hi-Deva",
    "mr": "mr-Deva",
}


def load_fleurs(root: Path, lang: str, limit: int) -> list[dict]:
    loc = FLEURS[lang]
    tsv = root / "fleurs" / loc / "test.tsv"
    audio = root / "fleurs" / loc / "audio" / "test"
    rows = []
    if not tsv.exists():
        return rows
    seen = set()
    with tsv.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            wav = audio / parts[1]
            if not wav.exists() or parts[1] in seen:
                continue
            seen.add(parts[1])
            rows.append({"id": parts[1], "wav": str(wav), "ref": parts[2]})
            if limit and len(rows) >= limit:
                break
    return rows


def run_cli(cli: str, model: str, lang: str, wav: str, stream: bool, beam: int, threads: int) -> tuple[str, dict]:
    cmd = [cli, "--model", model, "--lang", lang, "--audio", wav,
           "--beam", str(beam), "--threads", str(threads), "--bench"]
    if stream:
        cmd.append("--stream")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    hyp = (p.stdout or "").strip()
    meta = {"ok": p.returncode == 0, "wall_s": wall, "stderr": p.stderr}
    m = re.search(r"infer=([0-9.]+)ms", p.stderr or "")
    if m:
        meta["infer_ms"] = float(m.group(1))
    m = re.search(r"RTFx=([0-9.]+)x", p.stderr or "")
    if m:
        meta["rtfx"] = float(m.group(1))
    m = re.search(r"peak_rss=([0-9.]+)MB", p.stderr or "")
    if m:
        meta["rss_mb"] = float(m.group(1))
    m = re.search(r"audio=([0-9.]+)s", p.stderr or "")
    if m:
        meta["audio_s"] = float(m.group(1))
    if p.returncode != 0:
        meta["error"] = (p.stderr or p.stdout or "")[-400:]
    return hyp, meta


def score(refs: list[str], hyps: list[str], lang: str) -> dict:
    nrefs = [normalize_text(r, lang) for r in refs]
    nhyps = [normalize_text(h, lang) for h in hyps]
    pairs = [(r, h) for r, h in zip(nrefs, nhyps) if r]
    if not pairs:
        return {"wer": None, "cer": None, "n": 0}
    rs, hs = zip(*pairs)
    wer = jiwer.wer(list(rs), list(hs))
    cer = jiwer.cer(list(rs), list(hs))
    # Bootstrap 95% interval over utterances, fixed seed for reproducibility.
    rng = random.Random(0)
    boots = []
    idx = list(range(len(pairs)))
    for _ in range(200):
        sample = [pairs[rng.choice(idx)] for _ in idx]
        br, bh = zip(*sample)
        boots.append(jiwer.wer(list(br), list(bh)))
    boots.sort()
    lo = boots[int(0.025 * (len(boots) - 1))]
    hi = boots[int(0.975 * (len(boots) - 1))]
    return {"wer": wer, "cer": cer, "n": len(pairs), "wer_ci95": [lo, hi]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="./tinyvoice")
    ap.add_argument("--models", default="./models")
    ap.add_argument("--data", default=os.environ.get("SLOTH_EVAL_DIR", "/tmp/sloth-eval"))
    ap.add_argument("--mode", choices=["ci", "nightly", "full"], default="ci")
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="bench/results.json")
    args = ap.parse_args()

    if args.mode == "ci":
        limit = args.limit or 4
        modes = ["stream", "full"]
    elif args.mode == "nightly":
        limit = args.limit or 40
        modes = ["stream", "full"]
    else:
        limit = args.limit or 0
        modes = ["stream", "full"]
    if args.stream and not args.full:
        modes = ["stream"]
    if args.full and not args.stream:
        modes = ["full"]

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    report = {"mode": args.mode, "beam": args.beam, "threads": args.threads, "langs": {}}
    data = Path(args.data)
    models = Path(args.models)

    for lang in langs:
        model = models / MODEL_FOR[lang]
        decode_lang = DECODE_LANG.get(lang, lang)
        items = load_fleurs(data, lang, limit)
        report["langs"][lang] = {"n": len(items), "model": model.name}
        if not items:
            report["langs"][lang]["error"] = "no eval audio"
            print(f"{lang}: no eval audio")
            continue
        if not model.exists():
            report["langs"][lang]["error"] = f"missing model {model}"
            print(f"{lang}: missing model {model}")
            continue
        for mode in modes:
            refs, hyps = [], []
            infer_ms = audio_s = rss = 0.0
            n_ok = 0
            jobs = []
            if args.workers > 1:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futs = {
                        pool.submit(run_cli, args.cli, str(model), decode_lang, it["wav"],
                                    mode == "stream", args.beam, args.threads): it
                        for it in items
                    }
                    got = {}
                    for fut in as_completed(futs):
                        got[futs[fut]["id"]] = fut.result()
                for it in items:
                    hyp, meta = got[it["id"]]
                    jobs.append((it, hyp, meta))
            else:
                for it in items:
                    hyp, meta = run_cli(args.cli, str(model), decode_lang, it["wav"],
                                        stream=(mode == "stream"), beam=args.beam, threads=args.threads)
                    jobs.append((it, hyp, meta))
            for it, hyp, meta in jobs:
                refs.append(it["ref"])
                hyps.append(hyp if meta["ok"] else "")
                if meta.get("infer_ms") is not None:
                    infer_ms += meta["infer_ms"]
                    audio_s += meta.get("audio_s") or 0.0
                    rss = max(rss, meta.get("rss_mb") or 0.0)
                    n_ok += 1
            sc = score(refs, hyps, lang)
            rtfx = (audio_s / (infer_ms / 1000.0)) if infer_ms > 0 else None
            report["langs"][lang][mode] = {
                **sc,
                "infer_ms": infer_ms,
                "audio_s": audio_s,
                "rtfx": rtfx,
                "peak_rss_mb": rss,
                "n_ok": n_ok,
            }
            wer = sc["wer"]
            cer = sc["cer"]
            print(f"{lang:3} {mode:6} n={sc['n']:3} WER={wer*100 if wer is not None else float('nan'):5.1f}% "
                  f"CER={cer*100 if cer is not None else float('nan'):5.1f}% "
                  f"RTFx={rtfx or 0:5.1f} RSS={rss:5.1f}MB")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
