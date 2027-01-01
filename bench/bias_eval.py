#!/usr/bin/env python3
"""Biasing / vocabulary evaluation.

Audio is synthetic speech from eSpeak NG (GPL-3.0). The clips are generated
locally for measurement and are not committed. Licence of the generator:
https://github.com/espeak-ng/espeak-ng
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

CASES = [
    ("en", "Please send the file on WhatsApp."),
    ("en", "Open the GitHub repository."),
    ("en", "Pay with PhonePe or order on Zomato and Swiggy."),
    ("en", "Ask Claude, Qwen, Grok, or ChatGPT."),
    ("en", "Gemini, Llama, DeepSeek, and Mistral are model names."),
    ("en", "Deploy Kubernetes and train with PyTorch."),
    ("en", "Call useEffect after the JSON API returns."),
    ("en", "That rizz is delulu, no cap."),
    ("en", "This is sus but the food is bussin, lowkey GOAT, FOMO."),
    ("hi", "व्हाट्सएप पर मैसेज भेजो"),
    ("hi", "फोनपे से पेमेंट करो"),
    ("hi", "जुगाड़ और झकास बहुत बिन्दास है"),
    ("hi", "यार ठीक है टेंशन मत ले"),
    ("en", "Claude wrote the code and Grok reviewed it."),
    ("hi", "ChatGPT और Grok दोनों ट्राय करो"),
]

FALSE_PROMPTS = [
    ("en", "The weather is pleasant this morning."),
    ("en", "Please close the window before you leave."),
    ("hi", "आज मौसम बहुत अच्छा है"),
]

ENTITIES = [
    "WhatsApp", "GitHub", "PhonePe", "Zomato", "Swiggy", "Claude", "Qwen", "Grok",
    "ChatGPT", "Gemini", "Llama", "DeepSeek", "Mistral", "Kubernetes", "PyTorch",
    "useEffect", "JSON", "API", "rizz", "delulu", "no cap", "sus", "bussin",
    "lowkey", "GOAT", "FOMO", "jugaad", "jhakkas", "bindaas",
]


def synth(text: str, lang: str, path: Path) -> None:
    voice = "hi" if lang.startswith("hi") else "en"
    subprocess.check_call(["espeak-ng", "-v", voice, "-s", "140", "-w", str(path), text])


def decode(cli: str, model: str, lang: str, wav: Path, vocab: str | None) -> tuple[str, float]:
    cmd = [cli, "--model", model, "--lang", lang, "--audio", str(wav), "--beam", "1", "--threads", "2"]
    if vocab:
        cmd += ["--vocab", vocab]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    return (p.stdout or "").strip(), time.time() - t0


def recall(text: str, expected: list[str]) -> tuple[int, int]:
    hit = sum(1 for e in expected if e.lower() in text.lower() or e in text)
    return hit, len(expected)


def expected_entities(prompt: str) -> list[str]:
    return [e for e in ENTITIES if e.lower() in prompt.lower() or e in prompt]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="./tinyvoice")
    ap.add_argument("--vocab", default="vocab/apps-tech-v1.tvocab")
    ap.add_argument("--out-dir", default="/tmp/sloth-bias")
    ap.add_argument("--report", default="bench/bias-results.json")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    hit_off = hit_on = tot = 0
    lat_off = lat_on = 0.0
    for i, (lang, prompt) in enumerate(CASES):
        wav = out / f"case_{i:02d}.wav"
        synth(prompt, lang, wav)
        model = "models/en-es-it-pt.tzf" if lang == "en" else "models/hi-mr-ur.tzf"
        dec_lang = "en" if lang == "en" else "hi"
        off, t0 = decode(args.cli, model, dec_lang, wav, None)
        on, t1 = decode(args.cli, model, dec_lang, wav, args.vocab)
        exp = expected_entities(prompt)
        h0, n = recall(off, exp)
        h1, _ = recall(on, exp)
        hit_off += h0
        hit_on += h1
        tot += n
        lat_off += t0
        lat_on += t1
        rows.append({"prompt": prompt, "lang": lang, "expect": exp, "off": off, "on": on,
                     "hit_off": h0, "hit_on": h1})
        print(f"[{lang}] {prompt}\n  off: {off}\n  on:  {on}\n  hits {h0}/{n} -> {h1}/{n}")

    false_off = false_on = 0
    false_n = 0
    for i, (lang, prompt) in enumerate(FALSE_PROMPTS):
        wav = out / f"false_{i:02d}.wav"
        synth(prompt, lang, wav)
        model = "models/en-es-it-pt.tzf" if lang == "en" else "models/hi-mr-ur.tzf"
        dec_lang = "en" if lang == "en" else "hi"
        off, _ = decode(args.cli, model, dec_lang, wav, None)
        on, _ = decode(args.cli, model, dec_lang, wav, args.vocab)
        fo = sum(1 for e in ENTITIES if e.lower() in off.lower())
        fn = sum(1 for e in ENTITIES if e.lower() in on.lower())
        false_off += fo
        false_on += fn
        false_n += 1
        print(f"[false {lang}] off={off!r} on={on!r} triggers {fo}->{fn}")

    report = {
        "generator": "espeak-ng 1.51 (GPL-3.0), synthetic, not committed",
        "n_cases": len(CASES),
        "entity_recall_off": hit_off / tot if tot else None,
        "entity_recall_on": hit_on / tot if tot else None,
        "entity_hits_off": hit_off,
        "entity_hits_on": hit_on,
        "entity_total": tot,
        "false_trigger_off": false_off,
        "false_trigger_on": false_on,
        "false_clips": false_n,
        "latency_s_off": lat_off,
        "latency_s_on": lat_on,
        "rows": rows,
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
