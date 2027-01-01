#!/usr/bin/env python3
"""Name recall with and without the names pack and contact boosting.

Audio is synthetic eSpeak NG speech (GPL-3.0), generated locally and not committed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

CASES = [
    ("en", "Please call Aarav tomorrow.", ["Aarav"]),
    ("en", "Siddharth and Priyanka are waiting.", ["Siddharth", "Priyanka"]),
    ("en", "Lakshmi met Venkatesh at the station.", ["Lakshmi", "Venkatesh"]),
    ("en", "Gurpreet spoke with Mohammed.", ["Gurpreet", "Mohammed"]),
    ("en", "Ask Chatterjee, Reddy, Iyer, and Nair.", ["Chatterjee", "Reddy", "Iyer", "Nair"]),
    ("en", "Wei and Fatima joined Yuki and Hans.", ["Wei", "Fatima", "Yuki", "Hans"]),
    ("en", "Kwame sent the note to Priya Sharma.", ["Kwame", "Priya"]),
    ("hi", "आरव और सिद्धार्थ कल आएंगे", ["आरव", "सिद्धार्थ", "Aarav", "Siddharth"]),
    ("hi", "लक्ष्मी और प्रियंका बाजार गईं", ["लक्ष्मी", "प्रियंका", "Lakshmi", "Priyanka"]),
    ("hi", "गुरुप्रीत ने मोहम्मद को फोन किया", ["गुरुप्रीत", "मोहम्मद", "Gurpreet", "Mohammed"]),
    ("en", "Meet Aarav near the GitHub office.", ["Aarav"]),
]

FALSE = [
    ("en", "The weather is pleasant this morning."),
    ("en", "Please close the window before you leave."),
    ("hi", "आज मौसम बहुत अच्छा है"),
]

PACK_NAMES = [
    "Aarav", "Siddharth", "Priyanka", "Lakshmi", "Venkatesh", "Gurpreet",
    "Mohammed", "Chatterjee", "Reddy", "Iyer", "Nair", "Wei", "Fatima",
    "Yuki", "Hans", "Kwame", "Priya",
    "आरव", "सिद्धार्थ", "लक्ष्मी", "प्रियंका", "गुरुप्रीत", "मोहम्मद",
]


def synth(text: str, lang: str, path: Path) -> None:
    voice = "hi" if lang.startswith("hi") else "en"
    subprocess.check_call(["espeak-ng", "-v", voice, "-s", "140", "-w", str(path), text])


def decode(cli, model, lang, wav, vocab, contacts) -> tuple[str, float]:
    cmd = [cli, "--model", model, "--lang", lang, "--audio", str(wav), "--beam", "1", "--threads", "1", "--no-punct"]
    for v in vocab:
        cmd += ["--vocab", v]
    if contacts:
        cmd += ["--contacts", contacts]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    return (p.stdout or "").strip(), time.time() - t0


def hits(text: str, groups: list[str]) -> int:
    # groups are alternatives for one expected name when several are listed together
    return 0


def case_hit(text: str, expected: list[str], lang: str) -> tuple[int, int]:
    """Each case lists acceptable spellings. Count one hit per distinct person token group.
    English cases list one spelling per person. Hindi cases list native and Latin alternatives
    as pairs in order: native, native, latin, latin — handled by the caller via expected_people.
    """
    low = text.lower()
    got = 0
    for e in expected:
        if e.lower() in low or e in text:
            got += 1
    return got, len(expected)


def people_hit(text: str, people: list[list[str]]) -> tuple[int, int]:
    low = text.lower()
    got = 0
    for alts in people:
        if any(a.lower() in low or a in text for a in alts):
            got += 1
    return got, len(people)


PEOPLE = {
    "Please call Aarav tomorrow.": [["Aarav"]],
    "Siddharth and Priyanka are waiting.": [["Siddharth"], ["Priyanka"]],
    "Lakshmi met Venkatesh at the station.": [["Lakshmi"], ["Venkatesh"]],
    "Gurpreet spoke with Mohammed.": [["Gurpreet"], ["Mohammed"]],
    "Ask Chatterjee, Reddy, Iyer, and Nair.": [["Chatterjee"], ["Reddy"], ["Iyer"], ["Nair"]],
    "Wei and Fatima joined Yuki and Hans.": [["Wei"], ["Fatima"], ["Yuki"], ["Hans"]],
    "Kwame sent the note to Priya Sharma.": [["Kwame"], ["Priya"]],
    "आरव और सिद्धार्थ कल आएंगे": [["आरव", "Aarav"], ["सिद्धार्थ", "Siddharth"]],
    "लक्ष्मी और प्रियंका बाजार गईं": [["लक्ष्मी", "Lakshmi"], ["प्रियंका", "Priyanka"]],
    "गुरुप्रीत ने मोहम्मद को फोन किया": [["गुरुप्रीत", "Gurpreet"], ["मोहम्मद", "Mohammed", "Mohammad"]],
    "Meet Aarav near the GitHub office.": [["Aarav"]],
}


def false_triggers(text: str) -> int:
    low = text.lower()
    n = 0
    for name in PACK_NAMES:
        if name.lower() in low or name in text:
            n += 1
    return n


def wer_clips(cli, model, lang, data: Path, vocab, limit: int) -> dict:
    # Optional general-WER check on a FLEURS subset.
    tsv = None
    for cand in data.glob(f"fleurs/*/test.tsv"):
        if lang == "en" and "en_us" in str(cand):
            tsv = cand
        if lang == "hi" and "hi_in" in str(cand):
            tsv = cand
    if tsv is None:
        return {"n": 0}
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from normalize import normalize_text as normalize
    rows = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        wav = tsv.parent / "audio" / "test" / parts[1]
        if not wav.exists():
            wav = tsv.parent / parts[1]
        if wav.exists():
            rows.append((wav, parts[2] if len(parts) > 2 else parts[-1]))
        if limit and len(rows) >= limit:
            break
    # jiwer optional
    try:
        import jiwer
    except ImportError:
        return {"n": 0, "error": "jiwer missing"}
    refs, hyps = [], []
    model_path = model
    lang_code = "hi-Deva" if lang == "hi" else "en"
    for wav, ref in rows:
        hyp, _ = decode(cli, model_path, lang_code, wav, vocab, None)
        refs.append(normalize(ref, lang))
        hyps.append(normalize(hyp, lang))
    if not refs:
        return {"n": 0}
    return {"n": len(refs), "wer": jiwer.wer(refs, hyps)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default="./tinyvoice")
    ap.add_argument("--names", default="vocab/names-v1.tvocab")
    ap.add_argument("--apps", default="vocab/apps-tech-v1.tvocab")
    ap.add_argument("--data", default="/tmp/sloth-eval")
    ap.add_argument("--report", default="bench/names-results.json")
    ap.add_argument("--wer-limit", type=int, default=20)
    args = ap.parse_args()
    out = Path("/tmp/sloth-names-eval")
    out.mkdir(parents=True, exist_ok=True)
    contacts = out / "contacts.txt"
    contacts.write_text("Priya Sharma\n", encoding="utf-8")

    modes = {
        "off": ([], None),
        "pack": ([args.names], None),
        "pack_contacts": ([args.names], str(contacts)),
    }
    summary = {}
    details = []
    for mode, (vocab, contact) in modes.items():
        hit = tot = 0
        ft = 0
        lat = 0.0
        for i, (lang, prompt, _exp) in enumerate(CASES):
            wav = out / f"case_{i}.wav"
            if not wav.exists():
                synth(prompt, lang, wav)
            model = "models/hi-mr-ur.tzf" if lang == "hi" else "models/en-es-it-pt.tzf"
            lang_code = "hi-Deva" if lang == "hi" else "en"
            text, dt = decode(args.cli, model, lang_code, wav, vocab, contact)
            h, n = people_hit(text, PEOPLE[prompt])
            hit += h
            tot += n
            lat += dt
            details.append({"mode": mode, "prompt": prompt, "text": text, "hits": h, "n": n})
            print(f"[{mode}] {text}  hits {h}/{n}", flush=True)
        for j, (lang, prompt) in enumerate(FALSE):
            wav = out / f"false_{j}.wav"
            if not wav.exists():
                synth(prompt, lang, wav)
            model = "models/hi-mr-ur.tzf" if lang == "hi" else "models/en-es-it-pt.tzf"
            lang_code = "hi-Deva" if lang == "hi" else "en"
            text, dt = decode(args.cli, model, lang_code, wav, vocab, contact)
            ft += false_triggers(text)
            lat += dt
            details.append({"mode": mode, "prompt": prompt, "text": text, "false": false_triggers(text)})
            print(f"[false {mode}] {text}", flush=True)
        summary[mode] = {
            "name_hits": hit,
            "name_total": tot,
            "name_recall": hit / tot if tot else 0,
            "false_triggers": ft,
            "false_clips": len(FALSE),
            "latency_s": lat,
        }

    wer = {}
    for lang, model, code in (
        ("en", "models/en-es-it-pt.tzf", "en"),
        ("hi", "models/hi-mr-ur.tzf", "hi"),
    ):
        wer[f"{lang}_off"] = wer_clips(args.cli, model, lang, Path(args.data), [], args.wer_limit)
        wer[f"{lang}_pack"] = wer_clips(args.cli, model, lang, Path(args.data), [args.names], args.wer_limit)

    report = {"modes": summary, "wer": wer, "details": details,
              "generator": "espeak-ng synthetic, not committed"}
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"modes": summary, "wer": wer}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
