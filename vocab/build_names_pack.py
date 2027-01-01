#!/usr/bin/env python3
"""Build vocab/names-v1.tvocab from licensed open name sources.

Sources (do not commit the raw downloads):
  - Wikidata given/family names via https://names.toolforge.org/downloads/
    and labels from https://query.wikidata.org (CC0-1.0)
  - US Census Bureau 1990 first-name files and 2010 surname counts
    (US Government work, public domain). Race columns are not used.

The pack is pruned for phones: frequency caps, length floors, and a
stoplist of names that are also common English words.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = Path("/tmp/sloth-names")
UA = "SlothNames/1.0 (on-device ASR vocabulary; CC0 Wikidata + US Census)"

INDIC = {
    "hi": ("Q1568", 0x0900, 0x097F),
    "mr": ("Q1571", 0x0900, 0x097F),
    "bn": ("Q9610", 0x0980, 0x09FF),
    "as": ("Q29401", 0x0980, 0x09FF),
    "pa": ("Q58635", 0x0A00, 0x0A7F),
    "gu": ("Q5137", 0x0A80, 0x0AFF),
    "or": ("Q33810", 0x0B00, 0x0B7F),
    "ta": ("Q5885", 0x0B80, 0x0BFF),
    "te": ("Q8097", 0x0C00, 0x0C7F),
    "kn": ("Q33673", 0x0C80, 0x0CFF),
    "ml": ("Q36236", 0x0D00, 0x0D7F),
    "ur": ("Q1617", 0x0600, 0x06FF),
}
WORLD_LANGS = ["Q7850", "Q13955", "Q5287", "Q7838", "Q150", "Q188", "Q1321", "Q5146", "Q7737", "Q9176"]

# Names that are also ordinary English words. Boosting them regresses general WER.
STOP = {
    "will", "may", "june", "april", "august", "march", "mark", "bill", "jack",
    "rose", "hope", "faith", "joy", "grace", "robin", "holly", "daisy", "olive",
    "brown", "white", "black", "green", "king", "young", "long", "short", "best",
    "west", "east", "north", "south", "park", "hill", "wood", "woods", "stone",
    "field", "fields", "lane", "church", "price", "rich", "sharp", "strong",
    "love", "day", "may", "summer", "winter", "page", "case", "cash", "banks",
    "miles", "frank", "dean", "gene", "art", "guy", "major", "minor", "noble",
    "english", "french", "german", "china", "india", "asia",
}

EXAMPLES = [
    "Aarav", "Siddharth", "Lakshmi", "Venkatesh", "Gurpreet", "Mohammed",
    "Priyanka", "Chatterjee", "Reddy", "Iyer", "Nair", "Wei", "Fatima",
    "Kwame", "Yuki", "Hans", "Chen", "Kim", "Silva", "Nguyen",
]


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
        f.write(r.read())


def sparql(query: str) -> list[dict]:
    data = urllib.parse.urlencode({"query": query}).encode()
    req = urllib.request.Request(
        "https://query.wikidata.org/sparql",
        data=data,
        headers={"User-Agent": UA, "Accept": "application/sparql-results+json"},
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                payload = json.loads(r.read().decode())
            return payload["results"]["bindings"]
        except Exception as exc:
            print(f"sparql retry {attempt}: {exc}", flush=True)
            time.sleep(2 + attempt * 2)
    return []


def clean_latin(name: str) -> str | None:
    name = name.strip().strip("'\"")
    if not re.fullmatch(r"[A-Za-z][A-Za-z\-']{2,18}", name):
        return None
    if name.lower() in STOP:
        return None
    return name[0].upper() + name[1:]


def in_script(text: str, lo: int, hi: int) -> bool:
    letters = [c for c in text if not c.isspace() and c not in "-'"]
    if len(letters) < 2 or len(letters) > 24:
        return False
    if any(c in text for c in "()[]/,. "):
        return False
    return all(lo <= ord(c) <= hi or c in "-'" for c in letters)


def census_given() -> list[str]:
    out = []
    for fn, cap in (("dist.male.first", 280), ("dist.female.first", 280)):
        n = 0
        for line in (CACHE / fn).read_text(encoding="latin1").splitlines():
            raw = line.split()[0] if line.split() else ""
            name = clean_latin(raw.title() if raw.isupper() else raw)
            if not name:
                continue
            out.append(name)
            n += 1
            if n >= cap:
                break
    return out


def census_surnames() -> list[str]:
    out = []
    with (CACHE / "Names_2010Census.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            name = clean_latin(row["name"].title())
            if not name:
                continue
            out.append(name)
            if len(out) >= 350:
                break
    # Indian surnames that fall outside the US top 350 but are frequent in the same public file.
    wanted = {"Patel", "Singh", "Khan", "Sharma", "Reddy", "Nair", "Iyer", "Chatterjee", "Gupta", "Das"}
    have = set(out)
    with (CACHE / "Names_2010Census.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            name = clean_latin(row["name"].title())
            if name in wanted and name not in have:
                out.append(name)
                have.add(name)
    return out


def wikidata_names(kind: str, lang_qid: str, limit: int) -> list[str]:
    cache = CACHE / f"wd-{kind}-{lang_qid}-{limit}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if kind == "given":
        classes = "wd:Q202444 wd:Q11879590 wd:Q12308941 wd:Q3409032"
    else:
        classes = "wd:Q101352"
    q = f"""
    SELECT DISTINCT ?en WHERE {{
      VALUES ?cls {{ {classes} }}
      ?item wdt:P31 ?cls .
      ?item wdt:P407 wd:{lang_qid} .
      ?item rdfs:label ?en FILTER(lang(?en)="en")
      FILTER(!CONTAINS(?en, " "))
    }} LIMIT {limit}
    """
    names = []
    for b in sparql(q):
        name = clean_latin(b.get("en", {}).get("value", ""))
        if name:
            names.append(name)
    cache.write_text(json.dumps(names), encoding="utf-8")
    return names


def confirm_wikidata(name: str, kind: str) -> bool:
    """The weekly extract misses some CC0 Wikidata name items. Accept a name only if SPARQL finds it."""
    cache = CACHE / f"confirm-{kind}-{name}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if kind == "given":
        classes = "wd:Q202444 wd:Q11879590 wd:Q12308941 wd:Q3409032"
    else:
        classes = "wd:Q101352"
    q = f"""
    SELECT ?item WHERE {{
      VALUES ?cls {{ {classes} }}
      ?item rdfs:label "{name}"@en .
      ?item wdt:P31 ?cls .
    }} LIMIT 1
    """
    ok = len(sparql(q)) > 0
    cache.write_text(json.dumps(ok), encoding="utf-8")
    print(f"confirm {kind} {name}: {ok}", flush=True)
    return ok


def labels_for(names: list[str], kind: str) -> dict[str, dict[str, str]]:
    cache = CACHE / f"labels-{kind}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if kind == "given":
        classes = "wd:Q202444 wd:Q11879590 wd:Q12308941 wd:Q3409032"
    else:
        classes = "wd:Q101352"
    found: dict[str, dict[str, str]] = {n: {} for n in names}
    langs = list(INDIC)
    for start in range(0, len(langs), 3):
        group = langs[start : start + 3]
        for i in range(0, len(names), 20):
            batch = names[i : i + 20]
            values = " ".join(f'"{n}"@en' for n in batch)
            optionals = "\n".join(
                f'OPTIONAL {{ ?item rdfs:label ?{lg} FILTER(lang(?{lg})="{lg}") }}' for lg in group
            )
            q = f"""
            SELECT ?en ?{' ?'.join(group)} WHERE {{
              VALUES ?en {{ {values} }}
              ?item rdfs:label ?en .
              {optionals}
            }}
            """
            print(f"labels {kind} {group[0]} {i}/{len(names)}", flush=True)
            for b in sparql(q):
                en = b.get("en", {}).get("value")
                if en not in found:
                    continue
                for lg in group:
                    _qid, lo, hi = INDIC[lg]
                    val = b.get(lg, {}).get("value")
                    if val and in_script(val, lo, hi) and lg not in found[en] and len(val) <= len(en) * 2 + 2:
                        found[en][lg] = val
            time.sleep(0.2)
    cache.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    return found


def title_case_keep(name: str) -> str:
    return name


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    fetch("https://names.toolforge.org/downloads/givennames.csv.gz", CACHE / "givennames.csv.gz")
    fetch("https://names.toolforge.org/downloads/familynames.csv.gz", CACHE / "familynames.csv.gz")
    fetch("https://www2.census.gov/topics/genealogy/1990surnames/dist.male.first", CACHE / "dist.male.first")
    fetch("https://www2.census.gov/topics/genealogy/1990surnames/dist.female.first", CACHE / "dist.female.first")
    fetch("https://www2.census.gov/topics/genealogy/2010surnames/names.zip", CACHE / "census-names.zip")
    if not (CACHE / "Names_2010Census.csv").exists():
        import zipfile
        with zipfile.ZipFile(CACHE / "census-names.zip") as z:
            z.extract("Names_2010Census.csv", CACHE)

    given = []
    family = []
    seen_g, seen_f = set(), set()

    def add(dst, seen, name):
        if name and name.lower() not in seen:
            seen.add(name.lower())
            dst.append(name)

    surnames = {"Chatterjee", "Reddy", "Iyer", "Nair", "Chen", "Kim", "Silva", "Nguyen"}
    for n in EXAMPLES:
        cleaned = clean_latin(n)
        if n in surnames:
            add(family, seen_f, cleaned)
        else:
            add(given, seen_g, cleaned)
    for n in census_given():
        add(given, seen_g, n)
    for n in census_surnames():
        add(family, seen_f, n)

    for lg, (qid, _lo, _hi) in INDIC.items():
        print(f"query given {lg}", flush=True)
        for n in wikidata_names("given", qid, 80):
            add(given, seen_g, n)
        print(f"query family {lg}", flush=True)
        for n in wikidata_names("family", qid, 30):
            add(family, seen_f, n)
    for qid in WORLD_LANGS:
        print(f"query world {qid}", flush=True)
        for n in wikidata_names("given", qid, 25):
            add(given, seen_g, n)

    # Confirm every kept Latin name exists in the CC0 Wikidata extract or Census file.
    wiki_given = set()
    with gzip.open(CACHE / "givennames.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        next(f)
        for line in f:
            wiki_given.add(line.split(",", 1)[0].strip().strip('"').lower())
    wiki_family = set()
    with gzip.open(CACHE / "familynames.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        next(f)
        for line in f:
            wiki_family.add(line.split(",", 1)[0].strip().strip('"').lower())
    census_ok = {n.lower() for n in census_given() + census_surnames()}
    wiki_any = wiki_given | wiki_family
    example_ok = {n.lower() for n in EXAMPLES}
    given = [n for n in given if n.lower() in wiki_any or n.lower() in census_ok or (n.lower() in example_ok and confirm_wikidata(n, "given"))]
    family = [n for n in family if n.lower() in wiki_any or n.lower() in census_ok or (n.lower() in example_ok and confirm_wikidata(n, "family"))]

    print(f"fetch labels given={len(given)} family={len(family)}", flush=True)
    g_labels = labels_for(given, "given")
    f_labels = labels_for(family, "family")

    lines = [
        "# tinyvoice-vocab 1",
        "# pack-id: names",
        "# version: 2027.01.01",
        "# sources: Wikidata structured data CC0-1.0 (names.toolforge.org extract + query.wikidata.org labels);",
        "#   US Census Bureau 1990 first names and 2010 surnames, public domain. Race columns unused.",
        "# columns: output <TAB> boost <TAB> spoken forms <TAB> langs",
    ]
    indic_langs = ",".join(
        ["hi", "hi-Deva", "mr", "mr-Deva", "bn", "as", "pa", "gu", "or", "ta", "te", "kn", "ml", "ur"]
    )

    def emit(name: str, native: dict[str, str], boost: str) -> None:
        spoken = [name, name.lower()]
        # Latin output for English and for Indic sessions when no native label exists.
        lines.append(f"{name}\t{boost}\t{','.join(spoken)}\ten")
        by_form: dict[str, list[str]] = {}
        for lg, form in native.items():
            by_form.setdefault(form, []).append(lg)
        covered = set()
        for form, lgs in by_form.items():
            codes = []
            for lg in lgs:
                codes.append(lg)
                if lg in ("hi", "mr"):
                    codes.append(lg + "-Deva")
                covered.add(lg)
            spoken_n = [form, name, name.lower()]
            lines.append(f"{form}\t{boost}\t{','.join(spoken_n)}\t{','.join(codes)}")
        missing = [lg for lg in INDIC if lg not in covered]
        if missing:
            codes = []
            for lg in missing:
                codes.append(lg)
                if lg in ("hi", "mr"):
                    codes.append(lg + "-Deva")
            lines.append(f"{name}\t{boost}\t{name},{name.lower()}\t{','.join(codes)}")

    for n in given:
        emit(n, g_labels.get(n, {}), "0.40")
    for n in family:
        emit(n, f_labels.get(n, {}), "0.40")

    out = ROOT / "names-v1.tvocab"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} lines={len(lines)} bytes={out.stat().st_size}")


if __name__ == "__main__":
    main()
