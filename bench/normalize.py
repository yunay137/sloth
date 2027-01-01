"""Indic-aware text normalisation for WER/CER."""
from __future__ import annotations

import re
import unicodedata

# Punctuation stripped before scoring so ASR punctuation does not inflate WER.
_PUNCT = re.compile(
    r"[\"'`“”‘’«».,!?;:()\[\]{}<>/\\|@#$%^&*_+=~"
    r"।॥۔؟،؛…\-–—]+"
)
_SPACE = re.compile(r"\s+")

# Common orthographic folds used by Indic ASR evals.
_FOLDS = str.maketrans({
    "क़": "क", "ख़": "ख", "ग़": "ग", "ज़": "ज", "ड़": "ड", "ढ़": "ढ", "फ़": "फ", "य़": "य",
    "অ": "অ",
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ہ", "ۀ": "ہ",
    "ؤ": "و", "إ": "ا", "أ": "ا", "آ": "ا",
})

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00a0"), None)


def normalize_text(text: str, lang: str = "") -> str:
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = s.translate(_ZERO_WIDTH)
    s = s.translate(_FOLDS)
    s = s.replace("ड़", "ड").replace("ढ़", "ढ")
    s = s.replace("\u0964", " ").replace("\u0965", " ")  # danda
    s = _PUNCT.sub(" ", s)
    s = s.casefold()
    # Drop combining nukta / candrabindu variants after fold.
    s = s.replace("\u093c", "").replace("\u0901", "\u0902")
    s = _SPACE.sub(" ", s).strip()
    return s


def tokenize_words(text: str, lang: str = "") -> list[str]:
    s = normalize_text(text, lang)
    return s.split() if s else []


def tokenize_chars(text: str, lang: str = "") -> str:
    return normalize_text(text, lang).replace(" ", "")
