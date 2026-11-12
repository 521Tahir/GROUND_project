"""Answer parsing and scoring — FROZEN under R3 after E02 sign-off.

Every parser is shared by every method (rule R3). Fixes over v1, recorded in
docs/HARNESS_CHANGELOG.md:
  - MMMU/MC: robust letter extraction (bare letter, punctuated, "answer is X",
    option-text exact match) — v1's weak parse put LLaVA-NeXT below chance.
  - GQA: official strict exact-match normalization (v1 substring matching
    inflated scores by ~10 points).
  - OK-VQA: official VQA soft accuracy min(#matching-annotators/3, 1).
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

_ARTICLES = {"a", "an", "the"}
_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")

_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10",
}


def norm_answer(t: str) -> str:
    """VQA-style normalization: lowercase, strip punctuation/articles,
    canonicalize number words."""
    t = str(t).lower().strip()
    t = _PUNCT.sub(" ", t)
    words = [w for w in _WS.split(t) if w and w not in _ARTICLES]
    words = [_NUM_WORDS.get(w, w) for w in words]
    return " ".join(words)


# -- multiple choice ---------------------------------------------------------
_LETTER_PATTERNS = [
    re.compile(r"^\s*\(?([A-Ja-j])\)?[\.\:\,\)]?\s*$"),
    re.compile(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-Ja-j])\)?(?:[\.\:\,\s]|$)", re.I),
    re.compile(r"^\s*\(?([A-Ja-j])\)?[\.\:\,\)]\s+\S"),
    re.compile(r"\b([A-Ja-j])\s*(?:is correct|is the answer)", re.I),
]


def parse_mc(pred: str, options: Sequence[str]) -> Optional[int]:
    """Return the selected option index, or None if unparseable.

    Order of attempts: explicit letter → exact option text → unique
    option-text containment. Never guesses on ambiguity."""
    pred = str(pred).strip()
    first_line = pred.split("\n", 1)[0]
    for pat in _LETTER_PATTERNS:
        m = pat.search(first_line) or pat.search(pred)
        if m:
            idx = ord(m.group(1).upper()) - ord("A")
            if 0 <= idx < len(options):
                return idx
    np = norm_answer(pred)
    normed = [norm_answer(o) for o in options]
    for i, o in enumerate(normed):
        if np == o:
            return i
    hits = [i for i, o in enumerate(normed) if o and o in np]
    if len(hits) == 1:
        return hits[0]
    # containment the other way (prediction is a prefix of exactly one option)
    hits = [i for i, o in enumerate(normed) if np and np in o]
    if len(hits) == 1:
        return hits[0]
    return None


def score_mc(pred: str, options: Sequence[str], gold_idx: int) -> float:
    got = parse_mc(pred, options)
    return float(got == gold_idx)


# -- yes / no ----------------------------------------------------------------
def parse_yes_no(pred: str) -> Optional[bool]:
    n = norm_answer(pred)
    toks = n.split()
    if not toks:
        return None
    if toks[0] in ("yes", "no"):
        return toks[0] == "yes"
    if "yes" in toks and "no" not in toks:
        return True
    if "no" in toks and "yes" not in toks:
        return False
    return None


# -- open-ended --------------------------------------------------------------
def score_exact(pred: str, gold: str) -> float:
    """GQA official protocol: strict normalized exact match."""
    return float(norm_answer(pred) == norm_answer(gold))


def score_vqa_soft(pred: str, gold_answers: Sequence[str]) -> float:
    """Official VQA accuracy: min(#annotators agreeing / 3, 1)."""
    p = norm_answer(pred)
    if not p:
        return 0.0
    hits = sum(1 for g in gold_answers if norm_answer(g) == p)
    return min(hits / 3.0, 1.0)


def score_open_relaxed(pred: str, gold: str) -> float:
    """Legacy relaxed containment — kept ONLY for MuSLR free-text golds where
    the gold is a phrase the model may embed in a sentence."""
    p, g = norm_answer(pred), norm_answer(gold)
    if not p or not g:
        return 0.0
    return float(p == g or g in p or p in g)
