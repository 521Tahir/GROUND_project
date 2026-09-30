"""Concept-assertion extraction + ontology-consistency metrics.

METHODOLOGY v2.0.2 §9: OCR-in (training T-Box — circular, never reported
alone), OCR-held (20% axiom holdout — primary), OVC.

Extraction integrity: v1 under-detected (baselines ~99 OCR); a naive
co-mention checker over-detects (any scene description co-mentions many
categories). v2 extracts ASSERTIONS, not mentions:

  A. is-a assertions: "X is/are (a|an)? Y", "X, a Y,", "Y called X",
     "X — a kind of Y". Yields ordered pairs (X ⊑? Y).
  B. same-entity attributions: adjective-noun / noun-noun compounds within a
     single NP ("<mod> <head>") assert both concepts of one entity.

Consistency check against a T-Box: an assertion set violates the box iff
  - is-a(X, Y) where the CLOSED disjointness contains (X, Y) or an
    (ancestor-X, Y) pair — a type assertion into a disjoint class;
  - same-entity(X, Y) where closed disjointness contains (X, Y).
Subsumption-consistent is-a pairs (X ⊑* Y in the box) are counted as
satisfied assertions; unknown pairs are neutral.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Set, Tuple

from ..ontology.store import TBox


class PhraseMatcher:
    """Longest-match multi-word concept lexicon over normalized text."""

    def __init__(self, concepts: Sequence[str]):
        self.c2i = {c: i for i, c in enumerate(concepts)}
        self.max_len = max((len(c.split()) for c in concepts), default=1)
        self.vocab_first: Dict[str, List[str]] = {}
        for c in concepts:
            self.vocab_first.setdefault(c.split()[0], []).append(c)

    def find(self, words: List[str]) -> List[Tuple[int, int, int]]:
        """→ list of (start, end, concept_id), greedy longest-match."""
        out = []
        i = 0
        while i < len(words):
            hit = None
            for L in range(min(self.max_len, len(words) - i), 0, -1):
                cand = " ".join(words[i:i + L])
                if cand in self.c2i:
                    hit = (i, i + L, self.c2i[cand])
                    break
            if hit:
                out.append(hit)
                i = hit[1]
            else:
                i += 1
        return out


_ISA_PATTERNS = [
    re.compile(r"\b(.{1,40}?)\s+(?:is|are|was|were)\s+(?:a|an|the)?\s*"
               r"(?:kind of|type of|sort of)?\s*(.{1,40}?)[\.,;]"),
    re.compile(r"\b(.{1,40}?),\s+(?:a|an)\s+(.{1,40}?)[\.,;]"),
]
_WORD = re.compile(r"[a-z]+")


def _norm_words(t: str) -> List[str]:
    return _WORD.findall(t.lower())


class ConsistencyChecker:
    """OCR/OVC assertion extractor + checker.

    strict=True (2026-09-30, HARNESS_CHANGELOG): a same-entity assertion is taken from two
    ADJACENT concept mentions only when BOTH concepts are physical objects (descendants of a
    physical root, ≥3 characters, not in the mention stoplist). The default extractor also
    pairs determiners/letters ("a"), colours and other attribute nouns ("white", "natural")
    with the following noun, and those pairs dominate the violation counts of every method
    ("a white plate" → a ⊓ white ⊑ ⊥). strict=False keeps the historical behaviour so the
    Table-V runs stay reproducible; new OCR numbers (E44) use strict=True for all methods.
    """

    def __init__(self, tbox: TBox, strict: bool = False):
        self.tbox = tbox
        self.strict = strict
        self.matcher = PhraseMatcher(tbox.concepts)
        self.closure = tbox.sub_closure()
        self._ok = None
        if strict:
            from ..modules.evidence import physical_mask
            from ..modules.router import MENTION_STOPLIST
            self._ok = physical_mask(tbox, stoplist=MENTION_STOPLIST, claimable_roots=False)
        self.disj: Set[Tuple[int, int]] = set()
        for a, b in tbox.disj_closed():
            self.disj.add((a, b))
            self.disj.add((b, a))
        self.sub_pairs = {(h, t) for h, t in tbox.sub}

    # -- extraction ----------------------------------------------------
    def extract_assertions(self, text: str) -> Dict[str, List[Tuple[int, int]]]:
        isa, same = [], []
        for pat in _ISA_PATTERNS:
            for m in pat.finditer(text.lower() + "."):
                xs = self.matcher.find(_norm_words(m.group(1)))
                ys = self.matcher.find(_norm_words(m.group(2)))
                if xs and ys:
                    # head nouns: last match on each side
                    isa.append((xs[-1][2], ys[-1][2]))
        # same-entity: adjacent concept matches inside one NP-ish window
        words = _norm_words(text)
        hits = self.matcher.find(words)
        if self._ok is not None:
            hits = [h for h in hits if bool(self._ok[h[2]])]
            isa = [(x, y) for x, y in isa if bool(self._ok[x]) and bool(self._ok[y])]
        for (s1, e1, c1), (s2, e2, c2) in zip(hits, hits[1:]):
            if s2 == e1 and c1 != c2:          # directly adjacent compounds
                same.append((c1, c2))
        return {"isa": isa, "same": same}

    # -- checking ------------------------------------------------------
    def _isa_violates(self, x: int, y: int) -> bool:
        up_x = self.closure.get(x, set()) | {x}
        return any((a, y) in self.disj for a in up_x)

    def check(self, text: str) -> Dict[str, float]:
        a = self.extract_assertions(text)
        n_violations = 0
        n_assertions = len(a["isa"]) + len(a["same"])
        for x, y in a["isa"]:
            if x != y and self._isa_violates(x, y):
                n_violations += 1
        for x, y in a["same"]:
            if (x, y) in self.disj:
                n_violations += 1
        return {"assertions": n_assertions, "violations": n_violations,
                "consistent": float(n_violations == 0)}


def ocr_ovc(texts: Sequence[str], checker: ConsistencyChecker
            ) -> Dict[str, float]:
    """OCR = fraction of generations with zero violations; OVC = mean
    violations per generation; also reports mean assertions per generation
    (extractor-headroom diagnostic — near-zero assertions means the metric
    has no discriminative power on this output style)."""
    res = [checker.check(t) for t in texts]
    n = max(len(res), 1)
    return {
        "ocr": sum(r["consistent"] for r in res) / n,
        "ovc": sum(r["violations"] for r in res) / n,
        "assertions_per_gen": sum(r["assertions"] for r in res) / n,
        "n": len(res),
    }
