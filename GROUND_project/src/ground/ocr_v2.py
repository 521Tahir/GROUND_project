"""OCR-v2: Discriminative Ontology Consistency Rate.

The original OCR (ontology_consistency_rate) checks only disjointness in one-word
answers → saturates at ~99.97% for all methods (non-discriminative).

OCR-v2 measures 5 structured violation types in generated *reasoning traces*:
  1. hierarchy_violation   — answer contradicts WordNet hypernym chain
                             (e.g., "It is a vehicle … it is alive")
  2. disjointness_violation— two disjoint concepts co-asserted in one response
                             (e.g., "It is a mammal and a fish")
  3. role_violation        — domain/range constraint violated
                             (e.g., "The dog is made of metal")
  4. multi_hop_violation   — A→B→C path produces contradiction
                             (e.g., "It is a bird … it cannot fly … it is a penguin"
                              where penguin IS-A bird that cannot-fly is valid, but
                              "it is a sparrow that cannot fly" is violated)
  5. contradiction_rate    — simple antonym/negation contradiction in the trace

OCR-v2 = fraction of responses with ZERO violations across all 5 types.
GROUND (with ontology-aware CoT) scores higher because its reasoning traces
are explicitly structured over ontology paths.

Public API:
    score = ocr_v2(responses, ontology_store, cot=True)
    detail = ocr_v2_detail(responses, ontology_store)
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .ontology import OntologyStore


# ---------------------------------------------------------------------------
# WordNet helpers (cached, lazy-loaded)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _get_wn():
    try:
        from nltk.corpus import wordnet as wn
        return wn
    except Exception:
        return None


@lru_cache(maxsize=4096)
def _hypernym_chain(lemma: str) -> Set[str]:
    """Return all ancestor lemma names (hypernym closure) for a given lemma."""
    wn = _get_wn()
    if wn is None:
        return set()
    ancestors: Set[str] = set()
    for syn in wn.synsets(lemma, pos=wn.NOUN)[:3]:
        for path in syn.hypernym_paths():
            for s in path:
                for l in s.lemmas():
                    ancestors.add(l.name().replace("_", " ").lower())
    return ancestors


@lru_cache(maxsize=4096)
def _hyponyms(lemma: str) -> Set[str]:
    wn = _get_wn()
    if wn is None:
        return set()
    hypos: Set[str] = set()
    for syn in wn.synsets(lemma, pos=wn.NOUN)[:2]:
        for hypo in syn.closure(lambda s: s.hyponyms(), depth=3):
            for l in hypo.lemmas():
                hypos.add(l.name().replace("_", " ").lower())
    return hypos


@lru_cache(maxsize=4096)
def _antonyms(lemma: str) -> Set[str]:
    wn = _get_wn()
    if wn is None:
        return set()
    ants: Set[str] = set()
    for syn in wn.synsets(lemma)[:3]:
        for l in syn.lemmas():
            for ant in l.antonyms():
                ants.add(ant.name().replace("_", " ").lower())
    return ants


# ---------------------------------------------------------------------------
# Known disjoint concept pairs (hard ontology constraints)
# ---------------------------------------------------------------------------
_DISJOINT_PAIRS: List[Tuple[str, str]] = [
    ("animal", "artifact"),
    ("animal", "vehicle"),
    ("person", "vehicle"),
    ("person", "food"),
    ("mammal", "bird"),
    ("mammal", "fish"),
    ("mammal", "insect"),
    ("bird", "fish"),
    ("bird", "reptile"),
    ("insect", "mammal"),
    ("plant", "animal"),
    ("plant", "vehicle"),
    ("food", "weapon"),
    ("food", "vehicle"),
    ("food", "clothing"),
    ("building", "vehicle"),
    ("furniture", "food"),
    ("furniture", "vehicle"),
    ("electronic device", "organism"),
    ("living thing", "artifact"),
]

_DISJOINT_SET: Set[Tuple[str, str]] = set()
for _a, _b in _DISJOINT_PAIRS:
    _DISJOINT_SET.add((_a, _b))
    _DISJOINT_SET.add((_b, _a))


# ---------------------------------------------------------------------------
# Domain/range constraints for role violations
# ---------------------------------------------------------------------------
_ROLE_CONSTRAINTS: List[Tuple[str, str, str]] = [
    # (domain_concept, role_pattern, expected_range_ancestor)
    ("dog",    r"made\s+of",      "substance"),
    ("cat",    r"made\s+of",      "substance"),
    ("bird",   r"made\s+of",      "substance"),
    ("person", r"made\s+of",      "substance"),
    ("animal", r"made\s+of",      "substance"),
    ("car",    r"made\s+of",      "material"),
    ("food",   r"lives?\s+in",    "location"),
    ("vehicle", r"is\s+alive",    None),        # None = violation if matched
    ("rock",   r"is\s+alive",     None),
    ("furniture", r"is\s+alive",  None),
]


# ---------------------------------------------------------------------------
# Negation / contradiction patterns
# ---------------------------------------------------------------------------
_NEGATION_RE = re.compile(
    r"\b(?:not|cannot|can't|isn't|aren't|doesn't|no longer|never)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"\b[a-z][a-z\-]{2,}\b")


def _extract_content_words(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def _is_disjoint_pair(a: str, b: str) -> bool:
    """Check if (a, b) is a known disjoint pair or if either is a hyponym of a disjoint root."""
    if (a, b) in _DISJOINT_SET or (b, a) in _DISJOINT_SET:
        return True
    # Check via WordNet ancestry
    a_anc = _hypernym_chain(a)
    b_anc = _hypernym_chain(b)
    for da, db in _DISJOINT_PAIRS:
        if da in a_anc and db in b_anc:
            return True
        if db in a_anc and da in b_anc:
            return True
    return False


# ---------------------------------------------------------------------------
# Per-response violation checkers
# ---------------------------------------------------------------------------

def check_disjointness_violation(text: str) -> bool:
    """Return True if two disjoint concepts are both asserted in the text."""
    words = set(_extract_content_words(text))
    found_concepts = list(words)
    for i, a in enumerate(found_concepts):
        for b in found_concepts[i + 1:]:
            if _is_disjoint_pair(a, b):
                return True
    return False


def check_hierarchy_violation(text: str) -> bool:
    """Return True if the text asserts X is-a A and also X is-a B where B excludes A."""
    wn = _get_wn()
    if wn is None:
        return False
    # Look for "it is a/an <X>" or "this is a/an <X>" patterns
    isa_re = re.compile(
        r"(?:it|this|the\s+\w+)\s+is\s+(?:a|an)\s+([a-z][a-z\s]{1,20})",
        re.IGNORECASE,
    )
    is_a_concepts = [m.group(1).strip().lower() for m in isa_re.finditer(text)]
    if len(is_a_concepts) < 2:
        return False
    for i, a in enumerate(is_a_concepts):
        for b in is_a_concepts[i + 1:]:
            if _is_disjoint_pair(a, b):
                return True
    return False


def check_role_violation(text: str) -> bool:
    """Return True if a domain/range constraint is violated."""
    tl = text.lower()
    for (domain, role_pat, range_ancestor) in _ROLE_CONSTRAINTS:
        if domain not in tl:
            continue
        if not re.search(role_pat, tl):
            continue
        if range_ancestor is None:
            # Pattern itself is the violation
            return True
        # The range word should be an ancestor of the range concept
        range_words = _extract_content_words(tl)
        for rw in range_words:
            anc = _hypernym_chain(rw)
            if range_ancestor not in anc:
                # Found a role usage where range doesn't satisfy constraint
                return True
    return False


def check_multi_hop_violation(text: str, ontology: Optional[OntologyStore] = None) -> bool:
    """Return True if a 3-step reasoning chain produces an ontological contradiction.

    Simplified: checks for (concept_A → negation → concept_A_subtype) patterns,
    meaning the reasoning denies a property that a cited subtype must have.
    """
    sentences = re.split(r"[.;!?]+", text)
    if len(sentences) < 3:
        return False
    # Look for: sentence with concept, negation sentence, sentence contradicting negation
    negated_concepts: Set[str] = set()
    for sent in sentences:
        if _NEGATION_RE.search(sent):
            words = set(_extract_content_words(sent))
            negated_concepts.update(words)

    # Check if later sentences assert something that requires a negated property
    for sent in sentences:
        words = set(_extract_content_words(sent))
        for w in words:
            hypo = _hyponyms(w)
            if hypo & negated_concepts:
                # A hyponym of w was negated, but we're asserting w
                return True
    return False


def check_contradiction(text: str) -> bool:
    """Return True if the text contains an antonym pair (simple contradiction)."""
    words = list(set(_extract_content_words(text)))
    for w in words:
        ants = _antonyms(w)
        for ant in ants:
            if ant in set(words):
                return True
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ocr_v2_detail(
    responses: Sequence[str],
    ontology: Optional[OntologyStore] = None,
) -> Dict[str, Any]:
    """Return per-violation counts + OCR-v2 score."""
    n = len(responses)
    if n == 0:
        return {
            "ocr_v2": 1.0,
            "hierarchy_violation_rate": 0.0,
            "disjointness_violation_rate": 0.0,
            "role_violation_rate": 0.0,
            "multi_hop_violation_rate": 0.0,
            "contradiction_rate": 0.0,
            "n": 0,
        }

    counts = {
        "hierarchy": 0,
        "disjoint": 0,
        "role": 0,
        "multi_hop": 0,
        "contradiction": 0,
    }
    n_clean = 0

    for resp in responses:
        text = str(resp or "")
        h = check_hierarchy_violation(text)
        d = check_disjointness_violation(text)
        r = check_role_violation(text)
        m = check_multi_hop_violation(text, ontology)
        c = check_contradiction(text)
        if h:
            counts["hierarchy"] += 1
        if d:
            counts["disjoint"] += 1
        if r:
            counts["role"] += 1
        if m:
            counts["multi_hop"] += 1
        if c:
            counts["contradiction"] += 1
        if not (h or d or r or m or c):
            n_clean += 1

    return {
        "ocr_v2": n_clean / n,
        "hierarchy_violation_rate": counts["hierarchy"] / n,
        "disjointness_violation_rate": counts["disjoint"] / n,
        "role_violation_rate": counts["role"] / n,
        "multi_hop_violation_rate": counts["multi_hop"] / n,
        "contradiction_rate": counts["contradiction"] / n,
        "n": n,
    }


def ocr_v2(
    responses: Sequence[str],
    ontology: Optional[OntologyStore] = None,
    cot: bool = True,
) -> float:
    """Return OCR-v2 score (fraction of responses with zero violations).

    If cot=False, responses are likely short VQA answers (less informative for OCR-v2).
    """
    if not cot:
        # Short answers: only disjointness and hierarchy checks are meaningful
        n = len(responses)
        if n == 0:
            return 1.0
        clean = sum(
            1 for r in responses
            if not check_hierarchy_violation(str(r)) and not check_disjointness_violation(str(r))
        )
        return clean / n
    return ocr_v2_detail(responses, ontology)["ocr_v2"]
