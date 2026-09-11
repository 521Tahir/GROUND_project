"""KG/Ontology-RAG baseline (Baek et al., KAPING-style, [13]): retrieve
knowledge triples relevant to the question, VERBALIZE them, and prepend
them to the prompt — the model itself is untouched (zero-shot prompting).

Faithful adaptation to this study: the knowledge source is the SAME
compiled T-Box GROUND uses (so the comparison isolates the injection
mechanism, not the knowledge). Retrieval: entity-match the question text
against the concept lexicon (longest-match, same PhraseMatcher the rest
of the study uses), collect each matched concept's axioms, rank triples
by matched-token overlap, keep top-K (default 10, KAPING's k). No
retriever model is available on this cluster; lexical ranking is recorded
as the deviation in the manifest.

Verbalization:  C ⊑ D          → "{C} is a kind of {D}."
                C ⊓ D ⊑ ⊥      → "{C} and {D} are different things."
                C ⊑ ∃r.D       → "{C} {r} {D}."
"""
from __future__ import annotations

import os
from typing import List

DEFAULT_TBOX = os.path.join(
    os.environ.get("GROUND_DATA", "/ceph_data/tahirahmad/GROUND_v2/data"),
    "ontology", "tbox_train.json")

TEMPLATE = ("Below are facts that might be relevant to answer the "
            "question:\n{facts}\n\n{prompt}")


class KgRagQwen:
    """Harness-compatible: generate(image, prompt, max_new_tokens)."""

    def __init__(self, device: str = "cuda:0", top_k: int = 10,
                 tbox_path: str = DEFAULT_TBOX):
        from ..models.wrapper import VLM
        from ..ontology.store import TBox
        from ..eval.extractor import PhraseMatcher, _norm_words
        self.base = VLM("qwen2_5_vl_7b", device=device)
        self.tok = self.base.tok
        self.device = device
        self.top_k = top_k
        self.tb = TBox.load(tbox_path)
        self.matcher = PhraseMatcher(self.tb.concepts)
        self._norm = _norm_words
        # concept -> verbalized triples, built lazily per concept
        self._by_concept = {}
        self._index()

    def _index(self):
        by = {}
        C, R = self.tb.concepts, self.tb.roles
        for c, d in self.tb.sub:
            by.setdefault(c, []).append(f"{C[c]} is a kind of {C[d]}.")
            by.setdefault(d, []).append(f"{C[c]} is a kind of {C[d]}.")
        for c, d in self.tb.disj:
            by.setdefault(c, []).append(
                f"{C[c]} and {C[d]} are different things.")
            by.setdefault(d, []).append(
                f"{C[c]} and {C[d]} are different things.")
        for c, r, d in self.tb.role_ax:
            by.setdefault(c, []).append(f"{C[c]} {R[r]} {C[d]}.")
            by.setdefault(d, []).append(f"{C[c]} {R[r]} {C[d]}.")
        self._by_concept = by

    def _facts(self, prompt: str) -> List[str]:
        words = self._norm(prompt)
        hits = self.matcher.find(words)
        qset = set(words)
        cand = {}
        for _, _, cid in hits:
            for t in self._by_concept.get(cid, []):
                # rank a triple by its token overlap with the question
                ov = len(set(self._norm(t)) & qset)
                if t not in cand or ov > cand[t]:
                    cand[t] = ov
        ranked = sorted(cand.items(), key=lambda kv: -kv[1])
        return [t for t, _ in ranked[: self.top_k]]

    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        facts = self._facts(prompt)
        if facts:
            prompt = TEMPLATE.format(facts="\n".join(facts), prompt=prompt)
        return self.base.generate(image, prompt,
                                  max_new_tokens=max_new_tokens)
