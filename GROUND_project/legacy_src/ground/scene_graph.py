"""Scene-Graph Grounding (Component E).

Extracts lightweight (subject, predicate, object) triples from question/answer text
and maps them to ontology relations. These triples:
  1. Ground AGCA attention: visual tokens matching scene-graph objects get higher weight
  2. Provide training supervision: scene-graph consistency is a secondary loss signal
  3. Enrich the ontology subgraph with visual-relation edges

Implementation: rule-based SVO extractor using spacy (if available) with NLTK fallback.
No heavyweight scene-graph model required (ResNet+GCN would need separate training).

Usage:
    sg = SceneGraphExtractor()
    triples = sg.extract("A dog is sitting on a wooden floor")
    # [SceneTriple(subj='dog', pred='sitting on', obj='wooden floor', rel_type='locatedIn')]

    # Map to ontology relation IDs for supervision
    rel_ids = sg.map_to_ontology(triples, ontology_store)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from .ontology import OntologyStore


@dataclass
class SceneTriple:
    subj: str
    pred: str
    obj: str
    rel_type: str   # "locatedIn", "hasPart", "usedFor", "hasAttribute", "other"
    confidence: float = 1.0


# Relation keyword mapping (predicate → ontology role)
_PRED_TO_REL: List[Tuple[str, str]] = [
    (r"\b(?:in|inside|on top of|at|near|next to|beside|behind|in front of|above|below|under)\b", "locatedIn"),
    (r"\b(?:has|have|contains|with|holding|carrying|wearing|holding)\b", "hasPart"),
    (r"\b(?:used for|for|serves as|acts as|used to)\b", "usedFor"),
    (r"\b(?:made of|composed of|consists of|built from|constructed from)\b", "madeOf"),
    (r"\b(?:is|are|looks like|appears|seems)\b", "hasAttribute"),
    (r"\b(?:eating|drinking|consuming)\b", "usedFor"),
    (r"\b(?:sitting|standing|lying|walking|running|flying|swimming)\b", "locatedIn"),
]

# Visual content nouns (subject/object candidates)
_VISUAL_NOUNS = {
    "dog", "cat", "bird", "horse", "cow", "elephant", "bear", "zebra", "giraffe",
    "person", "man", "woman", "child", "boy", "girl", "people",
    "car", "truck", "bus", "bicycle", "motorcycle", "train", "airplane", "boat",
    "food", "pizza", "sandwich", "apple", "banana", "orange", "cake",
    "table", "chair", "sofa", "bed", "desk", "shelf", "door", "window",
    "ball", "book", "phone", "laptop", "camera", "bottle", "cup", "glass",
    "tree", "flower", "grass", "sky", "road", "water", "building", "house",
    "plate", "bowl", "fork", "knife", "spoon", "umbrella", "bag", "box",
}

_STOP_PRED = {"is", "are", "was", "were", "be", "been", "being", "a", "an", "the"}


def _classify_relation(pred: str) -> str:
    for pattern, rel_type in _PRED_TO_REL:
        if re.search(pattern, pred, re.IGNORECASE):
            return rel_type
    return "other"


@lru_cache(maxsize=None)
def _get_spacy():
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except Exception:
        return None


class SceneGraphExtractor:
    """Lightweight scene-graph extractor for VQA text."""

    def __init__(self) -> None:
        self._nlp = None  # lazy-loaded

    def _ensure_nlp(self):
        if self._nlp is None:
            self._nlp = _get_spacy()

    def _extract_spacy(self, text: str) -> List[SceneTriple]:
        """spaCy-based SVO extraction via dependency parse."""
        nlp = self._nlp
        if nlp is None:
            return []
        doc = nlp(text)
        triples = []
        for token in doc:
            if token.dep_ in ("ROOT", "relcl") and token.pos_ == "VERB":
                subj = next(
                    (c.text.lower() for c in token.children if c.dep_ in ("nsubj", "nsubjpass")),
                    None,
                )
                obj = next(
                    (c.text.lower() for c in token.children if c.dep_ in ("dobj", "attr", "pobj", "oprd")),
                    None,
                )
                if subj and obj:
                    pred = token.lemma_.lower()
                    # Try to include the preposition
                    prep = next((c.text.lower() for c in token.children if c.dep_ == "prep"), "")
                    full_pred = f"{pred} {prep}".strip() if prep else pred
                    rel_type = _classify_relation(full_pred)
                    triples.append(SceneTriple(
                        subj=subj, pred=full_pred, obj=obj,
                        rel_type=rel_type, confidence=0.9,
                    ))
        return triples

    def _extract_regex(self, text: str) -> List[SceneTriple]:
        """Rule-based SVO extraction (fallback when spaCy unavailable)."""
        triples = []
        words = text.lower().split()

        # Simple pattern: <visual_noun> <verb_phrase> <visual_noun_or_location>
        for i, w in enumerate(words):
            if w in _VISUAL_NOUNS:
                # Look for a predicate in the next 1-3 words
                for j in range(i + 1, min(i + 4, len(words))):
                    pred_words = words[i + 1:j + 1]
                    pred_str = " ".join(w for w in pred_words if w not in _STOP_PRED)
                    if not pred_str:
                        continue
                    # Look for an object after the predicate
                    for k in range(j + 1, min(j + 3, len(words))):
                        obj_candidate = words[k]
                        if obj_candidate in _VISUAL_NOUNS or len(obj_candidate) > 3:
                            rel_type = _classify_relation(pred_str)
                            triples.append(SceneTriple(
                                subj=w, pred=pred_str, obj=obj_candidate,
                                rel_type=rel_type, confidence=0.6,
                            ))
                            break
                    if triples:
                        break
        return triples[:5]   # cap at 5 triples per text

    def extract(self, text: str) -> List[SceneTriple]:
        """Extract scene-graph triples from text."""
        self._ensure_nlp()
        triples = self._extract_spacy(text)
        if not triples:
            triples = self._extract_regex(text)
        return triples

    def map_to_ontology(
        self,
        triples: List[SceneTriple],
        ontology: OntologyStore,
    ) -> List[Dict]:
        """Map scene triples to ontology concept IDs and role IDs."""
        c2i = ontology.concept_to_id
        r2i = ontology.role_to_id
        mapped = []
        for t in triples:
            s_id = c2i.get(t.subj)
            o_id = c2i.get(t.obj)
            r_id = r2i.get(t.rel_type)
            if s_id is not None and o_id is not None:
                mapped.append({
                    "subj_id": s_id,
                    "obj_id": o_id,
                    "rel_id": r_id,
                    "rel_type": t.rel_type,
                    "confidence": t.confidence,
                })
        return mapped

    def scene_graph_consistency_loss(
        self,
        triples: List[Dict],
        ontology_prior,   # GeometricOntologyPrior
    ) -> "torch.Tensor":
        """Compute consistency loss from scene-graph role constraints."""
        import torch
        if not triples:
            return torch.zeros((), requires_grad=True)

        total = torch.zeros(())
        for t in triples:
            s_id = t.get("subj_id")
            o_id = t.get("obj_id")
            if s_id is None or o_id is None:
                continue
            s_ids = torch.tensor([s_id])
            o_ids = torch.tensor([o_id])
            compat = ontology_prior.compatibility(s_ids, o_ids)
            # We want high compatibility for verified visual relations
            total = total + (1.0 - compat.mean()) * t.get("confidence", 1.0)

        return total / max(len(triples), 1)
