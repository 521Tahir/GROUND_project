from __future__ import annotations

import gzip
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .utils import safe_str

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z_\-]{2,}")
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "what", "which", "where", "when",
    "does", "have", "there", "their", "about", "into", "image", "photo", "picture", "answer",
    "question", "choice", "choices", "yes", "no", "are", "is", "was", "were", "will", "can",
    "would", "should", "could", "you", "your", "its", "his", "her", "they", "them", "not",
}


@dataclass
class OntologyAxiom:
    kind: str
    head: str
    tail: Optional[str] = None
    role: Optional[str] = None
    weight: float = 1.0


@dataclass
class OntologyStore:
    concepts: List[str]
    axioms: List[OntologyAxiom] = field(default_factory=list)
    roles: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def concept_to_id(self) -> Dict[str, int]:
        return {c: i for i, c in enumerate(self.concepts)}

    @property
    def role_to_id(self) -> Dict[str, int]:
        return {r: i for i, r in enumerate(self.roles)}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "concepts": self.concepts,
            "roles": self.roles,
            "axioms": [asdict(a) for a in self.axioms],
            "metadata": self.metadata,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "OntologyStore":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        axioms = [OntologyAxiom(**a) for a in data.get("axioms", [])]
        return cls(
            concepts=list(data.get("concepts", [])),
            roles=list(data.get("roles", [])),
            axioms=axioms,
            metadata=dict(data.get("metadata", {})),
        )

    def ids_for(self, names: Sequence[str]) -> List[int]:
        c2i = self.concept_to_id
        return [c2i[n] for n in names if n in c2i]

    def axiom_tensors(self, device: torch.device | str = "cpu") -> Dict[str, torch.Tensor]:
        c2i = self.concept_to_id
        r2i = self.role_to_id
        subs: List[Tuple[int, int]] = []
        disj: List[Tuple[int, int]] = []
        roles: List[Tuple[int, int, int]] = []
        for ax in self.axioms:
            if ax.kind == "subsumption" and ax.head in c2i and ax.tail in c2i:
                subs.append((c2i[ax.head], c2i[ax.tail]))
            elif ax.kind == "disjoint" and ax.head in c2i and ax.tail in c2i:
                disj.append((c2i[ax.head], c2i[ax.tail]))
            elif ax.kind == "role" and ax.head in c2i and ax.tail in c2i and ax.role in r2i:
                roles.append((c2i[ax.head], r2i[ax.role], c2i[ax.tail]))
        def arr(xs: List[Tuple[int, ...]], width: int) -> torch.Tensor:
            if not xs:
                return torch.empty((0, width), dtype=torch.long, device=device)
            return torch.tensor(xs, dtype=torch.long, device=device)
        return {
            "subsumption": arr(subs, 2),
            "disjoint": arr(disj, 2),
            "role": arr(roles, 3),
        }

    def violation_matrix(self) -> torch.Tensor:
        n = len(self.concepts)
        mat = torch.zeros((n, n), dtype=torch.float32)
        c2i = self.concept_to_id
        for ax in self.axioms:
            if ax.kind == "disjoint" and ax.head in c2i and ax.tail in c2i:
                i, j = c2i[ax.head], c2i[ax.tail]
                mat[i, j] = float(ax.weight)
                mat[j, i] = float(ax.weight)
        return mat


def normalize_concept(text: str) -> str:
    text = text.strip().lower().replace(" ", "_").replace("-", "_")
    text = re.sub(r"[^a-z0-9_]+", "", text)
    return text.strip("_")


def extract_concepts_from_text(text: Any, max_tokens: int = 32) -> List[str]:
    raw = safe_str(text).lower()
    found: List[str] = []
    for token in _TOKEN_RE.findall(raw):
        token = normalize_concept(token)
        if len(token) < 3 or token in _STOP or token.isdigit():
            continue
        found.append(token)
        if len(found) >= max_tokens:
            break
    return found


def build_minimal_ontology(texts: Iterable[Any], max_concepts: int = 5000) -> OntologyStore:
    counts: Dict[str, int] = {}
    for text in texts:
        for c in extract_concepts_from_text(text):
            counts[c] = counts.get(c, 0) + 1
    concepts = [c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_concepts]]
    if "entity" not in concepts:
        concepts.insert(0, "entity")
    axioms: List[OntologyAxiom] = []
    for c in concepts:
        if c != "entity":
            axioms.append(OntologyAxiom(kind="subsumption", head=c, tail="entity", weight=0.2))
    # Conservative disjointness seed pairs; richer public sources can add many more.
    seed_disjoint = [
        ("animal", "vehicle"), ("person", "vehicle"), ("cat", "vehicle"),
        ("dog", "vehicle"), ("fruit", "tool"), ("indoor", "outdoor"),
        ("present", "absent"), ("true", "false"),
    ]
    concept_set = set(concepts)
    for a, b in seed_disjoint:
        if a in concept_set and b in concept_set:
            axioms.append(OntologyAxiom(kind="disjoint", head=a, tail=b, weight=1.0))
    return OntologyStore(
        concepts=concepts,
        axioms=axioms,
        roles=["related_to", "part_of", "located_in", "used_for", "has_attribute"],
        metadata={"builder": "minimal_text_induction", "max_concepts": max_concepts},
    )


def add_wordnet_axioms(store: OntologyStore, max_hypernyms_per_concept: int = 3) -> OntologyStore:
    try:
        from nltk.corpus import wordnet as wn
    except Exception:
        store.metadata["wordnet"] = "nltk_wordnet_unavailable"
        return store
    concepts = list(store.concepts)
    concept_set: Set[str] = set(concepts)
    axioms = list(store.axioms)
    for c in list(concepts):
        synsets = wn.synsets(c.replace("_", " "), pos=wn.NOUN)
        added = 0
        for syn in synsets[:2]:
            for hyp in syn.hypernyms():
                name = normalize_concept(hyp.lemmas()[0].name())
                if not name or name == c:
                    continue
                if name not in concept_set:
                    concepts.append(name)
                    concept_set.add(name)
                axioms.append(OntologyAxiom(kind="subsumption", head=c, tail=name, weight=1.0))
                added += 1
                if added >= max_hypernyms_per_concept:
                    break
            if added >= max_hypernyms_per_concept:
                break
    return OntologyStore(concepts=concepts, roles=store.roles, axioms=dedupe_axioms(axioms), metadata={**store.metadata, "wordnet": "added"})


def add_conceptnet_axioms(store: OntologyStore, conceptnet_assertions_path: Optional[str], max_edges: int = 50000) -> OntologyStore:
    if not conceptnet_assertions_path:
        store.metadata["conceptnet"] = "not_requested"
        return store
    path = Path(conceptnet_assertions_path)
    if not path.exists():
        store.metadata["conceptnet"] = f"missing:{path}"
        return store
    concepts = list(store.concepts)
    concept_set = set(concepts)
    roles = set(store.roles)
    axioms = list(store.axioms)
    opener = gzip.open if path.suffix == ".gz" else open
    seen = 0
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:  # type: ignore[arg-type]
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            rel = parts[1].split("/")[-1]
            start = parts[2].split("/")[-1]
            end = parts[3].split("/")[-1]
            start = normalize_concept(start)
            end = normalize_concept(end)
            if not start or not end:
                continue
            if start not in concept_set and end not in concept_set:
                continue
            for c in (start, end):
                if c not in concept_set:
                    concepts.append(c)
                    concept_set.add(c)
            role = normalize_concept(rel)
            roles.add(role)
            if role in {"isa", "is_a", "instanceof"}:
                axioms.append(OntologyAxiom(kind="subsumption", head=start, tail=end, weight=1.0))
            elif role in {"antonym", "distinctfrom", "notcapableof"}:
                axioms.append(OntologyAxiom(kind="disjoint", head=start, tail=end, weight=0.7))
            else:
                axioms.append(OntologyAxiom(kind="role", head=start, role=role, tail=end, weight=0.5))
            seen += 1
            if seen >= max_edges:
                break
    return OntologyStore(concepts=concepts, roles=sorted(roles), axioms=dedupe_axioms(axioms), metadata={**store.metadata, "conceptnet": f"added:{seen}"})


def add_visual_genome_schema(store: OntologyStore, vg_schema_path: Optional[str]) -> OntologyStore:
    if not vg_schema_path:
        store.metadata["visual_genome"] = "not_requested"
        return store
    path = Path(vg_schema_path)
    if not path.exists():
        store.metadata["visual_genome"] = f"missing:{path}"
        return store
    data = json.loads(path.read_text(encoding="utf-8"))
    concepts = list(store.concepts)
    concept_set = set(concepts)
    axioms = list(store.axioms)
    roles = set(store.roles)
    objects = data.get("objects") or data.get("object_classes") or []
    attrs = data.get("attributes") or []
    relations = data.get("relations") or data.get("predicates") or []
    for item in list(objects) + list(attrs):
        c = normalize_concept(str(item))
        if c and c not in concept_set:
            concepts.append(c)
            concept_set.add(c)
            axioms.append(OntologyAxiom(kind="subsumption", head=c, tail="entity", weight=0.2))
    for rel in relations:
        r = normalize_concept(str(rel))
        if r:
            roles.add(r)
    return OntologyStore(concepts=concepts, roles=sorted(roles), axioms=dedupe_axioms(axioms), metadata={**store.metadata, "visual_genome": "added"})


def dedupe_axioms(axioms: Iterable[OntologyAxiom]) -> List[OntologyAxiom]:
    seen: Set[Tuple[str, str, Optional[str], Optional[str]]] = set()
    out: List[OntologyAxiom] = []
    for ax in axioms:
        key = (ax.kind, ax.head, ax.tail, ax.role)
        if key in seen:
            continue
        seen.add(key)
        out.append(ax)
    return out


def build_token_concept_map(tokenizer: Any, store: OntologyStore, vocab_size: Optional[int] = None) -> torch.Tensor:
    if vocab_size is None:
        vocab_size = len(tokenizer)
    mapping = torch.full((int(vocab_size),), fill_value=-1, dtype=torch.long)
    for concept_id, concept in enumerate(store.concepts):
        variants = {concept, concept.replace("_", " ")}
        for variant in variants:
            try:
                ids = tokenizer.encode(variant, add_special_tokens=False)
            except Exception:
                ids = []
            for token_id in ids:
                if 0 <= int(token_id) < int(vocab_size):
                    mapping[int(token_id)] = concept_id
    return mapping


def concept_ids_from_text(text: str, store: OntologyStore) -> List[int]:
    c2i = store.concept_to_id
    return [c2i[c] for c in extract_concepts_from_text(text) if c in c2i]


def ontology_prompt_context(store: OntologyStore, query: str, max_axioms: int = 16) -> str:
    query_concepts = set(extract_concepts_from_text(query, max_tokens=32))
    hits: List[str] = []
    for ax in store.axioms:
        if ax.head in query_concepts or (ax.tail and ax.tail in query_concepts):
            if ax.kind == "subsumption" and ax.tail:
                hits.append(f"{ax.head} is a kind of {ax.tail}")
            elif ax.kind == "disjoint" and ax.tail:
                hits.append(f"{ax.head} and {ax.tail} cannot both be true")
            elif ax.kind == "role" and ax.tail and ax.role:
                hits.append(f"{ax.head} {ax.role} {ax.tail}")
        if len(hits) >= max_axioms:
            break
    if not hits:
        return ""
    return "Relevant ontology constraints:\n" + "\n".join(f"- {h}" for h in hits)
