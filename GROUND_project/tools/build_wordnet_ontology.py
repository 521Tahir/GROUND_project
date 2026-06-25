#!/usr/bin/env python3
"""Build a clean WordNet-seeded ontology for GROUND v2.

Replaces the noisy text-induced ontology (stop-words as concepts) with a proper
5K-concept hierarchy from WordNet concrete/visual nouns + ConceptNet relations.
Adds SBERT embeddings for soft concept matching (component C).

Usage:
    python tools/build_wordnet_ontology.py \
        --out data/ontology/ground_ontology_v2.json \
        --embeddings data/ontology/concept_embeddings.pt \
        --n-concepts 5000
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch

# Visual-domain WordNet root synsets — concrete, grounded, relevant to VQA
_VISUAL_ROOTS = [
    "entity.n.01",
    "physical_entity.n.01",
    "object.n.01",
    "whole.n.02",
    "artifact.n.01",
    "living_thing.n.01",
    "organism.n.01",
    "animal.n.01",
    "plant.n.02",
    "person.n.01",
    "food.n.01",
    "vehicle.n.01",
    "clothing.n.01",
    "furniture.n.01",
    "instrumentality.n.03",
    "device.n.01",
    "structure.n.01",
    "location.n.01",
    "natural_object.n.01",
    "substance.n.01",
    "body_of_water.n.01",
    "sports_equipment.n.01",
    "electronic_equipment.n.01",
    "conveyance.n.03",
    "color.n.01",
    "attribute.n.02",
    "shape.n.02",
    "measure.n.02",
    "relation.n.01",
    "act.n.02",
]

# Hard disjoint pairs — ground truth from ontology
_DISJOINT_PAIRS = [
    ("animal.n.01", "artifact.n.01"),
    ("animal.n.01", "food.n.01"),
    ("plant.n.02", "animal.n.01"),
    ("vehicle.n.01", "living_thing.n.01"),
    ("location.n.01", "artifact.n.01"),
    ("person.n.01", "artifact.n.01"),
    ("person.n.01", "vehicle.n.01"),
    ("clothing.n.01", "food.n.01"),
    ("furniture.n.01", "food.n.01"),
    ("furniture.n.01", "vehicle.n.01"),
    ("color.n.01", "physical_entity.n.01"),
    ("attribute.n.02", "object.n.01"),
    ("domestic_animal.n.01", "wild_animal.n.01"),
    ("mammal.n.01", "bird.n.01"),
    ("mammal.n.01", "fish.n.01"),
    ("bird.n.01", "fish.n.01"),
    ("reptile.n.01", "bird.n.01"),
    ("insect.n.01", "mammal.n.01"),
    ("fruit.n.01", "vegetable.n.01"),
    ("weapon.n.01", "food.n.01"),
    ("building.n.01", "vehicle.n.01"),
    ("sport.n.01", "food.n.01"),
    ("electronic_equipment.n.01", "living_thing.n.01"),
]

# ObjectProperty roles
_ROLES = ["hasColor", "hasPart", "locatedIn", "usedFor", "madeOf"]


def build_ontology(
    n_concepts: int = 5000,
    min_depth: int = 0,
    max_depth: int = 10,
) -> Tuple[List[str], List[Dict], List[str]]:
    try:
        from nltk.corpus import wordnet as wn
    except ImportError:
        raise RuntimeError("Install nltk and download wordnet: nltk.download('wordnet')")

    # BFS from visual roots, collecting synsets by depth
    seen: Set[str] = set()
    concepts: List[str] = []  # synset.name()
    axioms: List[Dict] = []

    queue = [(wn.synset(r), 0) for r in _VISUAL_ROOTS if _safe_synset(wn, r)]
    while queue and len(concepts) < n_concepts:
        syn, depth = queue.pop(0)
        key = syn.name()
        if key in seen or depth > max_depth:
            continue
        seen.add(key)
        lemma = syn.lemmas()[0].name().replace("_", " ").lower()
        if lemma not in concepts:
            concepts.append(lemma)

        # Subsumption axioms: hyponyms
        for hypo in syn.hyponyms():
            if hypo.name() not in seen and len(concepts) < n_concepts:
                queue.append((hypo, depth + 1))

    # Deduplicate, keeping order
    seen_lemmas: Set[str] = set()
    clean: List[str] = []
    for c in concepts:
        if c not in seen_lemmas:
            seen_lemmas.add(c)
            clean.append(c)
    concepts = clean[:n_concepts]
    c2i = {c: i for i, c in enumerate(concepts)}

    # Build subsumption axioms from WordNet hypernym chains
    for r in _VISUAL_ROOTS:
        if not _safe_synset(wn, r):
            continue
        root_syn = wn.synset(r)
        root_lemma = root_syn.lemmas()[0].name().replace("_", " ").lower()
        for syn in root_syn.closure(lambda s: s.hyponyms()):
            child_lemma = syn.lemmas()[0].name().replace("_", " ").lower()
            for hyper in syn.hypernyms():
                parent_lemma = hyper.lemmas()[0].name().replace("_", " ").lower()
                if child_lemma in c2i and parent_lemma in c2i:
                    axioms.append({
                        "kind": "subsumption",
                        "head": child_lemma,
                        "tail": parent_lemma,
                        "role": None,
                        "weight": 1.0,
                    })
                    if len(axioms) >= 20000:
                        break
            if len(axioms) >= 20000:
                break

    # Disjointness axioms from hard pairs
    for (a_name, b_name) in _DISJOINT_PAIRS:
        if not _safe_synset(wn, a_name) or not _safe_synset(wn, b_name):
            continue
        a_syn = wn.synset(a_name)
        b_syn = wn.synset(b_name)
        a_l = a_syn.lemmas()[0].name().replace("_", " ").lower()
        b_l = b_syn.lemmas()[0].name().replace("_", " ").lower()
        if a_l in c2i and b_l in c2i:
            axioms.append({"kind": "disjoint", "head": a_l, "tail": b_l, "role": None, "weight": 1.0})
        # Also mark all hyponyms of A as disjoint with all hyponyms of B (up to 30 pairs)
        a_hypos = [s.lemmas()[0].name().replace("_", " ").lower() for s in a_syn.hyponyms()][:15]
        b_hypos = [s.lemmas()[0].name().replace("_", " ").lower() for s in b_syn.hyponyms()][:15]
        for ah in a_hypos:
            for bh in b_hypos:
                if ah in c2i and bh in c2i:
                    axioms.append({"kind": "disjoint", "head": ah, "tail": bh, "role": None, "weight": 0.8})

    # Role axioms: domain→range constraints
    role_axioms = [
        ("living thing", "hasColor", "color"),
        ("artifact", "madeOf", "substance"),
        ("vehicle", "hasPart", "device"),
        ("food", "madeOf", "substance"),
        ("animal", "locatedIn", "location"),
        ("plant", "locatedIn", "location"),
    ]
    for (dom, role, rng) in role_axioms:
        if dom in c2i and rng in c2i:
            axioms.append({"kind": "role", "head": dom, "tail": rng, "role": role, "weight": 1.0})

    # Deduplicate axioms
    seen_ax: Set[Tuple] = set()
    clean_ax = []
    for ax in axioms:
        key = (ax["kind"], ax["head"], ax["tail"], ax.get("role"))
        if key not in seen_ax:
            seen_ax.add(key)
            clean_ax.append(ax)
    axioms = clean_ax

    print(f"[ontology-v2] {len(concepts)} concepts, {len(axioms)} axioms")
    return concepts, axioms, _ROLES


def _safe_synset(wn, name: str):
    try:
        return wn.synset(name)
    except Exception:
        return None


def build_embeddings(concepts: List[str], model_name: str = "all-MiniLM-L6-v2") -> torch.Tensor:
    """Compute SBERT embeddings for all concept names."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise RuntimeError("Install sentence-transformers for concept embeddings")

    print(f"[embeddings] encoding {len(concepts)} concepts with {model_name} ...")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        concepts,
        batch_size=256,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_tensor=True,
    )
    return embeddings.float().cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/ontology/ground_ontology_v2.json")
    parser.add_argument("--embeddings", default="data/ontology/concept_embeddings_v2.pt")
    parser.add_argument("--n-concepts", type=int, default=5000)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--sbert-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    concepts, axioms, roles = build_ontology(
        n_concepts=args.n_concepts,
        max_depth=args.max_depth,
    )

    data = {
        "concepts": concepts,
        "roles": roles,
        "axioms": axioms,
        "metadata": {
            "version": "v2",
            "source": "wordnet",
            "n_concepts": len(concepts),
            "n_axioms": len(axioms),
            "sbert_model": args.sbert_model,
        },
    }
    with out_path.open("w") as f:
        json.dump(data, f, indent=2)
    print(f"[ontology-v2] saved → {out_path}")

    if not args.no_embeddings:
        emb_path = Path(args.embeddings)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        embeddings = build_embeddings(concepts, model_name=args.sbert_model)
        torch.save({"concepts": concepts, "embeddings": embeddings}, emb_path)
        print(f"[embeddings] saved {embeddings.shape} → {emb_path}")


if __name__ == "__main__":
    main()
