#!/usr/bin/env python
"""Build a CLEAN, high-precision ontology for faithful GROUND.

Disjointness is the axiom type CRD/ℒcons actually enforce, so it must be PRECISE
(false disjoints hurt accuracy, as the noisy WordNet-sibling enrichment showed). Sources:
  1. WordNet noun hypernyms  -> subsumption (kept from the base ontology)
  2. WordNet antonyms        -> disjointness (truly mutually exclusive: open/closed, ...)
  3. A small curated set of top-level disjoint categories (animal/vehicle, indoor/outdoor,
     present/absent, yes/no, true/false, ...) + their descendants via the hypernym graph.

High precision over recall: a few hundred CORRECT disjoint pairs beats thousands of noisy ones.
Usage: python tools/build_clean_ontology.py --inp data/ontology/ground_ontology_small.json \
       --out data/ontology/ground_ontology_clean.json
"""
import argparse, json
from collections import defaultdict


CURATED_DISJOINT = [
    ("animal", "vehicle"), ("animal", "plant"), ("person", "vehicle"),
    ("indoor", "outdoor"), ("present", "absent"), ("yes", "no"),
    ("true", "false"), ("open", "closed"), ("day", "night"),
    ("male", "female"), ("left", "right"), ("up", "down"),
    ("hot", "cold"), ("wet", "dry"), ("big", "small"),
    ("food", "vehicle"), ("furniture", "animal"), ("clothing", "food"),
    ("liquid", "solid"), ("natural", "artificial"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/ontology/ground_ontology_small.json")
    ap.add_argument("--out", default="data/ontology/ground_ontology_clean.json")
    args = ap.parse_args()

    d = json.load(open(args.inp))
    concepts = list(d["concepts"]); cset = set(concepts)
    axioms = [a for a in d["axioms"] if a["kind"] != "disjoint"]  # keep subsumption/role
    have = {(a["head"], a["tail"]) for a in axioms if a["kind"] == "subsumption"}

    # children index for propagating curated disjointness down the hierarchy
    children = defaultdict(list)
    for a in axioms:
        if a["kind"] == "subsumption" and a.get("tail"):
            children[a["tail"]].append(a["head"])

    def descendants(c, depth=2):
        out, frontier = set(), [c]
        for _ in range(depth):
            nxt = []
            for x in frontier:
                for ch in children.get(x, []):
                    if ch not in out:
                        out.add(ch); nxt.append(ch)
            frontier = nxt
        return out

    disj = set()
    # 1) curated pairs + their descendants (cross-product, capped)
    for a, b in CURATED_DISJOINT:
        A = ({a} | descendants(a)) & cset
        B = ({b} | descendants(b)) & cset
        for x in list(A)[:30]:
            for y in list(B)[:30]:
                if x != y and (x, y) not in have and (y, x) not in have:
                    disj.add(tuple(sorted((x, y))))

    # 2) WordNet antonyms among our concepts
    try:
        from nltk.corpus import wordnet as wn
        for c in concepts:
            for syn in wn.synsets(c.replace("_", " "))[:2]:
                for lemma in syn.lemmas():
                    for ant in lemma.antonyms():
                        name = ant.name().lower().replace(" ", "_")
                        if name in cset and name != c:
                            disj.add(tuple(sorted((c, name))))
    except Exception as e:
        print("[warn] wordnet antonyms skipped:", e)

    for a, b in sorted(disj):
        axioms.append({"kind": "disjoint", "head": a, "tail": b, "role": None, "weight": 1.0})

    d["axioms"] = axioms
    d["metadata"] = {**d.get("metadata", {}),
                     "builder": "clean_highprecision", "disjoint_count": len(disj)}
    json.dump(d, open(args.out, "w"), indent=2, ensure_ascii=False)
    from collections import Counter
    print(f"Wrote {args.out}")
    print(f"  concepts={len(concepts)} axioms={len(axioms)} kinds={dict(Counter(a['kind'] for a in axioms))}")
    print(f"  clean disjoint pairs: {len(disj)}")


if __name__ == "__main__":
    main()
