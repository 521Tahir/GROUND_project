#!/usr/bin/env python
"""Enrich the GROUND ontology with disjointness axioms derived from WordNet sibling
structure (ConceptNet/VG dumps are not available locally). Two concepts that share a
direct hypernym (parent) but neither subsumes the other are treated as DISJOINT — the
standard "sibling exclusivity" heuristic (dog vs cat under carnivore). This gives CRD
and the OCR metric real axioms to enforce, instead of the 6 hand-seeded pairs.

Usage: python tools/enrich_ontology.py --in data/ontology/ground_ontology_small.json \
       --out data/ontology/ground_ontology_enriched.json --max_per_parent 8 --cap 20000
"""
import argparse, json, random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/ontology/ground_ontology_small.json")
    ap.add_argument("--out", default="data/ontology/ground_ontology_enriched.json")
    ap.add_argument("--max_per_parent", type=int, default=8, help="max sibling disjoint pairs per parent")
    ap.add_argument("--cap", type=int, default=20000, help="global cap on new disjoint axioms")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    random.seed(args.seed)

    d = json.load(open(args.inp))
    concepts = d["concepts"]
    axioms = d["axioms"]
    cset = set(concepts)

    # children[parent] = list of concepts C with axiom C subsumes parent
    children = defaultdict(list)
    subs_pairs = set()
    for a in axioms:
        if a["kind"] == "subsumption" and a.get("tail"):
            children[a["tail"]].append(a["head"])
            subs_pairs.add((a["head"], a["tail"]))

    existing_disj = {(a["head"], a["tail"]) for a in axioms if a["kind"] == "disjoint"}
    existing_disj |= {(b, a) for (a, b) in existing_disj}

    # Generic parents that should NOT induce disjointness (too broad -> false constraints)
    BLACKLIST = {"entity", "object", "physical_entity", "abstraction", "whole", "thing",
                 "matter", "causal_agent", "artifact", "instrumentality", "substance"}

    new_disj = []
    for parent, kids in children.items():
        if parent in BLACKLIST:
            continue
        kids = sorted(set(kids))
        if len(kids) < 2:
            continue
        # candidate sibling pairs; skip if one subsumes the other or already disjoint
        pairs = []
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                a, b = kids[i], kids[j]
                if (a, b) in subs_pairs or (b, a) in subs_pairs:
                    continue
                if (a, b) in existing_disj:
                    continue
                pairs.append((a, b))
        random.shuffle(pairs)
        for a, b in pairs[: args.max_per_parent]:
            new_disj.append((a, b))
            existing_disj.add((a, b)); existing_disj.add((b, a))
        if len(new_disj) >= args.cap:
            break

    new_disj = new_disj[: args.cap]
    for a, b in new_disj:
        axioms.append({"kind": "disjoint", "head": a, "tail": b, "role": None, "weight": 1.0})

    d["axioms"] = axioms
    meta = d.get("metadata", {})
    meta["enriched"] = f"wordnet_sibling_disjoint:+{len(new_disj)}"
    d["metadata"] = meta
    json.dump(d, open(args.out, "w"), indent=2, ensure_ascii=False)

    from collections import Counter
    kinds = Counter(a["kind"] for a in axioms)
    print(f"Wrote {args.out}")
    print(f"  concepts={len(concepts)} axioms={len(axioms)} kinds={dict(kinds)}")
    print(f"  added {len(new_disj)} sibling-disjoint axioms (was {len(existing_disj)//2 - len(new_disj)} seeded)")


if __name__ == "__main__":
    main()
