"""T-Box induction — METHODOLOGY v2.0.0 §2 (E01).

Sources (each optional except WordNet; the compiled meta records which were
actually used so Table I can report per-source contributions):
  - WordNet: taxonomic spine (subsumption), visually-plausible noun concepts,
    part-meronym role axioms (hasPart), depth-3 subtree partition.
  - Visual Genome objects.json: restricts the concept vocabulary to visually
    realizable names, supplies object co-occurrence for disjointness
    filtering (θ_dj), and attribute-based role signatures.
  - ConceptNet: relational breadth (UsedFor/AtLocation/PartOf → roles) and
    Antonym/DistinctFrom disjointness candidates.

Disjointness derivation: sibling concepts under a shared parent whose VG
within-image co-occurrence is below θ_dj (or, without VG, siblings under
curated sortal roots). A 500-pair sample is exported for the manual audit.

Usage:
  python -m ground.ontology.build --out $GROUND_DATA/ontology \
      --n-concepts 30000 --theta-dj 0.02 --seed 0
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .store import TBox

ROLES = ["hasPart", "usedFor", "atLocation", "madeOf", "hasAttribute"]

# Sortal roots whose distinct subtrees are disjointness candidates.
SORTAL_ROOTS = [
    "animal.n.01", "plant.n.02", "person.n.01", "artifact.n.01",
    "food.n.01", "food.n.02", "location.n.01", "body_part.n.01",
    "substance.n.01", "natural_object.n.01",
]
# Root pairs excluded from disjointness (systematic overlap).
NON_DISJOINT = {frozenset(p) for p in [
    ("food.n.01", "substance.n.01"), ("food.n.02", "substance.n.01"),
    ("food.n.01", "plant.n.02"), ("food.n.02", "plant.n.02"),
    ("food.n.01", "animal.n.01"), ("food.n.02", "animal.n.01"),
    ("artifact.n.01", "location.n.01"),
    ("natural_object.n.01", "plant.n.02"),
    ("natural_object.n.01", "body_part.n.01"),
    ("substance.n.01", "natural_object.n.01"),
    ("food.n.01", "natural_object.n.01"), ("food.n.02", "natural_object.n.01"),
    ("body_part.n.01", "animal.n.01"), ("body_part.n.01", "person.n.01"),
]}


def lemma_name(syn) -> str:
    return syn.lemmas()[0].name().replace("_", " ").lower()


def load_vg_names(src_dir: Path) -> Optional[collections.Counter]:
    """Object-name frequencies and per-image name sets from VG objects.json."""
    z = src_dir / "objects.json.zip"
    if not z.exists():
        return None
    counts: collections.Counter = collections.Counter()
    cooc: collections.Counter = collections.Counter()
    with zipfile.ZipFile(z) as zf:
        with zf.open(zf.namelist()[0]) as f:
            data = json.load(f)
    per_image_sets = []
    for img in data:
        names = set()
        for obj in img.get("objects", []):
            for n in obj.get("names", []):
                n = n.strip().lower()
                if n:
                    names.add(n)
                    counts[n] += 1
        per_image_sets.append(names)
    for names in per_image_sets:
        for a in names:
            for b in names:
                if a < b:
                    cooc[(a, b)] += 1
    load_vg_names.cooc = cooc  # attach for reuse
    return counts


def load_conceptnet_edges(src_dir: Path, vocab: Set[str]
                          ) -> Optional[Dict[str, List[Tuple[str, str]]]]:
    """English edges among vocab terms for role + disjointness candidates."""
    g = src_dir / "conceptnet-assertions-5.7.0.csv.gz"
    if not g.exists():
        return None
    rel_map = {"/r/UsedFor": "usedFor", "/r/AtLocation": "atLocation",
               "/r/PartOf": "hasPart", "/r/MadeOf": "madeOf"}
    out: Dict[str, List[Tuple[str, str]]] = {v: [] for v in
                                             list(rel_map.values()) + ["distinct"]}

    def term(uri: str) -> Optional[str]:
        if not uri.startswith("/c/en/"):
            return None
        return uri.split("/")[3].replace("_", " ")

    min_weight = 2.0   # ConceptNet weight 1.0 = single assertion; ≥2 is
    #                    multiply-attested — the curated/corroborated subset.
    with gzip.open(g, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            rel, a_uri, b_uri = parts[1], parts[2], parts[3]
            a, b = term(a_uri), term(b_uri)
            if not a or not b or a not in vocab or b not in vocab:
                continue
            try:
                if json.loads(parts[4]).get("weight", 1.0) < min_weight:
                    continue
            except Exception:
                continue
            if rel in rel_map:
                out[rel_map[rel]].append((a, b))
            elif rel in ("/r/Antonym", "/r/DistinctFrom"):
                out["distinct"].append((a, b))
    return out


# v2.3: names whose several WordNet senses share one lemma but are one visual
# category ("food": nutrient food.n.01 ∪ solid food food.n.02) — the concept
# accepts hyponyms of every listed sense.
MERGED_SENSES = {"food": ("food.n.01", "food.n.02"), "appliance": ("appliance.n.01", "appliance.n.02")}


def build(n_concepts: int = 30000, theta_dj: float = 0.02, seed: int = 0,
          src_dir: Optional[Path] = None, sense_map: Optional[str] = None, audit_pairs: int = 500
          ) -> Tuple[TBox, List[Tuple[str, str]]]:
    from nltk.corpus import wordnet as wn
    rng = random.Random(seed)
    src_dir = src_dir or Path(".")

    vg_counts = load_vg_names(src_dir)
    vg_cooc = getattr(load_vg_names, "cooc", None)

    # -- concept vocabulary: physical-entity nouns, VG-filtered if available
    phys = wn.synset("physical_entity.n.01")
    # v2.3 forced senses for the benchmark vocabulary (data/coco_wordnet_map.json)
    forced: Dict[str, "wn.synset"] = {}
    if sense_map:
        sm = json.load(open(sense_map))
        for nm, sn in {**sm.get("anchors", {}), **sm["map"]}.items():
            forced[nm.strip().lower()] = wn.synset(sn)
    obj_root = wn.synset("object.n.01")
    food_roots = {wn.synset("food.n.01"), wn.synset("food.n.02")}
    abstract_keep = {wn.synset(s) for s in
                     ("color.n.01", "shape.n.02", "attribute.n.02")}
    cand = []
    for syn in wn.all_synsets("n"):
        paths = syn.hypernym_paths()
        anc = {s for p in paths for s in p}
        if phys in anc or (anc & abstract_keep):
            name = lemma_name(syn)
            freq = vg_counts.get(name, 0) if vg_counts else 1
            depth = min(len(p) for p in paths)
            # v2.1 sense selection: several synsets share a lemma ("dog" =
            # canine / fellow / andiron ...). VG frequency is keyed by NAME so
            # all senses tie, and the old depth tie-break handed the name to
            # the shallowest, i.e. usually WRONG, sense (dog ⊑ chap, horse ⊑
            # gymnastic apparatus, bird ⊑ meat). Tie-break by WordNet sense
            # frequency (tagged lemma counts) and then sense number instead.
            sense_count = sum(l.count() for l in syn.lemmas())
            sense_idx = int(syn.name().rsplit(".", 1)[-1])
            # v2.3 visual-sortal preference: a sense that is a physical OBJECT
            # (or food) outranks a substance/location/abstract sense of the
            # same name — the vocabulary denotes things that appear in images
            obj_like = int(obj_root in anc or bool(anc & food_roots))
            cand.append((syn, name, freq, depth, sense_count, sense_idx, obj_like))
    # v2.3 forced senses: the benchmark name takes exactly its mapped synset
    for nm, syn in forced.items():
        freq = vg_counts.get(nm, 0) if vg_counts else 1
        cand = [t for t in cand if t[1] != nm]
        cand.append((syn, nm, freq, 0, 10 ** 9, 0, 1))
    # rank: VG frequency desc, object-like sense, most frequent sense, sense
    # number, then shallower depth
    cand.sort(key=lambda t: (-t[2], -t[6], -t[4], t[5], t[3]))
    seen: Set[str] = set()
    chosen = []
    for syn, name, freq, depth, _, _, _ in cand:
        if name in seen:
            continue
        seen.add(name)
        chosen.append((syn, name))
        if len(chosen) >= n_concepts:
            break
    concepts = [n for _, n in chosen]
    syn_of = {n: s for s, n in chosen}
    protect_names = sorted(n for n in forced if n in syn_of)   # benchmark + anchors
    c2i = {n: i for i, n in enumerate(concepts)}
    senses_of = {n: {s} for n, s in syn_of.items()}
    for n, sns in MERGED_SENSES.items():
        if n in senses_of:
            senses_of[n] |= {wn.synset(x) for x in sns}
    # (a general same-sortal sense union was tried and rejected: it chains a
    # name's hyponyms through the OTHER sense's parents — furniture ⊑
    # furnishing(n.01) while furnishing's chosen sense n.02 ⊑ clothing.)

    # -- subsumption from hypernym edges within the vocabulary (skip-level
    #    to the nearest in-vocab ancestor)
    sub: Set[Tuple[int, int]] = set()
    for name, syn in syn_of.items():
        # v2.2: ONE edge per synset, from its primary hypernym path (WordNet's
        # first). Adding an edge per path made multi-inheritance nodes (sky,
        # grass, building, person) inherit from two declared-disjoint sortal
        # roots: 11,148/30,000 concepts were unsatisfiable on v2.1. A tree
        # keeps sortal disjointness consistent by construction.
        # v2.3: EVERY hypernym path contributes its nearest in-vocab ancestor
        # (WordNet multiple inheritance is form ∨ function: edible fruit is a
        # fruit AND produce/food; wheeled vehicle a container AND a vehicle).
        # v2.2 kept WordNet's first path only, which is often the non-sortal
        # one. Unsatisfiability from sortal disjointness is resolved in
        # TBox.validate() (drops the offending declared pair).
        for path in syn.hypernym_paths():
            for anc in reversed(path[:-1]):
                an = lemma_name(anc)
                # v2.1: connect to the in-vocab ancestor only if the concept
                # carrying that name IS this synset (no cross-sense edges;
                # v2.3: or one of its merged senses)
                if an in c2i and an != name and anc in senses_of[an]:
                    sub.add((c2i[name], c2i[an]))
                    break

    # -- subtree partition at depth 3 (curvature groups)
    def subtree_key(syn) -> str:
        path = max(syn.hypernym_paths(), key=len)
        return path[min(3, len(path) - 1)].name()

    keys = sorted({subtree_key(s) for s in syn_of.values()})
    key_id = {k: i % 32 for i, k in enumerate(keys)}          # fold into S=32
    subtree_of = [key_id[subtree_key(syn_of[c])] for c in concepts]

    # -- roles: WordNet part-meronyms (+ ConceptNet later)
    role_ax: Set[Tuple[int, int, int]] = set()
    r2i = {r: i for i, r in enumerate(ROLES)}
    for name, syn in syn_of.items():
        for mer in syn.part_meronyms():
            mn = lemma_name(mer)
            if mn in c2i:
                role_ax.add((c2i[name], r2i["hasPart"], c2i[mn]))

    cn = load_conceptnet_edges(src_dir, set(concepts))
    cn_disj: List[Tuple[str, str]] = []
    if cn:
        for rname in ("usedFor", "atLocation", "hasPart", "madeOf"):
            for a, b in cn[rname]:
                role_ax.add((c2i[a], r2i[rname], c2i[b]))
        cn_disj = cn["distinct"]

    # -- disjointness candidates: sortal-root subtree pairs + siblings,
    #    filtered by VG co-occurrence when available
    root_syn = {r: wn.synset(r) for r in SORTAL_ROOTS}

    def sortal_of(syn) -> Optional[str]:
        anc = {s for p in syn.hypernym_paths() for s in p}
        for r, rs in root_syn.items():
            if rs in anc:
                return r
        return None

    sortal = {c: sortal_of(syn_of[c]) for c in concepts}
    person_root = wn.synset("person.n.01")

    def wn_related(sa, sb) -> bool:
        """Full-WordNet ancestor/descendant relation between two synsets
        (the in-vocab skip-level closure misses these → 'loaf|baked goods')."""
        anc_a = {s for p in sa.hypernym_paths() for s in p}
        anc_b = {s for p in sb.hypernym_paths() for s in p}
        return sb in anc_a or sa in anc_b

    def is_person_role(syn) -> bool:
        """Person subtypes are non-rigid roles (flier|passenger co-instantiate);
        exclude them from sibling disjointness derivation."""
        return person_root in {s for p in syn.hypernym_paths() for s in p}

    disj: Set[Tuple[int, int]] = set()
    # root-level axioms between disjoint sortal pairs
    roots_in_vocab = {r: c2i[lemma_name(root_syn[r])]
                      for r in SORTAL_ROOTS if lemma_name(root_syn[r]) in c2i}
    for i, a in enumerate(SORTAL_ROOTS):
        for b in SORTAL_ROOTS[i + 1:]:
            if frozenset((a, b)) in NON_DISJOINT:
                continue
            if a in roots_in_vocab and b in roots_in_vocab:
                disj.add((roots_in_vocab[a], roots_in_vocab[b]))
    # sibling-level candidates with co-occurrence filter
    children: Dict[int, List[int]] = {}
    for h, t in sub:
        children.setdefault(t, []).append(h)
    audit_pool: List[Tuple[str, str]] = []
    for parent, kids in children.items():
        if len(kids) < 2 or len(kids) > 60:
            continue
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                a, b = concepts[kids[i]], concepts[kids[j]]
                sa, sb = syn_of[a], syn_of[b]
                if wn_related(sa, sb) or is_person_role(sa) or is_person_role(sb):
                    continue
                if vg_cooc is not None and vg_counts is not None:
                    ca, cb = vg_counts.get(a, 0), vg_counts.get(b, 0)
                    if min(ca, cb) < 5:
                        continue
                    co = vg_cooc.get((min(a, b), max(a, b)), 0)
                    if co / max(min(ca, cb), 1) > theta_dj:
                        continue
                else:
                    # without VG: only siblings under DIFFERENT sortal roots
                    # or leaf-siblings with distinct WordNet lexnames
                    if sortal[a] == sortal[b] and \
                            syn_of[a].lexname() == syn_of[b].lexname():
                        continue
                disj.add((min(kids[i], kids[j]), max(kids[i], kids[j])))
                audit_pool.append((a, b))
    for a, b in cn_disj:
        disj.add((min(c2i[a], c2i[b]), max(c2i[a], c2i[b])))
        audit_pool.append((a, b))

    tbox = TBox(concepts, ROLES, sorted(sub), sorted(disj), sorted(role_ax),
                subtree_of,
                {"sources": {"wordnet": True, "vg": vg_counts is not None,
                             "conceptnet": cn is not None},
                 "theta_dj": theta_dj, "n_requested": n_concepts, "seed": seed,
                 "protect_names": protect_names})
    rng.shuffle(audit_pool)
    return tbox, audit_pool[:audit_pairs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src-dir", default=None)
    ap.add_argument("--n-concepts", type=int, default=30000)
    ap.add_argument("--theta-dj", type=float, default=0.02)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sense-map", default=os.path.join(os.environ.get("GROUND_ROOT", "."),
                                                        "data", "coco_wordnet_map.json"))
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tbox, audit = build(args.n_concepts, args.theta_dj, args.seed,
                        Path(args.src_dir) if args.src_dir else None,
                        sense_map=args.sense_map if os.path.exists(args.sense_map) else None)
    counts = tbox.validate()
    train, held = tbox.split_holdout(args.holdout_frac, args.seed)
    tbox.save(out / "tbox_full.json")
    train.save(out / "tbox_train.json")
    held.save(out / "tbox_held.json")
    (out / "disjointness_audit_sample.json").write_text(json.dumps(audit, indent=1))
    stats = {"concepts": len(tbox.concepts), **counts,
             "train": {k: len(getattr(train, k)) for k in ("sub", "disj", "role_ax")},
             "held": {k: len(getattr(held, k)) for k in ("sub", "disj", "role_ax")},
             "sources": tbox.meta["sources"]}
    (out / "table1_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
