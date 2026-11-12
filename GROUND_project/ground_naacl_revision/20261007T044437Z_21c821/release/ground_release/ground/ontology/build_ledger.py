"""Table 1 candidate-axiom LEDGER — instrumented re-run of ground/ontology/build.py.

Reproduces the v23c build (same code path, same seed) while recording, for every unique
deduplicated candidate axiom, which generator proposed it and the mutually exclusive FINAL
decision:
  accepted            — in the frozen T-Box after TBox.validate()
  rejected_semantic   — failed a meaning/scope/evidential admission filter (sense mismatch,
                        WordNet-related siblings, person-role siblings, VG min-count < 5,
                        VG co-occurrence > theta_dj, ConceptNet weight < 2, curated
                        NON_DISJOINT root pair)
  rejected_coherence  — admitted by the filters but dropped by TBox.validate()
                        (inconsistent / unsatisfiable-concept disjointness)
  unresolved          — never: no human review stage existed (see NOTE)
NOTE: the v23c pipeline had NO human semantic review; every "semantic" decision is an
automated filter. This ledger reports that honestly; it does not fabricate reviews.
Usage: python -m ground.ontology.build_ledger --out <dir> --src-dir $GROUND_DATA/ontology_sources
"""
from __future__ import annotations
import argparse, collections, gzip, json, os, random
from pathlib import Path
from typing import Dict, List, Set, Tuple
from .store import TBox
from .build import (ROLES, SORTAL_ROOTS, NON_DISJOINT, MERGED_SENSES, lemma_name, load_vg_names)


def load_conceptnet_edges_ledger(src_dir: Path, vocab: Set[str]):
    g = src_dir / "conceptnet-assertions-5.7.0.csv.gz"
    if not g.exists():
        return None, None
    rel_map = {"/r/UsedFor": "usedFor", "/r/AtLocation": "atLocation", "/r/PartOf": "hasPart", "/r/MadeOf": "madeOf"}
    out = {v: [] for v in list(rel_map.values()) + ["distinct"]}
    low = {v: [] for v in list(rel_map.values()) + ["distinct"]}
    def term(uri):
        if not uri.startswith("/c/en/"): return None
        return uri.split("/")[3].replace("_", " ")
    with gzip.open(g, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.split("\t")
            if len(parts) < 5: continue
            rel, a_uri, b_uri = parts[1], parts[2], parts[3]
            a, b = term(a_uri), term(b_uri)
            if not a or not b or a not in vocab or b not in vocab: continue
            try: w = json.loads(parts[4]).get("weight", 1.0)
            except Exception: continue
            key = rel_map.get(rel) if rel in rel_map else ("distinct" if rel in ("/r/Antonym", "/r/DistinctFrom") else None)
            if key is None: continue
            (out if w >= 2.0 else low)[key].append((a, b))
    return out, low


def build_ledger(n_concepts, theta_dj, seed, src_dir, sense_map, audit_pairs=500):
    from nltk.corpus import wordnet as wn
    rng = random.Random(seed)
    L = {"sub": collections.defaultdict(set), "disj": collections.defaultdict(set), "role": collections.defaultdict(set)}
    vg_counts = load_vg_names(src_dir); vg_cooc = getattr(load_vg_names, "cooc", None)
    phys = wn.synset("physical_entity.n.01")
    forced = {}
    if sense_map:
        sm = json.load(open(sense_map))
        for nm, sn in {**sm.get("anchors", {}), **sm["map"]}.items(): forced[nm.strip().lower()] = wn.synset(sn)
    obj_root = wn.synset("object.n.01"); food_roots = {wn.synset("food.n.01"), wn.synset("food.n.02")}
    abstract_keep = {wn.synset(s) for s in ("color.n.01", "shape.n.02", "attribute.n.02")}
    cand = []
    for syn in wn.all_synsets("n"):
        paths = syn.hypernym_paths(); anc = {s for p in paths for s in p}
        if phys in anc or (anc & abstract_keep):
            name = lemma_name(syn); freq = vg_counts.get(name, 0) if vg_counts else 1
            depth = min(len(p) for p in paths); sense_count = sum(l.count() for l in syn.lemmas())
            sense_idx = int(syn.name().rsplit(".", 1)[-1]); obj_like = int(obj_root in anc or bool(anc & food_roots))
            cand.append((syn, name, freq, depth, sense_count, sense_idx, obj_like))
    for nm, syn in forced.items():
        freq = vg_counts.get(nm, 0) if vg_counts else 1
        cand = [t for t in cand if t[1] != nm]; cand.append((syn, nm, freq, 0, 10 ** 9, 0, 1))
    cand.sort(key=lambda t: (-t[2], -t[6], -t[4], t[5], t[3]))
    seen, chosen = set(), []
    for syn, name, *_ in cand:
        if name in seen: continue
        seen.add(name); chosen.append((syn, name))
        if len(chosen) >= n_concepts: break
    concepts = [n for _, n in chosen]; syn_of = {n: s for s, n in chosen}
    protect_names = sorted(n for n in forced if n in syn_of); c2i = {n: i for i, n in enumerate(concepts)}
    senses_of = {n: {s} for n, s in syn_of.items()}
    for n, sns in MERGED_SENSES.items():
        if n in senses_of: senses_of[n] |= {wn.synset(x) for x in sns}
    sub: Set[Tuple[int, int]] = set()
    for name, syn in syn_of.items():
        for path in syn.hypernym_paths():
            for anc in reversed(path[:-1]):
                an = lemma_name(anc)
                if an in c2i and an != name:
                    pair = (c2i[name], c2i[an]); L["sub"]["proposed_wordnet_hypernym"].add(pair)
                    if anc in senses_of[an]:
                        sub.add(pair); break
                    L["sub"]["rej_sense_mismatch"].add(pair)
    L["sub"]["accepted_pre_validate"] = set(sub)
    def subtree_key(syn):
        path = max(syn.hypernym_paths(), key=len); return path[min(3, len(path) - 1)].name()
    keys = sorted({subtree_key(s) for s in syn_of.values()}); key_id = {k: i % 32 for i, k in enumerate(keys)}
    subtree_of = [key_id[subtree_key(syn_of[c])] for c in concepts]
    role_ax: Set[Tuple[int, int, int]] = set(); r2i = {r: i for i, r in enumerate(ROLES)}
    for name, syn in syn_of.items():
        for mer in syn.part_meronyms():
            mn = lemma_name(mer)
            if mn in c2i:
                t = (c2i[name], r2i["hasPart"], c2i[mn]); role_ax.add(t); L["role"]["proposed_wordnet_meronym"].add(t)
    cn, cn_low = load_conceptnet_edges_ledger(src_dir, set(concepts))
    cn_disj: List[Tuple[str, str]] = []
    if cn:
        for rname in ("usedFor", "atLocation", "hasPart", "madeOf"):
            for a, b in cn[rname]:
                t = (c2i[a], r2i[rname], c2i[b]); role_ax.add(t); L["role"]["proposed_conceptnet_w>=2"].add(t)
            for a, b in cn_low[rname]:
                t = (c2i[a], r2i[rname], c2i[b]); L["role"]["proposed_conceptnet_w<2"].add(t); L["role"]["rej_conceptnet_weight<2"].add(t)
        cn_disj = cn["distinct"]
        for a, b in cn_low["distinct"]:
            p = (min(c2i[a], c2i[b]), max(c2i[a], c2i[b])); L["disj"]["proposed_conceptnet_distinct_w<2"].add(p); L["disj"]["rej_conceptnet_weight<2"].add(p)
    L["role"]["accepted_pre_validate"] = set(role_ax)
    root_syn = {r: wn.synset(r) for r in SORTAL_ROOTS}
    def sortal_of(syn):
        anc = {s for p in syn.hypernym_paths() for s in p}
        for r, rs in root_syn.items():
            if rs in anc: return r
        return None
    sortal = {c: sortal_of(syn_of[c]) for c in concepts}; person_root = wn.synset("person.n.01")
    def wn_related(sa, sb):
        anc_a = {s for p in sa.hypernym_paths() for s in p}; anc_b = {s for p in sb.hypernym_paths() for s in p}
        return sb in anc_a or sa in anc_b
    def is_person_role(syn): return person_root in {s for p in syn.hypernym_paths() for s in p}
    disj: Set[Tuple[int, int]] = set()
    roots_in_vocab = {r: c2i[lemma_name(root_syn[r])] for r in SORTAL_ROOTS if lemma_name(root_syn[r]) in c2i}
    for i, a in enumerate(SORTAL_ROOTS):
        for b in SORTAL_ROOTS[i + 1:]:
            if a in roots_in_vocab and b in roots_in_vocab:
                p = (min(roots_in_vocab[a], roots_in_vocab[b]), max(roots_in_vocab[a], roots_in_vocab[b]))
                L["disj"]["proposed_sortal_root_pair"].add(p)
                if frozenset((a, b)) in NON_DISJOINT: L["disj"]["rej_curated_non_disjoint_roots"].add(p); continue
                disj.add(p)
    children: Dict[int, List[int]] = {}
    for h, t in sub: children.setdefault(t, []).append(h)
    audit_pool = []; n_par_skip = 0; n_pairs_skip = 0
    for parent, kids in children.items():
        if len(kids) < 2 or len(kids) > 60:
            if len(kids) > 60: n_par_skip += 1; n_pairs_skip += len(kids) * (len(kids) - 1) // 2
            continue
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                a, b = concepts[kids[i]], concepts[kids[j]]; sa, sb = syn_of[a], syn_of[b]
                p = (min(kids[i], kids[j]), max(kids[i], kids[j])); L["disj"]["proposed_sibling_pair"].add(p)
                if wn_related(sa, sb): L["disj"]["rej_wordnet_related"].add(p); continue
                if is_person_role(sa) or is_person_role(sb): L["disj"]["rej_person_role_sibling"].add(p); continue
                if vg_cooc is not None and vg_counts is not None:
                    ca, cb = vg_counts.get(a, 0), vg_counts.get(b, 0)
                    if min(ca, cb) < 5: L["disj"]["rej_vg_min_count<5"].add(p); continue
                    co = vg_cooc.get((min(a, b), max(a, b)), 0)
                    if co / max(min(ca, cb), 1) > theta_dj: L["disj"]["rej_vg_cooccurrence>theta"].add(p); continue
                else:
                    if sortal[a] == sortal[b] and syn_of[a].lexname() == syn_of[b].lexname(): L["disj"]["rej_same_sortal_lexname"].add(p); continue
                disj.add(p); audit_pool.append((a, b))
    for a, b in cn_disj:
        p = (min(c2i[a], c2i[b]), max(c2i[a], c2i[b])); L["disj"]["proposed_conceptnet_distinct_w>=2"].add(p); disj.add(p); audit_pool.append((a, b))
    L["disj"]["accepted_pre_validate"] = set(disj)
    tbox = TBox(concepts, ROLES, sorted(sub), sorted(disj), sorted(role_ax), subtree_of,
                {"sources": {"wordnet": True, "vg": vg_counts is not None, "conceptnet": cn is not None},
                 "theta_dj": theta_dj, "n_requested": n_concepts, "seed": seed, "protect_names": protect_names})
    rng.shuffle(audit_pool)
    return tbox, audit_pool[:audit_pairs], L, {"n_parents_skipped_gt60_children": n_par_skip, "n_sibling_pairs_not_proposed_gt60": n_pairs_skip}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--src-dir", required=True)
    ap.add_argument("--n-concepts", type=int, default=30000); ap.add_argument("--theta-dj", type=float, default=0.02)
    ap.add_argument("--holdout-frac", type=float, default=0.2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sense-map", default=os.path.join(os.environ.get("GROUND_ROOT", "."), "data", "coco_wordnet_map.json"))
    ap.add_argument("--reference", default=None)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tbox, audit, L, extra = build_ledger(a.n_concepts, a.theta_dj, a.seed, Path(a.src_dir), a.sense_map if os.path.exists(a.sense_map) else None)
    pre = {k: set(L[k]["accepted_pre_validate"]) for k in L}
    counts = tbox.validate()
    post = {"sub": set(map(tuple, tbox.sub)), "disj": set(map(tuple, tbox.disj)), "role": set(map(tuple, tbox.role_ax))}
    train, held = tbox.split_holdout(a.holdout_frac, a.seed)
    tbox.save(out / "tbox_full_rebuilt.json")
    ledger = {}
    for typ in ("sub", "disj", "role"):
        proposed = set().union(*[v for k, v in L[typ].items() if k.startswith("proposed_")])
        accepted = post[typ] & proposed; coherence = pre[typ] - post[typ]; semantic = proposed - pre[typ]
        unresolved = proposed - accepted - coherence - semantic
        ledger[typ] = {"proposed_unique": len(proposed), "accepted": len(accepted), "rejected_semantic": len(semantic),
                       "rejected_coherence": len(coherence), "unresolved": len(unresolved),
                       "identity_holds": len(proposed) == len(accepted) + len(semantic) + len(coherence) + len(unresolved),
                       "accepted_not_in_proposed(check=0)": len(post[typ] - proposed),
                       "by_generator_unique": {k: len(v) for k, v in L[typ].items() if k.startswith("proposed_")},
                       "rejection_reason_counts(non-exclusive)": {k: len(v) for k, v in L[typ].items() if k.startswith("rej_")},
                       "coherence_dropped_axioms": [[tbox.concepts[x] for x in p if isinstance(x, int)] for p in sorted(coherence)][:40]}
    ledger["total"] = {k: sum(ledger[t][k] for t in ("sub", "disj", "role")) for k in ("proposed_unique", "accepted", "rejected_semantic", "rejected_coherence", "unresolved")}
    ledger["validate_counts"] = counts; ledger["extra"] = extra
    ledger["split"] = {"train": {k: len(getattr(train, k)) for k in ("sub", "disj", "role_ax")}, "held": {k: len(getattr(held, k)) for k in ("sub", "disj", "role_ax")}}
    ledger["human_review"] = "NONE performed in the v23c pipeline; all semantic decisions are automated filters (HUMAN_REVIEW_REQUIRED)"
    if a.reference:
        ref = TBox.load(a.reference)
        ledger["reference_match"] = {"concepts": list(ref.concepts) == list(tbox.concepts), "sub": sorted(map(tuple, ref.sub)) == sorted(map(tuple, tbox.sub)),
                                     "disj": sorted(map(tuple, ref.disj)) == sorted(map(tuple, tbox.disj)), "role_ax": sorted(map(tuple, ref.role_ax)) == sorted(map(tuple, tbox.role_ax)),
                                     "subtree_of": list(ref.subtree_of) == list(tbox.subtree_of)}
    (out / "table1_ledger.json").write_text(json.dumps(ledger, indent=1))
    print(json.dumps({k: v for k, v in ledger.items() if k != "human_review"}, indent=1, default=str))


if __name__ == "__main__":
    main()
