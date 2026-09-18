"""T-Box sanity for the visual vocabulary: for the 79 COCO concepts, report
direct parents, whether animal / vehicle / artifact / food / person are
ancestors, and how many are disconnected (no parent) in each T-Box file.

usage: python scripts/diag/tbox_sanity.py <ontology_dir> [more T-Box json ...]
"""
import json, os, sys
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox

cats = json.load(open(os.environ["GROUND_DATA"] + "/grounding/categories.json"))
coco = sorted({v["concept"] for v in cats.values()})
ROOTS = ("animal", "vehicle", "artifact", "food", "person", "physical entity", "object", "whole")
files = []
for a in sys.argv[1:]:
    files += [os.path.join(a, f) for f in ("tbox_full.json", "tbox_train.json", "tbox_held.json")] if os.path.isdir(a) else [a]
for f in files:
    tb = TBox.load(f); names = tb.concepts; idx = {n: i for i, n in enumerate(names)}
    anc = tb.sub_closure(); par = {}
    for a, b in map(tuple, tb.sub): par.setdefault(a, []).append(b)
    rows = []; n_noparent = 0; root_hits = {r: 0 for r in ROOTS}
    for c in coco:
        if c not in idx: rows.append((c, "MISSING", [])); continue
        ps = [names[p] for p in par.get(idx[c], [])]; A = {names[a] for a in anc.get(idx[c], ())}
        if not ps: n_noparent += 1
        for r in ROOTS:
            root_hits[r] += int(r in A)
        rows.append((c, ps, sorted(A & set(ROOTS))))
    print(f"\n== {f}  N={len(names)} sub={len(tb.sub)} disj={len(tb.disj)}")
    print(f"COCO concepts: {len(coco)}  no-parent: {n_noparent}  root reach: " +
          ", ".join(f"{r}={root_hits[r]}" for r in ROOTS))
    for c, ps, rr in rows[:79]:
        print(f"  {c:16s} ⊑ {str(ps):40s} roots={rr}")
