"""E20 gate (e): certificate closures vs the independent EL⊥ reasoner on the
deployed T-Box — every sampled concept must have identical entailed / refuted
sets and satisfiability under both derivations, and the certified assertions
of a certify run (predictions.jsonl not needed: we re-check the closure logic)
must be licensed by the reasoner.

usage: python scripts/diag/reasoner_check.py [--n 500] [--seed 0]
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.environ["GROUND_ROOT"])
import torch
from ground.modules.certificate import Certificate
from ground.ontology.el_reasoner import from_tbox
from ground.ontology.store import TBox
from ground.geometry.manifold import ProductManifoldOntology

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tbox", default=os.environ["GROUND_CKPT"] + "/geometry_s0/tbox_train_pruned.json"); args = ap.parse_args()
t0 = time.time()
tb = TBox.load(args.tbox)
r = from_tbox(tb); print(f"[reasoner] saturated {len(tb.concepts)} concepts in {time.time()-t0:.1f}s; unsat={len(r.unsat)}")
m = ProductManifoldOntology(len(tb.concepts), 2, d_e=4, d_h=4, n_subtrees=1,
                            subtree_of=torch.zeros(len(tb.concepts), dtype=torch.long))
cert = Certificate(m, 0.05, tbox=tb)
ids = random.Random(args.seed).sample(range(len(tb.concepts)), args.n)
bad = []
for c in ids:
    if r.satisfiable(c) != cert.satisfiable(c):
        bad.append((c, "sat")); continue
    if not r.satisfiable(c):
        continue
    if cert.entailed(c) != r.entailed(c): bad.append((c, "entailed"))
    if cert.refuted(c) != r.refuted(c): bad.append((c, "refuted"))
print(json.dumps({"n": len(ids), "disagreements": len(bad),
                  "examples": [(tb.concepts[c], k) for c, k in bad[:10]],
                  "unsat_concepts": [tb.concepts[c] for c in sorted(r.unsat)[:10]],
                  "wall_s": time.time() - t0}, indent=1))
sys.exit(1 if bad else 0)
