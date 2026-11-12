"""E34 (+E41) — ontology audit v2 (reviewer §5, §10).

(a) Non-entailment of every held-out axiom from the DEPLOYED T_train (geometry_v23_s0/
    tbox_train_pruned.json) under EL⊥ closure: C ⊑ D entailed iff D ∈ ⊑*_train(C);
    A ⊓ B ⊑ ⊥ entailed iff some declared train pair (A', B') has A ⊑* A', B ⊑* B';
    C ⊑ ∃r.D entailed iff some C' ⊒* C has C' ⊑ ∃r.D' with D' ⊑* D.
(b) Unsatisfiability: direct (two reflexive ancestors declared disjoint) and propagated through
    role fillers (C ⊑ ∃r.D with D unsatisfiable ⇒ C unsatisfiable), iterated to a fixed point.
(c) Axiom counts by type with construction rule / provenance / threshold (Table I companion).
(d) Stratified human-audit pack: 100 ⊑ / 100 ⊥ / 100 role axioms, stratified by subject depth,
    written to reports/ontology_audit_pack/ (blind: axiom + both concept glosses; no model output).
(e) E41: fidelity of the E09 corrupted geometries against the CLEAN deployed T-Box, next to their
    fidelity against their own (corrupted) T-Box.
"""
import json, os, random, sys, time, hashlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import torch
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox
from ground.geometry.manifold import ProductManifoldOntology
from ground.geometry.fidelity import geometric_fidelity
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); D = Path(os.environ["GROUND_DATA"]); C = Path(os.environ["GROUND_CKPT"])
t0 = time.time()
tr = TBox.load(C / "geometry_v23_s0" / "tbox_train_pruned.json"); he = TBox.load(D / "ontology_v23c" / "tbox_held.json")
N = len(tr.concepts); up = tr.sub_closure()
def upr(c): return up.get(c, set()) | {c}
part = defaultdict(set)
for a, b in tr.disj: part[a].add(b); part[b].add(a)
def disj_star(x, y): return any(part.get(a, set()) & upr(y) for a in upr(x))
role_of = defaultdict(list)
for c, r, d in tr.role_ax: role_of[c].append((r, d))
# (a) entailment of held axioms from T_train
ent = {"sub": 0, "disj": 0, "role": 0}
for c, d in he.sub: ent["sub"] += d in up.get(c, set())
for a, b in he.disj: ent["disj"] += disj_star(a, b)
for c, r, d in he.role_ax:
    ent["role"] += any(r2 == r and d in upr(d2) for c2 in upr(c) for r2, d2 in role_of.get(c2, []))
held_n = {"sub": len(he.sub), "disj": len(he.disj), "role": len(he.role_ax)}
# (b) unsatisfiability with role-filler propagation
unsat = {c for c in range(N) if any(part.get(a, set()) & upr(c) for a in upr(c))}
direct = len(unsat); changed = True; rounds = 0
while changed:
    changed = False; rounds += 1
    for c, r, d in tr.role_ax:
        if d in unsat and c not in unsat: unsat.add(c); changed = True
    # subsumption propagation: descendants of an unsat concept are unsat
    for c in range(N):
        if c not in unsat and upr(c) & unsat: unsat.add(c); changed = True
unsat_report = {"direct_unsat": direct, "after_role_and_sub_propagation": len(unsat), "rounds": rounds}
# (c) counts by type / provenance
depth = {c: len(up.get(c, ())) for c in range(N)}
counts = {"concepts": N, "roles": tr.roles,
          "sub": {"n": len(tr.sub), "rule": "nearest in-vocabulary WordNet hypernym on every hypernym path; designated sense merges", "provenance": "WordNet 3.0"},
          "disj": {"n": len(tr.disj), "rule": "sibling pairs (family size 2–60), not WordNet-related, no person roles, VG co-occ/min(count) ≤ θ_dj=0.02 with min count ≥ 5; EL validation drops inconsistent pairs", "provenance": "WordNet siblings + Visual Genome co-occurrence"},
          "role": {"n": len(tr.role_ax), "by_role": {tr.roles[r]: sum(1 for _, r2, _ in tr.role_ax if r2 == r) for r in range(len(tr.roles))},
                   "rule": "ConceptNet relations (HasA/UsedFor/AtLocation/MadeOf) and VG attribute statistics; existential restriction = 'typical' association, NOT a universal necessity — reported as such", "provenance": "ConceptNet 5.7 + Visual Genome"},
          "held": held_n, "meta": tr.meta}
# (d) audit pack
rng = random.Random(0)
def strat(items, key, k=100):
    buckets = defaultdict(list)
    for it in items: buckets[min(key(it), 6)].append(it)
    out = []; per = max(1, k // max(len(buckets), 1))
    for b in sorted(buckets): out += rng.sample(buckets[b], min(per, len(buckets[b])))
    rest = [it for it in items if it not in set(out)]
    out += rng.sample(rest, max(0, k - len(out))); return out[:k]
pack = {"instructions": "For each axiom answer: CORRECT (holds for every instance) / TYPICAL (usually but not always) / WRONG. Do not consult model outputs.",
        "sub": [{"axiom": f"{tr.concepts[c]} ⊑ {tr.concepts[d]}", "ids": [c, d]} for c, d in strat(list(map(tuple, tr.sub)), lambda x: depth[x[0]])],
        "disj": [{"axiom": f"{tr.concepts[a]} ⊓ {tr.concepts[b]} ⊑ ⊥", "ids": [a, b]} for a, b in strat(list(map(tuple, tr.disj)), lambda x: depth[x[0]])],
        "role": [{"axiom": f"{tr.concepts[c]} ⊑ ∃{tr.roles[r]}.{tr.concepts[d]}", "ids": [c, r, d]} for c, r, d in strat(list(map(tuple, tr.role_ax)), lambda x: depth[x[0]])]}
Path("reports/ontology_audit_pack").mkdir(parents=True, exist_ok=True)
json.dump(pack, open("reports/ontology_audit_pack/audit_pack_300.json", "w"), indent=1, ensure_ascii=False)
# (e) E41 clean-reference fidelity
def load_m(path):
    g = torch.load(path, map_location="cpu", weights_only=False)
    m = ProductManifoldOntology(g["n_concepts"], g["n_roles"], d_e=g["d"], d_h=g["d"], n_subtrees=32,
                                subtree_of=torch.tensor(g["subtree_of"], dtype=torch.long))
    m.load_state_dict(g["state_dict"]); return m.eval()
clean_ax = tr.tensors(); e41 = {}
for var in ("cor10", "cor20", "cov25", "cov50", "cov75"):
    for seed in (0, 1, 2):
        gp = C / f"e09v23_{var}_s{seed}" / "geometry.pt"
        if not gp.exists(): continue
        m = load_m(gp)
        own_p = C / f"e09v23_{var}_s{seed}" / "tbox_train_pruned.json"
        own = TBox.load(own_p) if own_p.exists() else TBox.load(D / "ontology_v23c" / "e09" / f"tbox_{var}.json")
        e41[f"{var}_s{seed}"] = {"fidelity_vs_own_tbox": geometric_fidelity(m, own.tensors()),
                                 "fidelity_vs_clean_tbox": geometric_fidelity(m, clean_ax), "own_tbox": str(own_p if own_p.exists() else "v23c/e09")}
        print(var, seed, {k: round(v["overall"], 4) for k, v in e41[f"{var}_s{seed}"].items() if isinstance(v, dict)}, flush=True)
m_full = load_m(C / "geometry_v23_s0" / "geometry.pt"); e41["full_s0"] = {"fidelity_vs_clean_tbox": geometric_fidelity(m_full, clean_ax)}
metrics = {"held_entailed_by_train": ent, "held_n": held_n, "unsat": unsat_report, "counts": counts, "e41_clean_reference_fidelity": e41,
           "audit_pack": "reports/ontology_audit_pack/audit_pack_300.json (blocked on annotators)"}
out = R / "E34" / "E34_ontology_audit_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E34", "model": "analysis_ontology_audit", "benchmark": "ontology", "seed": 0, "n": N,
       "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
blob = json.dumps({"manifest": man, "metrics": metrics}, indent=1, default=str)
(out / "metrics.json").write_text(blob); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(blob.encode()).hexdigest()[:16])
print(json.dumps({k: v for k, v in metrics.items() if k != "e41_clean_reference_fidelity"}, indent=1, default=str)[:3000]); print("→", out)
