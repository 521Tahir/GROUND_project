"""E34b — expressivity check of the role translation (reviewer §3): a single translation b_r moves
B(C) into ONE target box, so it cannot realise C ⊑ ∃r.D and C ⊑ ∃r.E with D ⊓ E ⊑ ⊥ (two disjoint
fillers for the same role). Counts such triples in the deployed T_train (declared and closed
disjointness), and the concepts/roles affected; also counts concepts with ≥2 fillers of one role at
all (the fragment the geometry approximates by one translation). Also records that routing is held
fixed inside the POES gradient (ids/weights come from the router on the un-differentiated state)."""
import hashlib, json, os, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, os.environ["GROUND_ROOT"])
from ground.ontology.store import TBox
from ground.eval.harness import git_state
R = Path(os.environ["GROUND_RESULTS"]); C = Path(os.environ["GROUND_CKPT"]); t0 = time.time()
tr = TBox.load(C / "geometry_v23_s0" / "tbox_train_pruned.json"); up = tr.sub_closure()
part = defaultdict(set)
for a, b in tr.disj: part[a].add(b); part[b].add(a)
def upr(c): return up.get(c, set()) | {c}
def disj_star(x, y): return any(part.get(a, set()) & upr(y) for a in upr(x))
fill = defaultdict(set)
for c, r, d in tr.role_ax: fill[(c, r)].add(d)
multi = {k: v for k, v in fill.items() if len(v) >= 2}
conflict = []
for (c, r), ds in multi.items():
    ds = sorted(ds)
    for i, d in enumerate(ds):
        for e in ds[i + 1:]:
            if disj_star(d, e): conflict.append((c, r, d, e))
by_role = defaultdict(int)
for c, r, d, e in conflict: by_role[tr.roles[r]] += 1
m = {"role_axioms": len(tr.role_ax), "concept_role_pairs": len(fill), "pairs_with_2plus_fillers": len(multi),
     "pairs_with_disjoint_fillers": len({(c, r) for c, r, _, _ in conflict}), "disjoint_filler_triples": len(conflict), "by_role": dict(by_role),
     "examples": [f"{tr.concepts[c]} ⊑ ∃{tr.roles[r]}.{tr.concepts[d]} ∧ ∃{tr.roles[r]}.{tr.concepts[e]}, {tr.concepts[d]} ⊓ {tr.concepts[e]} ⊑ ⊥" for c, r, d, e in conflict[:15]],
     "poes_routing_fixed_in_gradient": True, "note": "omp._forward_pullback: ids/weights from router(h32); energy differentiated w.r.t. h_g only → no ∇r_t term; Stage 2 uses create_graph=True (second-order through the step)"}
out = R / "E34" / "E34_role_expressivity_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E34", "model": "analysis_role_expressivity", "benchmark": "ontology", "seed": 0, "n": len(tr.role_ax),
       "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": m}, indent=1, ensure_ascii=False); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps(m, indent=1, ensure_ascii=False))
