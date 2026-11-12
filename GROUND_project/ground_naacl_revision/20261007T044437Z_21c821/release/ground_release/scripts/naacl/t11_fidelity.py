"""Table 11 — per-type hard geometric fidelity of the SAVED Stage-I geometries against their exact
generation-time training ontology (tbox_train_pruned.json of the same checkpoint dir).
Predicates (ground/geometry/fidelity.py): box inclusion (atol 1e-4), strict box separation, translated
box inclusion. Cone diagnostics are read from the saved E46 analysis when present and reported separately.
Writes experiments/T11_fidelity/{metrics.json,metrics.csv,results.md} and tables/table11/*.
"""
import json, os, sys, csv, statistics, hashlib, time
from pathlib import Path
import torch
RUN_ROOT = Path(os.environ["RUN_ROOT"]); CODE = Path(os.environ["GROUND_ROOT"]); sys.path.insert(0, str(CODE))
from ground.ontology.store import TBox
from ground.geometry.manifold import ProductManifoldOntology
from ground.geometry import boxes
K = Path(os.environ["GROUND_CKPT"]); R = Path(os.environ["GROUND_RESULTS"])
ATOL = 1e-4

def load_m(path):
    g = torch.load(path, map_location="cpu", weights_only=False)
    m = ProductManifoldOntology(g["n_concepts"], g["n_roles"], d_e=g["d"], d_h=g["d"], n_subtrees=32,
                                subtree_of=torch.tensor(g["subtree_of"], dtype=torch.long))
    m.load_state_dict(g["state_dict"]); return m.eval(), g

@torch.no_grad()
def per_type(m, ax):
    cen, off = m.cen, m.off; out = {}
    h, t = ax["sub"][:, 0], ax["sub"][:, 1]
    ok = boxes.box_contains(cen[h], off[h], cen[t], off[t], atol=ATOL); out["sub"] = (int(ok.sum()), len(ok))
    h, t = ax["disj"][:, 0], ax["disj"][:, 1]
    ok = boxes.boxes_strictly_disjoint(cen[h], off[h], cen[t], off[t]); out["disj"] = (int(ok.sum()), len(ok))
    h, r, t = ax["role"][:, 0], ax["role"][:, 1], ax["role"][:, 2]
    ok = boxes.box_contains(cen[h] + m.role_bump[r], off[h], cen[t], off[t], atol=ATOL); out["role"] = (int(ok.sum()), len(ok))
    return out

rows = []; t0 = time.time()
for s in range(5):
    d = K / f"geometry_v23_s{s}"; tb = TBox.load(d / "tbox_train_pruned.json"); m, g = load_m(d / "geometry.pt")
    pt = per_type(m, tb.tensors()); saved = json.load(open(d / "stage1_metrics.json"))
    P = sum(v[0] for v in pt.values()); N = sum(v[1] for v in pt.values())
    row = {"seed": s, "geometry": str(d / "geometry.pt"), "tbox": str(d / "tbox_train_pruned.json"),
           "tbox_sha256": hashlib.sha256((d / "tbox_train_pruned.json").read_bytes()).hexdigest()[:16],
           **{f"{k}_checked": v[1] for k, v in pt.items()}, **{f"{k}_passed": v[0] for k, v in pt.items()},
           **{f"{k}_fidelity": v[0] / v[1] for k, v in pt.items()}, "overall_checked": N, "overall_passed": P, "overall_fidelity": P / N,
           "saved_stage1_fidelity_final": saved.get("fidelity_final"), "saved_fid_detail": saved.get("fid_detail"), "deployed": s == 0}
    rows.append(row); print(f"seed {s}: " + ", ".join(f"{k} {v[0]}/{v[1]}={v[0]/v[1]:.4f}" for k, v in pt.items()) + f"; overall {P}/{N}={P/N:.4f} (saved {saved.get('fidelity_final')})", flush=True)
cone = None
for p in R.glob("E46/*/metrics.json"):
    try:
        mm = json.load(open(p))["metrics"]; cone = {"source": str(p), **{k: v for k, v in mm.items() if "cone" in k.lower() or "aperture" in k.lower() or "hyper" in k.lower()}}
    except Exception: pass
mean5 = statistics.mean(r["overall_fidelity"] for r in rows)
out = {"atol_box_inclusion": ATOL, "predicates": {"sub": "box inclusion (all dims, atol)", "disj": "strict separation on >=1 dim", "role": "translated box inclusion (center + role bump)"},
       "rows": rows, "deployed_seed0_overall": rows[0]["overall_fidelity"], "mean_over_5_stage1_fits": mean5,
       "explains_manuscript_0.957": f"0.957 = mean over the five independent Stage-I fits ({mean5:.4f}); the deployed seed-0 geometry = {rows[0]['overall_fidelity']:.4f}",
       "cone_diagnostics_separate": cone, "wall_s": time.time() - t0}
exp = RUN_ROOT / "experiments" / "T11_fidelity"; exp.mkdir(parents=True, exist_ok=True)
json.dump(out, open(exp / "metrics.json", "w"), indent=1, default=str)
with open(exp / "metrics.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["experiment", "variant", "seed", "type", "N_checked", "P_passed", "fidelity", "tolerance", "source_geometry", "source_tbox_sha"])
    for r in rows:
        for k in ("sub", "disj", "role", "overall"):
            w.writerow(["T11", "full product geometry v23", r["seed"], k, r[f"{k}_checked"], r[f"{k}_passed"], f"{r[f'{k}_fidelity']:.6f}", ATOL if k != "disj" else "strict", r["geometry"], r["tbox_sha256"]])
r0 = rows[0]
tex = ["\\begin{tabular}{lrrr}", "\\toprule", "Axiom type & Checked $N_j$ & Passed $P_j$ & Fidelity $F_j$ \\\\", "\\midrule"]
for k, lab in (("sub", "Subsumption $C \\sqsubseteq D$"), ("disj", "Disjointness $C \\sqcap D \\sqsubseteq \\bot$"), ("role", "Role translation $C \\sqsubseteq \\exists r.D$ (surrogate)"), ("overall", "Overall $\\sum_j P_j / \\sum_j N_j$")):
    tex.append(f"{lab} & {r0[f'{k}_checked']:,} & {r0[f'{k}_passed']:,} & {r0[f'{k}_fidelity']:.3f} \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]
(RUN_ROOT / "tables" / "table11" / "table11.tex").write_text("\n".join(tex))
md = ["| Axiom type | Checked N_j | Passed P_j | Fidelity F_j |", "|---|---|---|---|"]
for k in ("sub", "disj", "role", "overall"): md.append(f"| {k} | {r0[f'{k}_checked']} | {r0[f'{k}_passed']} | {r0[f'{k}_fidelity']:.4f} |")
md.append(f"\nDeployed geometry = seed 0 (geometry_v23_s0); tolerance atol={ATOL} for inclusion predicates; disjointness = strict separation. Five-fit mean overall fidelity = {mean5:.4f} (the manuscript's 0.957); seed-0 deployed = {r0['overall_fidelity']:.4f}. Hyperbolic cone diagnostics are NOT counted (reported separately: E46).")
(RUN_ROOT / "tables" / "table11" / "table11.md").write_text("\n".join(md)); (exp / "results.md").write_text("# T11 per-type fidelity\n\n" + "\n".join(md) + "\n\nPer-seed rows in metrics.csv.\n")
json.dump({"table": "11", "sources": [r["geometry"] for r in rows], "tbox_sha": [r["tbox_sha256"] for r in rows], "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(RUN_ROOT / "tables" / "table11" / "provenance.json", "w"), indent=1)
print("\n".join(md))
