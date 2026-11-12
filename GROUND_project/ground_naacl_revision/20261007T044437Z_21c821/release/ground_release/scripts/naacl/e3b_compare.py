"""E3b — controlled recompilation vs fixed-geometry intervention. Compares the T0 claims of three runs on the same DEV images:
  ORIG   : deployed geometry + deployed logic           (E3_ground_gx23s_axiom_intervention_n*_s0, condition T0)
  REL    : Stage-I geometry refit on T_train minus the 8 target concepts' parent edges + refit signatures (recompiled; logic = edited)
  CTRL   : Stage-I geometry refit on the SAME T_train with a different seed + refit signatures (same-ontology recompilation noise)
Reports paired flip rates and |ΔP(yes)| per claim kind (REL vs ORIG, CTRL vs ORIG) and the fidelity / signature-fit error of each refit."""
import json, glob, os, collections, csv, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
def load(pattern):
    fs = sorted(glob.glob(str(R / "E3" / pattern / "predictions.jsonl")))
    if not fs: return None, None
    rows = [json.loads(l) for l in open(fs[-1]) if '"caption_row"' not in l]; m = json.load(open(Path(fs[-1]).parent / "metrics.json"))
    return {(r["image_id"], r["kind"], r["cid"]): r for r in rows if r["cond"] == "T0"}, m
orig, m0 = load("E3_ground_gx23s_axiom_intervention_n*_s0"); rel, mr = load("E3_ground_gx23s_rel8_axiom_intervention_claims_recomp_n*_s0"); ctl, mc = load("E3_ground_gx23s_ctrl7_axiom_intervention_claims_recomp_n*_s0")
out = {}; lines = ["| arm | claim kind | n paired | flip % | mean |ΔP(yes)| | acc ORIG % | acc arm % |", "|---|---|---|---|---|---|---|"]
for name, arm, mm in (("REL (recompiled on edited T-Box)", rel, mr), ("CTRL (recompiled, same T-Box, seed 7)", ctl, mc)):
    if arm is None: lines.append(f"| {name} | — | not run yet | | | | |"); continue
    out[name] = {"recompilation": (mm or {}).get("metrics", {}).get("recompilation")}
    for kind in ("dep", "self", "coexist", "unrel"):
        ks = [k for k in orig if k[1] == kind and k in arm]
        if not ks: continue
        flips = sum(orig[k]["yes"] != arm[k]["yes"] for k in ks); dp = [abs((arm[k]["p_yes_fused"] or 0) - (orig[k]["p_yes_fused"] or 0)) for k in ks if arm[k]["p_yes_fused"] is not None and orig[k]["p_yes_fused"] is not None]
        acc0 = sum(orig[k]["yes"] == orig[k]["gold"] for k in ks) / len(ks); acc1 = sum(arm[k]["yes"] == arm[k]["gold"] for k in ks) / len(ks)
        out[name][kind] = {"n": len(ks), "flip_rate": flips / len(ks), "mean_abs_dP": (sum(dp) / len(dp)) if dp else None, "acc_orig": acc0, "acc_arm": acc1}
        lines.append(f"| {name} | {kind} | {len(ks)} | {100*flips/len(ks):.1f} | {(sum(dp)/len(dp)) if dp else float('nan'):.3f} | {100*acc0:.1f} | {100*acc1:.1f} |")
txt = "\n".join(lines); print(txt)
exp = RUN_ROOT / "experiments" / "E3b_recompilation"; exp.mkdir(parents=True, exist_ok=True)
json.dump(out, open(exp / "metrics.json", "w"), indent=1, default=str)
with open(exp / "metrics.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["experiment", "arm", "kind", "n", "flip_rate", "mean_abs_dP", "acc_orig", "acc_arm"])
    for name, d in out.items():
        for kind, v in d.items():
            if kind != "recompilation": w.writerow(["E3b", name, kind, v["n"], v["flip_rate"], v["mean_abs_dP"], v["acc_orig"], v["acc_arm"]])
(exp / "results.md").write_text("# E3b — controlled recompilation intervention vs same-ontology recompilation control (binary path, config A, seed 0)\n\n" + txt + "\n\nRecompilation details (fidelity of the refit, signature refit RMSE): " + json.dumps({k: v.get("recompilation") for k, v in out.items()}, default=str) + "\n\nThe parameter change in the REL/CTRL arms is the compiled geometry (boxes/cones) and the compatibility signatures; router, projection and AGCA weights are the deployed ones (NOT a full-model retraining). CTRL quantifies recompilation noise; an effect of REL must exceed CTRL to be attributed to the removed axioms.\n")
