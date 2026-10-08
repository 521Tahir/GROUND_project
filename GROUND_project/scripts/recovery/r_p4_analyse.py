"""P4 analysis: output dependence on the hyperbolic factor with fixed weights. For each ablation vs 'none': identical-caption rate
(60 DEV captions), identical-answer and identical-fused-probability rates on presence (n=300 DEV), max |ΔP(yes)|, DEV accuracy, AGCA
bias magnitude. Reference floor: P1 reset1 = 24/24 identical (deterministic path), so ANY difference here is attributable to the ablation."""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import OUT
D = OUT / "results" / "P4_geometry_dependency"
def rows(v):
    p = D / v / "predictions.jsonl"; return [json.loads(l) for l in open(p)] if p.exists() else None
def met(v):
    p = D / v / "metrics.json"; return json.load(open(p))["metrics"] if p.exists() else None
out = {}
for ab in ("hyp_zero", "hyp_shuffle", "curv_const"):
    rec = {}
    c0, c1 = rows("gx23_s0_none_captions"), rows(f"gx23_s0_{ab}_captions")
    if c0 and c1:
        a = {r["image_id"]: r["caption"] for r in c0 if r.get("caption_row")}; b = {r["image_id"]: r["caption"] for r in c1 if r.get("caption_row")}
        ids = sorted(set(a) & set(b)); rec["captions"] = {"n": len(ids), "identical": sum(a[i] == b[i] for i in ids)}
    p0, p1 = rows("gx23_s0_none_presence"), rows(f"gx23_s0_{ab}_presence")
    if p0 and p1:
        a = {r["id"]: r for r in p0 if "id" in r}; b = {r["id"]: r for r in p1 if "id" in r}; ids = sorted(set(a) & set(b))
        dp = [abs((b[i]["p_yes_fused"] or 0) - (a[i]["p_yes_fused"] or 0)) for i in ids]
        rec["presence"] = {"n": len(ids), "identical_answer": sum(a[i]["answer"] == b[i]["answer"] for i in ids), "identical_p_yes": sum(a[i]["p_yes_fused"] == b[i]["p_yes_fused"] for i in ids), "max_abs_dP": max(dp) if dp else None,
                           "acc_none": met("gx23_s0_none_presence")["presence_acc_DEV"], "acc_ablate": met(f"gx23_s0_{ab}_presence")["presence_acc_DEV"],
                           "agca_bias_none": met("gx23_s0_none_presence")["agca_bias_first_pass"], "agca_bias_ablate": met(f"gx23_s0_{ab}_presence")["agca_bias_first_pass"]}
    out[ab] = rec
g = json.load(open(OUT / "geometry_dependency_audit.json")); g["P4_results"] = out
g["P4_reading"] = "see per-ablation identity rates; identical outputs under hyp_zero/hyp_shuffle/curv_const => the hyperbolic factor and the learnable curvature are not load-bearing on the deployed inference path (conclusion 2+3); any non-identity is attributable to the ablation (the path is deterministic per P1 reset1)."
json.dump(g, open(OUT / "geometry_dependency_audit.json", "w"), indent=1); print(json.dumps(out, indent=1))
