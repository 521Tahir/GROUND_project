"""Result registry + provenance audit for the latest paper (GROUND_Tahir (6).pdf, content identical to the 2026-10-07 audit).
Source of paper cells: NAACL revision evidence_map.csv (276 cells). Status mapping (goal file §2/§5):
 VERIFIED (cell == current run)            -> VERIFIED_CURRENT (GROUND deployed rows / baselines) | VERIFIED_LEGACY (legacy GROUND rows)
 STALE (paper value != current run)        -> CONFLICTED
 IDENTITY_MIX (cell mixes model versions)  -> CONFLICTED (GROUND) ; value with no run at all -> DUMMY
 OMITTED_ROW                               -> MISSING (in paper)
Seed values / prediction files are read from $GROUND_RESULTS run dirs matched by method key + benchmark."""
import csv, glob, json, os, re, statistics as st, subprocess
R = os.environ["GROUND_RESULTS"]; RR = "/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821"
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"
BENCH_DIR = {"pope": "pope_n1000", "captions": "captions_n500", "amber_d": "amber_d_n3000", "mmhal": "mmhal_n96", "aokvqa": "aokvqa_n1000", "okvqa": "okvqa_n1000", "gqa": "gqa_n1000", "scienceqa": "scienceqa_n1000", "mmmu": "mmmu_n847", "muslr": "muslr_n1000"}
NO_RUN = {(t, c, v) for t in ("T2", "T8") for c, v in (("CHAIRs", "24.4"), ("CHAIRi", "12.9"), ("CHAIR_s", "24.4"), ("CHAIR_i", "12.9"))}            # chair_audit: no run produced these GROUND values
def runs(key, bench):
    sfx = BENCH_DIR.get(bench)
    if not key or not sfx: return []
    out = []
    for d in sorted(glob.glob(f"{R}/*/*_{key}_{sfx}_s[0-4]")):
        if "_superseded" in d or "_dev" in d: continue
        out.append(d)
    return out
def val(d, mk):
    try:
        m = json.load(open(d + "/metrics.json"))["metrics"]; v = m.get(mk)
        return None if v is None else (v * 100 if isinstance(v, float) and abs(v) <= 1.0 and mk not in ("mmhal_score",) else v)
    except Exception: return None
commit = subprocess.run(["git", "-C", "/home/tahirahmad/GROUND_project", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
reg = []
for r in csv.DictReader(open(RR + "/audit/evidence_map.csv")):
    is_ground = "GROUND" in r["row"]; legacy = is_ground and ("legacy" in r["row"].lower() or "v4.2.5" in r["row"] or "gx23 " in r["row"])
    s = r["status"]
    if (r["paper_table"], r["column"], r["paper_value"]) in NO_RUN: status = "DUMMY"
    elif s == "VERIFIED": status = "VERIFIED_LEGACY" if legacy else "VERIFIED_CURRENT"
    elif s == "STALE": status = "CONFLICTED"
    elif (r["paper_table"], r["column"], r["paper_value"]) in NO_RUN: status = "DUMMY"
    elif s == "IDENTITY_MIX": status = "DUMMY" if (r["paper_table"], r["column"], r["paper_value"]) in NO_RUN else "CONFLICTED"
    elif s == "OMITTED_ROW": status = "MISSING"
    else: status = "UNTRACEABLE"
    key = r["matched_key"] or r["deployed_or_row_key"]
    ds = runs(key, r["bench"]); seeds = [v for v in (val(d, r["metric_key"]) for d in ds) if v is not None]
    reg.append({"table": r["paper_table"], "row": r["row"], "dataset": f"{r['bench']}", "column": r["column"], "metric": r["metric_key"], "model": key, "is_ground": is_ground,
                "paper_value": r["paper_value"], "measured_value": (round(st.mean(seeds), 2) if seeds else r["current_value"]), "n_seeds": len(seeds), "seed_values": [round(x, 3) for x in seeds],
                "status": status, "prediction_files": [d + "/predictions.jsonl" for d in ds if os.path.exists(d + "/predictions.jsonl")],
                "checkpoint": (json.load(open(ds[0] + "/run_manifest.json")).get("model_source") or json.load(open(ds[0] + "/run_manifest.json")).get("cmd", "")[:200]) if ds and os.path.exists(ds[0] + "/run_manifest.json") else "",
                "config": "see run_manifest.json ground_env/cmd", "git_commit": commit, "evaluator": {"pope": "ground/eval/harness.py", "captions": "ground/eval/chair.py+captions.py", "amber_d": "ground/eval/amber.py", "mmhal": "ground/eval/mmhal.py"}.get(r["bench"], "ground/eval/harness.py"),
                "required_action": {"VERIFIED_CURRENT": "none", "VERIFIED_LEGACY": "label as legacy (v4.2.5) or drop", "CONFLICTED": "replace paper value with measured_value (regenerated table)", "DUMMY": "delete; value has no run", "MISSING": "add row from runs", "UNTRACEABLE": "investigate"}[status],
                "notes": r["note"]})
os.makedirs(W + "/results", exist_ok=True); os.makedirs(W + "/research_audit", exist_ok=True)
json.dump(reg, open(W + "/results/result_registry.json", "w"), indent=1)
keys = [k for k in reg[0] if k not in ("seed_values", "prediction_files")] + ["seed_values", "prediction_files"]
for path in (W + "/results/result_registry.csv", W + "/research_audit/RESULT_PROVENANCE_AUDIT.csv"):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for x in reg: w.writerow({**x, "seed_values": json.dumps(x["seed_values"]), "prediction_files": json.dumps(x["prediction_files"][:5])})
from collections import Counter
print("cells", len(reg)); print("all:", Counter(x["status"] for x in reg)); print("GROUND rows:", Counter(x["status"] for x in reg if x["is_ground"]))
for x in reg:
    if x["is_ground"] and x["status"] in ("DUMMY", "CONFLICTED"): print(f"  {x['table']} | {x['row'][:45]:45s} | {x['column']:10s} paper {x['paper_value']:>6} -> measured {x['measured_value']} ({x['n_seeds']} seeds) [{x['status']}]")
