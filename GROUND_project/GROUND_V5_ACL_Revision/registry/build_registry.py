"""Machine-readable results registry for the ACL revision. Rows come from two program-generated sources and are never typed:
 (1) GROUND_V3/V3_RESULTS_REGISTRY.csv (every V3 macro value with its JSON path and script), annotated with the verification performed here;
 (2) <paper>/generated/macro_sources.csv written by GROUND_V5/evaluation/v5_tables.py (every V5 macro -> result file, JSON path, raw value).
Usage: python3 build_registry.py [paper_dir]  -> GROUND_V5_ACL_Revision/registry/results_registry.csv"""
import csv, json, os, sys, datetime
ROOT = "/home/tahirahmad/GROUND_project"; P = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/GROUND_V5_ACL_Revision/paper"
OUT = f"{ROOT}/GROUND_V5_ACL_Revision/registry/results_registry.csv"
RECOMPUTED = {"v3_heldout.json": "recomputed from stored predictions 2026-10-23, 0 differing leaves", "v3_compiler_matched.json": "recomputed 2026-10-23, 0 differing leaves",
              "v3_posthoc2.json": "recomputed 2026-10-23, 0 differing leaves"}
STATUS_V5 = {"v5_confirmatory.json": "confirmatory (pre-registered, Stage B TEST)", "v5_confirmatory_v3.json": "post-hoc (V5 configuration on inspected Stage-A splits)",
             "v5_posthoc_v2.json": "post-hoc (inspected first-confirmatory splits)", "v5_posthoc_hist.json": "post-hoc (historical splits)",
             "v5_gold_verification.json": "benchmark construction check", "v5_acquisition_study.json": "exploratory (Bool-V3, pre-lock)", "v5_rule_study.json": "exploratory (pre-lock rule study)",
             "v5_rule_study2.json": "exploratory (pre-lock rule study)", "v5_evidence_v5.json": "evidence layer (Stage-B DEV-fitted, TEST leaf metrics)", "v5_evidence_v3.json": "evidence layer (post-hoc)",
             "v5_evidence_v2.json": "evidence layer (post-hoc)", "v5_evidence_hist.json": "evidence layer (post-hoc)", "v5_cost.json": "descriptive (equal-caching cost, Stage-B DEV images)",
             "v5_batchbench.json": "descriptive (batching micro-benchmark)"}
def mtime(p): return datetime.datetime.utcfromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%dT%H:%M:%SZ") if os.path.exists(p) else ""
rows = []
with open(f"{ROOT}/GROUND_V3/V3_RESULTS_REGISTRY.csv") as fh:
    for r in csv.DictReader(fh):
        src = f"{ROOT}/GROUND_V3/results/TABLE_DATA/{r['source']}"
        rows.append({"experiment_id": r["id"], "stage": "A (V3 configuration)", "description": r["description"], "source_artifact": f"GROUND_V3/results/TABLE_DATA/{r['source']}", "json_path": r["json_path"],
                     "scoring_script": f"GROUND_V3/{r['script']}", "evaluation_timestamp": mtime(src), "reported_value": r["value"], "verified": "byte-identical regeneration (verify_v3_numbers.py, 0 failures)" + ("; " + RECOMPUTED[r["source"]] if r["source"] in RECOMPUTED else ""),
                     "provenance_status": r["status"], "gpu_runs": r.get("gpu_runs", "")})
ms = f"{P}/generated/macro_sources.csv"
if os.path.exists(ms):
    with open(ms) as fh:
        for r in csv.DictReader(fh):
            if not r["source_file"] or r["source_file"].startswith("("): continue
            src = f"{ROOT}/GROUND_V5/results/{r['source_file']}"
            rows.append({"experiment_id": r["macro"], "stage": "B (V5 configuration)", "description": r["json_path"], "source_artifact": f"GROUND_V5/results/{r['source_file']}", "json_path": r["json_path"],
                         "scoring_script": "GROUND_V5/code/v5_confirmatory.py" if "confirmatory" in r["source_file"] else "GROUND_V5/code/" + {"v5_posthoc_v2.json": "v5_posthoc_prior.py v2", "v5_posthoc_hist.json": "v5_posthoc_prior.py hist", "v5_acquisition_study.json": "v5_acquisition_study.py", "v5_rule_study.json": "v5_rule_study.py", "v5_rule_study2.json": "v5_rule_study2.py", "v5_gold_verification.json": "verify_v5_gold.py", "v5_batchbench.json": "(worktree) scripts/vnext/oc_v5_batchbench.py", "v5_cost.json": "(worktree) scripts/vnext/oc_v5_cost.py"}.get(r["source_file"], "v5_evidence.py"),
                         "evaluation_timestamp": mtime(src), "reported_value": r["raw_value"], "verified": "macro regenerated from JSON by v5_tables.py (checker: no TBD, no typed numerals)", "provenance_status": STATUS_V5.get(r["source_file"], ""), "gpu_runs": ""})
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} registry rows -> {OUT}")
