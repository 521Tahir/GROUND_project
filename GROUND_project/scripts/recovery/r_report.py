"""MASTER_RESULTS_REPORT.md/.txt — assembled ONLY from files in OUT (audits, results/*/metrics.json, ROUND_TABLE.json, CSVs)."""
import csv, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import OUT
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
def tbl(rows, cols):
    if not rows: return "(none)\n"
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows: s += "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n"
    return s
L = [f"# GROUND Results V2 recovery — MASTER RESULTS REPORT ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})", f"OUT = {OUT}", f"CODE = {OUT}/code/GROUND_project (branch v2-recovery)", ""]
L += ["## 0. Direct answers", open(OUT / "DIRECT_ANSWERS.md").read() if (OUT / "DIRECT_ANSWERS.md").exists() else "(pending final stage)", ""]
L += ["## 1. Issue status", tbl(list(csv.DictReader(open(OUT / "issue_status.csv"))), ["id", "category", "issue", "action_or_result"]) if (OUT / "issue_status.csv").exists() else "", ""]
L += ["## 2. Experiment registry", tbl(list(csv.DictReader(open(OUT / "experiment_registry.csv"))), ["id", "experiment", "status", "split", "est_compute"]), ""]
va = J(OUT / "verification_audit.json")
if va: L += ["## 3. Verification audit (T06)", *(f"- **{k}**: {v['verdict'] if isinstance(v, dict) else v}" + (f" — {v['detail']}" if isinstance(v, dict) and 'detail' in v else "") for k, v in va["findings"].items()), f"- pooled counts: {va['pooled_counts']}", f"- per-run CSV: {va['per_run_csv']}", ""]
ea = J(OUT / "e3_restoration_audit.json")
if ea: L += ["## 4. E3 identities, accounting, restoration", json.dumps({k: ea[k] for k in ea if k in ('accounting', 'log_odds_zero', 'hidden_constraint_copy', 'state_contamination', 'E3fix_suite_result', 'status')}, indent=1), ""]
ga = J(OUT / "geometry_dependency_audit.json")
if ga: L += ["## 5. Geometry dependency (E7 / P4)", json.dumps(ga, indent=1)[:6000], ""]
if (OUT / "ontology_partition_reconciliation.csv").exists(): L += ["## 6. Ontology partitions (by axiom identity)", tbl(list(csv.DictReader(open(OUT / "ontology_partition_reconciliation.csv"))), ["type", "full_unique", "train_unique", "held_unique", "train_pruned_unique", "pruned_away", "genuinely_unseen(E8)"]), ""]
if (OUT / "e8_activation_and_outcomes.csv").exists():
    rows = list(csv.DictReader(open(OUT / "e8_activation_and_outcomes.csv"))); L += ["## 7. Unseen-axiom activation (E8) — per run", tbl(rows, ["method", "seed", "disj_distinct_axioms_activated", "disj_opportunities", "disj_violations", "sub_distinct_axioms_activated", "role_activated", "role_status"]), ""]
L += ["## 8. New results (every variant, incl. failed/discarded)"]
for f in sorted(glob.glob(str(OUT / "results" / "*" / "*" / "metrics.json"))):
    d = J(f); m = d["metrics"]; keep = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if isinstance(v, (int, float, str, bool)) and k not in ("mode",)}
    L.append(f"- **{d['manifest']['exp']} / {d['manifest']['variant']}** ({d['manifest']['finished_utc']}, code {d['manifest']['code_sha'][:8]}): {json.dumps(keep)[:1500]}\n  path: {f}")
for rt in glob.glob(str(OUT / "results" / "*" / "ROUND_TABLE.json")):
    R = J(rt); L += ["", f"### Round table {rt}", f"margins: {R['margins']}", tbl(R["rows"], ["variant", "n_images", "chair_s", "chair_i", "object_precision", "object_recall", "object_f1", "events_per_caption", "vs_ref_d_chair_i", "vs_ref_d_object_recall", "vs_backbone_d_chair_i", "vs_backbone_d_object_recall", "gate_recall_vs_backbone(-2pp)"])]
for f in ("diagnosis/suppression_summary.json", "diagnosis/preliminary_E49_event_classification.json"):
    d = J(OUT / f)
    if d: L += ["", f"## Diagnosis: {f}", json.dumps(d, indent=1)[:5000]]
for f in ("ALL_BASELINE_DELTAS.csv", "FINAL_COMPARISON.csv"):
    if (OUT / f).exists(): L += ["", f"## {f}", tbl(list(csv.DictReader(open(OUT / f))), list(csv.DictReader(open(OUT / f)).fieldnames))]
e = J(OUT / "eta_status.json")
if e: L += ["", "## ETA / throughput", json.dumps({k: e[k] for k in e if k in ('timestamp_utc', 'measured_throughput_2026-10-08', 'stages', 'total_wall_h_range')}, indent=1)]
L += ["", "## Limitations and blockers", "- see issue_status.csv (BLOCKED rows), development_protocol.json (data section), manuscript_patches/", "", f"progress.log tail:", "```", "".join(open(OUT / "progress.log").readlines()[-12:]), "```"]
txt = "\n".join(L); (OUT / "MASTER_RESULTS_REPORT.md").write_text(txt); (OUT / "MASTER_RESULTS_REPORT.txt").write_text(txt); print(f"report {len(txt)} chars")
