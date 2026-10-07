"""Assemble FINAL_REPORT.md from the audited records (no typed numbers): experiment statuses, key tables, issue statuses, paths."""
import json, csv, os, glob, time
from pathlib import Path
R = Path(os.environ["RUN_ROOT"]); out = []
plan = list(csv.DictReader(open(R / "EXPERIMENT_PLAN.csv"))); iss = list(csv.DictReader(open(R / "ISSUE_STATUS.csv")))
out += [f"# FINAL REPORT — GROUND NAACL revision ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})", f"RUN_ROOT: {R}", "", "## 1. Experiment / issue status", "| experiment | status |", "|---|---|"] + [f"| {p['experiment_id']} | {p['status']} |" for p in plan]
from collections import Counter
c = Counter(i["status"].split(" ")[0] for i in iss); out += ["", f"Issues: {len(iss)} — " + ", ".join(f"{k}: {v}" for k, v in c.items()), ""]
out += ["## 2. Key tables (regenerated from results JSON)"]
for t in ("table1", "table6", "table11", "table7", "table2", "table3", "table13", "tableE5", "table_runtime"):
    for name in ("table.md", f"{t}.md", "table1.md", "table6.md", "table11.md", "table7.md"):
        p = R / "tables" / t / name
        if p.exists(): out += [f"### {t}", p.read_text(), ""]; break
out += ["## 3. New experiments"]
for e in sorted((R / "experiments").iterdir()):
    rm = e / "results.md"
    if rm.exists(): out += [f"### {e.name}", rm.read_text()[:6000], ""]
out += ["## 4. Issue ledger", "| id | item | status | resolution |", "|---|---|---|---|"] + [f"| {i['issue_id']} | {i['table_or_item']} | {i['status']} | {i['resolution'][:300]} |" for i in iss]
(R / "FINAL_REPORT.md").write_text("\n".join(out)); print("FINAL_REPORT.md", len("\n".join(out)), "chars")
