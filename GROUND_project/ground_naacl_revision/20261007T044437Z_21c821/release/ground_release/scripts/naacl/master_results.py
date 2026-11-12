"""Regenerate MASTER_RESULTS.{md,csv,json} from the audited experiment records under RUN_ROOT/experiments/*/
(metrics.csv rows are concatenated; results.md files are embedded; metrics.json collected) plus tables/ provenance."""
import csv, json, os, time, glob
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); exps = sorted(p for p in (RUN_ROOT / "experiments").iterdir() if p.is_dir())
allrows, agg, md = [], {}, [f"# MASTER RESULTS — GROUND NAACL revision\n\nRUN_ROOT: {RUN_ROOT}\nRegenerated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} from experiments/*/metrics.{{csv,json}} (never hand-edited).\n"]
status = {}
for e in exps:
    mc, mj, rm = e / "metrics.csv", e / "metrics.json", e / "results.md"
    st = "COMPLETE" if (mj.exists() and rm.exists()) else ("RUNNING/PARTIAL" if any(e.iterdir()) else "NOT_STARTED")
    status[e.name] = st
    if mc.exists():
        for r in csv.DictReader(open(mc)): r = {"experiment_dir": e.name, **r}; allrows.append(r)
    if mj.exists():
        try: agg[e.name] = json.load(open(mj))
        except Exception as ex: agg[e.name] = {"error": repr(ex)}
    md.append(f"\n## {e.name} — {st}\n")
    if rm.exists(): md.append(rm.read_text())
    else: md.append("_no results.md yet_")
keys = sorted({k for r in allrows for k in r.keys()}, key=lambda k: (k != "experiment_dir", k))
with open(RUN_ROOT / "MASTER_RESULTS.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(allrows)
json.dump({"run_root": str(RUN_ROOT), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "experiment_status": status, "experiments": agg}, open(RUN_ROOT / "MASTER_RESULTS.json", "w"), indent=1, default=str)
(RUN_ROOT / "MASTER_RESULTS.md").write_text("\n".join(md))
print("experiments:", status); print("rows:", len(allrows))
