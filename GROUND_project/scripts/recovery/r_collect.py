"""Collect every V2 result (results/<exp>/<variant>/metrics.json) into ALL_NEW_RESULTS.csv; refresh progress + eta."""
import csv, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import OUT
rows = []
for f in sorted(glob.glob(str(OUT / "results" / "*" / "*" / "metrics.json"))):
    d = json.load(open(f)); man, m = d["manifest"], d["metrics"]
    flat = {k: v for k, v in m.items() if isinstance(v, (int, float, str, bool)) or v is None}
    rows.append({"exp": man["exp"], "variant": man["variant"], "finished_utc": man["finished_utc"], "code_sha": man["code_sha"][:8], "ckpt": man.get("ckpt"), "split": man.get("split") or m.get("split"), "DEV_ONLY": m.get("DEV_ONLY"), "metrics": json.dumps(flat, sort_keys=True)[:4000], "path": f})
keys = ["exp", "variant", "finished_utc", "code_sha", "ckpt", "split", "DEV_ONLY", "metrics", "path"]
with open(OUT / "ALL_NEW_RESULTS.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} results collected -> {OUT/'ALL_NEW_RESULTS.csv'}")
