"""Import the V5 equal-caching cost measurement written by the GPU runner (ontocontrol/v5/COST_V5.json) into GROUND_V5/results/v5_cost.json
with provenance (source path, sha256, run id, import time). Results files are written only by programs; this is the program.
Usage: python3 v5_import_cost.py [COST_V5.json path]"""
import hashlib, json, os, sys, datetime
ROOT = "/home/tahirahmad/GROUND_project"
src = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/experiments/ground_vnext_20261010T021748Z/ontocontrol/v5/COST_V5.json"
dst = f"{ROOT}/GROUND_V5/results/v5_cost.json"
if os.path.exists(dst): sys.exit(f"REFUSED: {dst} exists (append-only results; delete deliberately if a re-measurement replaces it)")
raw = open(src, "rb").read(); d = json.loads(raw)
d["_provenance"] = {"source": os.path.relpath(src, ROOT), "sha256": hashlib.sha256(raw).hexdigest(), "imported_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "run_id": os.environ.get("GROUND_RUN_ID", "V5J8cost_direct_gpu5")}
json.dump(d, open(dst, "w"), indent=1); print("wrote", dst, "keys", list(d)[:12])
