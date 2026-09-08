#!/usr/bin/env python3
"""Table XIV — MuSLR accuracy by reasoning depth: joins stored predictions
with dataset depth tags by id and rescoreswith the frozen scorer."""
import glob, json, os, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ground.eval.datasets import load_benchmark
from ground.eval import answers as A

R = os.environ.get("GROUND_RESULTS", "/ceph_data/tahirahmad/GROUND_v2/results")

def rows(method):
    agg = defaultdict(lambda: [0, 0])   # depth -> [correct, total]
    for p in glob.glob(f"{R}/E04/E04_{method}_muslr_*/metrics.json"):
        man = json.load(open(p))["manifest"]
        recs = load_benchmark("muslr", man["n"], man["seed"])
        by_id = {r["id"]: r for r in recs}
        for line in open(Path(p).parent / "predictions.jsonl"):
            d = json.loads(line)
            r = by_id.get(d["id"])
            if not r: continue
            depth = r.get("split_tag", "depth?")
            if r["kind"] == "mc":
                ok = A.parse_mc(d["prediction"], r["options"]) == r["gold_idx"]
            else:
                ok = A.score_open_relaxed(d["prediction"], r["gold"]) > 0
            agg[depth][0] += int(ok); agg[depth][1] += 1
    return agg

print("TABLE XIV. MuSLR accuracy by reasoning depth.")
g, q = rows("ground"), rows("qwen2_5_vl_7b")
depths = sorted(set(g) | set(q))
print(f"{'depth':10s}{'baseline':>12s}{'GROUND':>12s}{'Δ':>8s}{'n':>7s}")
for d in depths:
    bq = q[d][0]/q[d][1]*100 if q[d][1] else float('nan')
    bg = g[d][0]/g[d][1]*100 if g[d][1] else float('nan')
    print(f"{d:10s}{bq:12.1f}{bg:12.1f}{bg-bq:+8.1f}{g[d][1]:7d}")
