#!/usr/bin/env python3
"""Table XIV — MuSLR accuracy by reasoning depth: joins stored predictions
with dataset depth tags by id and rescores with the frozen scorer."""
import glob, json, os, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ground.eval.datasets import load_benchmark
from ground.eval import answers as A

R = os.environ.get("GROUND_RESULTS", "/ceph_data/tahirahmad/GROUND_v2/results")

def rows(method):
    agg = defaultdict(lambda: [0, 0])   # depth -> [correct, total]
    # 2026-09-24: any exp dir (GROUND-X v2.3 MuSLR cells live in E19); one run per seed
    seen = set()
    for p in sorted(glob.glob(f"{R}/E*/E*_{method}_muslr_*/metrics.json")):
        if "_superseded" in p: continue
        man = json.load(open(p))["manifest"]
        if man["model"] != method or man["seed"] in seen: continue
        seen.add(man["seed"])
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

print("TABLE XIV. MuSLR accuracy by reasoning depth "
      "(MR-MKG: external system, not reproduced).")
cols = [("Baseline", rows("qwen2_5_vl_7b")), ("VCD", rows("vcd")), ("LoRA-only", rows("ground_e35_lora_only")),
        ("Post-hoc", rows("posthoc_verifier")), ("GROUND", rows("ground_gx23"))]
depths = sorted(set().union(*[set(c[1]) for c in cols]))
hdr = f"{'depth':8s}" + "".join(f"{n:>11s}" for n, _ in cols) + \
      f"{'Δ (G-B)':>10s}{'n':>7s}"
print(hdr)
for d in depths:
    vals = {}
    row = f"{d:8s}"
    for name, agg in cols:
        c, t = agg[d]
        vals[name] = c / t * 100 if t else None
        row += f"{vals[name]:11.1f}" if vals[name] is not None else f"{'TBD':>11s}"
    delta = (f"{vals['GROUND']-vals['Baseline']:+10.1f}"
             if vals.get("GROUND") is not None
             and vals.get("Baseline") is not None else f"{'—':>10s}")
    n = cols[-1][1][d][1] or cols[0][1][d][1]
    print(row + delta + f"{n:7d}")
