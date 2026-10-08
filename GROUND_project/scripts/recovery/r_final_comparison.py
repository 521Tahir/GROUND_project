"""FINAL_COMPARISON.csv — only compatible, locked comparisons, old and new versions shown explicitly.
Sources: ALL_BASELINE_DELTAS.csv (released rows), results/R2VAL deltas for the new variant (val2014), CONF_* deltas, LLaVA deltas."""
import csv, glob, json, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.recovery.common import OUT
rows = []
def add(path, version, scope, note=""):
    if not os.path.exists(path): return
    for r in csv.DictReader(open(path)):
        rows.append({"version": version, "scope": scope, "family": r["family"], "metric": r["metric"], "target": r["target"], "baseline": r["baseline"], "baseline_mean": r["baseline_mean"], "target_mean": r["target_mean"], "delta_pp": r["delta_pp"], "ci95_pp": r["ci95_pp"], "n_seed_pairs": r["n_seed_pairs"], "n_images": r["n_images"], "outcome": r["outcome"], "matching": r["matching"], "note": note or r.get("note", "")})
add(OUT / "ALL_BASELINE_DELTAS_released_captions.csv", "released v4.2.7 config B", "val2014 CHAIR n=500 x 5 seeds (exposed/historical)")
add(OUT / "ALL_BASELINE_DELTAS_released_pope.csv", "released v4.2.7 config A", "val2014 POPE n=1000 x 5 seeds (exposed/historical)")
add(OUT / "results" / "R2VAL_DELTAS.csv", "NEW v4.2.8-rc1 locked (confonly)", "val2014 CHAIR n=500 x 3 seeds (exposed; evaluated after lock)")
add(OUT / "results" / "CONF_captions" / "CONF_CAPTION_DELTAS.csv", "CONF pool (untouched) captions", "200 images x 3 seeds, labels first inspected after lock")
add(OUT / "results" / "CONF_presence" / "CONF_PRESENCE_DELTAS.csv", "CONF pool (untouched) binary", "600 questions x 3 seeds (binary path identical in released and new)")
add(OUT / "results" / "E9v2_llava" / "LLAVA_DELTAS.csv", "LLaVA-1.5 corrected port", "val2014 n=500 x 3 seeds")
# carry-over rows: binary path byte-identical (0/1000 answers differ) -> released POPE deltas apply to the new version
for r in list(rows):
    if r["version"] == "released v4.2.7 config A":
        rows.append({**r, "version": "NEW v4.2.8-rc1 (binary path byte-identical to released: 0/1000 answers differ, seed 0 check)", "note": "carried over from the released rows by the identity check (R2VAL_ground_v428_configA_pope_n1000_s0)"})
keys = ["version", "scope", "family", "metric", "target", "baseline", "baseline_mean", "target_mean", "delta_pp", "ci95_pp", "n_seed_pairs", "n_images", "outcome", "matching", "note"]
with open(OUT / "FINAL_COMPARISON.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(len(rows), "rows ->", OUT / "FINAL_COMPARISON.csv")
