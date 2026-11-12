"""Table 13 — paired differences of the deployed GROUND (ground_gx23s) vs the frozen backbone and every same-backbone
control, from the E39b image-clustered paired bootstrap (B=10,000; Holm over the family). Falls back to the E39 record
(legacy identity ground_gx23) with an explicit label if E39b is absent."""
import json, os, glob, csv, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
src = sorted(glob.glob(str(R / "E39b" / "E39b_stats_ground_gx23s_s0" / "metrics.json"))) or sorted(glob.glob(str(R / "E39" / "E39_stats_v2_s0" / "metrics.json")))
d = json.load(open(src[-1])); m = d["metrics"]; ident = "ground_gx23s (deployed v4.2.7)" if "E39b" in src[-1] else "ground_gx23 (LEGACY v4.2.5 — E39b not yet available)"
rows = []
for other, r in m["pope"].items():
    for k in ("accuracy", "f1_random", "f1_popular", "f1_adversarial"):
        v = r[k]; rows.append({"comparison": f"POPE {k} vs {other}", "delta_pp": 100 * v["delta"], "ci_lo": 100 * v["ci_lo"], "ci_hi": 100 * v["ci_hi"], "p_raw": v["p"], "p_holm": m["p_holm"].get(f"pope:{other}:{k}"), "n_questions": r["n_questions"], "n_images": v["n_images"], "seeds": r["seeds"]})
for b, v in m["reasoning"].items():
    rows.append({"comparison": f"{b} vs qwen2_5_vl_7b", "delta_pp": 100 * v["delta"], "ci_lo": 100 * v["ci_lo"], "ci_hi": 100 * v["ci_hi"], "p_raw": v["p"], "p_holm": m["p_holm"].get(f"reasoning:{b}"), "n_questions": v["n"], "n_images": None, "seeds": v["seeds"], "non_inferior_1pp": v["non_inferior_at_1pp"]})
out = RUN_ROOT / "tables" / "table13"; out.mkdir(parents=True, exist_ok=True)
with open(out / "table.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
md = [f"**Table 13.** Paired differences, {ident} minus comparator; image-clustered paired bootstrap (B={m['B']}), matched seeds; Holm over {m['holm_family_size']} comparisons; seed dispersion is reported separately in Tables 2/3 (mean ± SD over Stage-II seeds).", "", "| Comparison | Δ (pp) | 95% CI | p (raw) | p (Holm) | n questions | n images | seeds |", "|---|---|---|---|---|---|---|---|"]
for r in rows: md.append(f"| {r['comparison']} | {r['delta_pp']:+.2f} | [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {r['p_raw']:.4f} | {r['p_holm'] if r['p_holm'] is None else f'{r[chr(112)+chr(95)+chr(104)+chr(111)+chr(108)+chr(109)]:.4f}'} | {r['n_questions']} | {r['n_images'] or ''} | {r['seeds']} |")
(out / "table.md").write_text("\n".join(md)); json.dump({"source": src[-1], "identity": ident, "rows": rows}, open(out / "table.json", "w"), indent=1); json.dump({"table": "13", "source": src[-1]}, open(out / "provenance.json", "w"), indent=1)
print("\n".join(md[:30]))
