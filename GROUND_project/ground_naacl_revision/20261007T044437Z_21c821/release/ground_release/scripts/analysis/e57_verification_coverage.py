"""E57 — verification and coverage table (paper tab:verification_coverage) from the certify runs with the e57_* fields.
Mean ± sample SD (ddof=1) over seeds; per-run numerators/denominators listed. Writes $GROUND_RESULTS/E57/E57_verification_coverage_s0/metrics.json
and prints the LaTeX rows. Zero-denominator rates → "n/a".
  python scripts/analysis/e57_verification_coverage.py --method ground_gx23s --exp E57
"""
import argparse, glob, hashlib, json, os, statistics as st, time
from datetime import datetime, timezone
from pathlib import Path
import sys; sys.path.insert(0, os.environ["GROUND_ROOT"]); from ground.eval.harness import git_state
ap = argparse.ArgumentParser(); ap.add_argument("--method", default="ground_gx23s"); ap.add_argument("--exp", default="E57"); a = ap.parse_args()
R = Path(os.environ["GROUND_RESULTS"]); t0 = time.time()
runs = sorted(glob.glob(str(R / a.exp / f"{a.exp}_{a.method}_certify_n*_s*/metrics.json")))
per = []
for p in runs:
    m = json.load(open(p)); mm = m["metrics"]
    if "e57_counts" not in mm: continue
    per.append({"run": Path(p).parent.name, "seed": m["manifest"]["seed"], "n": mm["n"], "counts": mm["e57_counts"],
                "rates": {k: mm[f"e57_{k}"] for k in ("c_ext", "c_link", "c_elig", "p_local", "p_joint_given_elig", "p_joint_all")}})
keys = [("c_ext", "Nonempty extraction, $C_{\\mathrm{ext}}$"), ("c_link", "Assertion linking, $C_{\\mathrm{link}}$"), ("c_elig", "Response eligibility, $C_{\\mathrm{elig}}$"),
        ("p_local", "Local pass, $P_{\\mathrm{local}}$"), ("p_joint_given_elig", "Eligible joint pass, $P_{\\mathrm{joint}\\mid\\mathrm{elig}}$"), ("p_joint_all", "All-response joint pass, $P_{\\mathrm{joint,all}}$")]
summary = {}
for k, _ in keys:
    v = [r["rates"][k] for r in per if r["rates"][k] is not None]
    summary[k] = {"mean_pct": 100 * st.mean(v) if v else None, "sd_pct": (100 * st.stdev(v) if len(v) > 1 else 0.0) if v else None, "n_runs": len(v), "n_runs_na": len(per) - len(v)}
out = R / a.exp / f"{a.exp}_verification_coverage_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": a.exp, "model": a.method, "benchmark": "verification_coverage", "n": len(per), "seed": 0, "sources": [r["run"] for r in per], "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": {"summary": summary, "per_run": per}}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(f"% {a.method}: {len(per)} runs ({', '.join(r['run'] for r in per)}); captions, COCO val2014 probe n=200 per seed; local margin 0.05, tau_evidence 0.5")
for k, lab in keys:
    sm = summary[k]
    cell = "n/a" if sm["mean_pct"] is None else f"{sm['mean_pct']:.1f} $\\pm$ {sm['sd_pct']:.1f}" + (f" ({sm['n_runs']}/{len(per)} runs defined)" if sm["n_runs_na"] else "")
    print(f"{lab} & {cell} \\\\")
print("% per-run numerators/denominators:")
for r in per:
    c = r["counts"]; print(f"%  seed {r['seed']}: responses {c['n_resp']}, nonempty {c['n_ext_nonempty']}, assertions {c['n_assert']}, linked {c['n_assert_linked']}, eligible {c['n_elig']}, local-pass assertions {c['n_local_pass']}, joint-pass responses {c['n_joint']} (eligible {c['n_joint_elig']}), symbolic failures {c['n_symbolic_fail']}")
