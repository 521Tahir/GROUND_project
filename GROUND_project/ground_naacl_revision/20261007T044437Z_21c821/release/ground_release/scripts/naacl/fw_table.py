"""Figure 4 repeats — fixed-weight ontology perturbation (GROUND_TBOX_OVERRIDE; deployed checkpoints gx23_s0-2; logic from the
E09 coverage/corruption T-Boxes; weights/geometry/signatures unchanged). POPE and GQA, n=1000 per seed."""
import glob, json, os, statistics as st, csv
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
def vals(method, bench, key):
    out = {}
    for f in glob.glob(str(R / "*" / f"*_{method}_{bench}_*" / "metrics.json")):
        d = json.load(open(f)); man = d["manifest"]
        if man["model"] != method or str(man.get("benchmark", bench)) != bench or any(t in f for t in ("_superseded", "SMOKE", "DIAG")): continue
        out.setdefault(man["seed"], d["metrics"].get(key))
    return out
rows = []; lines = [f"{'T-Box variant':28s}{'POPE acc':>16s}{'POPE-A F1':>16s}{'GQA acc':>16s}"]
for label, m in [("full (deployed logic)", "ground_gx23s")] + [(v, f"ground_gx23s_fw_{v}") for v in ("cov25", "cov50", "cov75", "cor10", "cor20")]:
    r = {"variant": label}
    for name, b, k in (("pope_acc", "pope", "accuracy"), ("pope_f1_adv", "pope", "f1_adversarial"), ("gqa_acc", "gqa", "accuracy")):
        v = [100 * x for s, x in sorted(vals(m, b, k).items()) if s in (0, 1, 2) and x is not None]; r[name] = (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None
    rows.append(r); f = lambda t: "n/a" if t is None else f"{t[0]:.1f}±{t[1]:.1f}({t[2]})"
    lines.append(f"{label:28s}{f(r['pope_acc']):>16s}{f(r['pope_f1_adv']):>16s}{f(r['gqa_acc']):>16s}")
txt = "\n".join(lines); print(txt)
exp = RUN_ROOT / "experiments" / "FW_perturbation_fixed_weights"; exp.mkdir(parents=True, exist_ok=True)
json.dump({"rows": rows, "note": __doc__}, open(exp / "metrics.json", "w"), indent=1, default=str)
with open(exp / "metrics.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["experiment", "variant", "metric", "mean", "sd", "n"])
    for r in rows:
        for k in ("pope_acc", "pope_f1_adv", "gqa_acc"):
            if r[k]: w.writerow(["FW", r["variant"], k, *r[k]])
(exp / "results.md").write_text("# Fixed-weight ontology perturbations (Figure 4 repeats; seeds 0-2)\n\n```\n" + txt + "\n```\n\nThese perturb only the logic consumed at inference (closures, axiom index, disjointness oracle); the retrained single-seed E09 variants (Stage-I + Stage-II per T-Box) remain the other arm of Figure 4. Missing knowledge (cov*) and incorrect constraints (cor*) are separate conditions.\n")
