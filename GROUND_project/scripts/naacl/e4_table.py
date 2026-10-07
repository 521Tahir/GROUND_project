"""E4 — POES training × inference factorial. Arms (all same data/objectives/budget except the POES step):
 train-on/infer-off = deployed (gx23 ckpts, eta=0; config A POPE = ground_gx23s, config B captions = ground_gx23c8, certify = ground_gx23c)
 train-on/infer-on  = ground_gx23s_poeson / ground_gx23c8_poeson (eta x1, v4.2.7) [+ legacy E21 ground_gx23_poeson]
 train-off/infer-off = ground_e4_poesoff_inferoff (e4_poesoff ckpts: projection trained by the membership hinge only; log_eta untrained = eta_init)
 train-off/infer-on  = ground_e4_poesoff_inferon (DEV-selected multiplier of the UNTRAINED eta_init = 0.05 — disclosed)
Also: DEV sweep table and E47-style step statistics (nonzero-step frequency, step norm, energy change) when available."""
import glob, json, os, statistics as st, csv, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
def runs(method, bench):
    out = {}
    for f in glob.glob(str(R / "*" / f"*_{method}_{bench}_*" / "metrics.json")):
        if any(t in f for t in ("_superseded", "SMOKE", "DIAG")): continue
        d = json.load(open(f)); man = d["manifest"]
        if man["model"] != method or str(man.get("benchmark", bench)) != bench: continue
        out.setdefault(man["seed"], (d["metrics"], f))
    return out
def ms(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None
def f(t, nd=1): return "n/a" if t is None else f"{t[0]:.{nd}f}±{t[1]:.{nd}f}({t[2]})"
ARMS = [("train-ON / infer-OFF (deployed, eta=0)", {"pope": "ground_gx23s", "captions": "ground_gx23c8", "certify": "ground_gx23c"}),
        ("train-ON / infer-ON (eta x1, v4.2.7)", {"pope": "ground_gx23s_poeson", "captions": "ground_gx23c8_poeson", "certify": None}),
        ("train-ON / infer-ON (eta x1, legacy v4.2.5, E21)", {"pope": "ground_gx23_poeson", "captions": "ground_gx23_poeson", "certify": "ground_gx23_poeson"}),
        ("train-OFF / infer-OFF", {"pope": "ground_e4_poesoff_inferoff", "captions": "ground_e4_poesoff_inferoff", "certify": "ground_e4_poesoff_inferoff"}),
        ("train-OFF / infer-ON (DEV-selected eta multiplier)", {"pope": "ground_e4_poesoff_inferon", "captions": "ground_e4_poesoff_inferon", "certify": "ground_e4_poesoff_inferon"})]
COLS = [("POPE acc", "pope", "accuracy", 100), ("POPE-A F1", "pope", "f1_adversarial", 100), ("CHAIR_s↓", "captions", "chair_s", 100), ("CHAIR_i↓", "captions", "chair_i", 100), ("OCR-in (legacy ckr)", "captions", "ocr_in", 100), ("CCR_assert", "certify", "ccr_assertion", 100)]
rows, recs = [], []
for label, m in ARMS:
    row = {"arm": label}
    for name, bench, key, sc in COLS:
        meth = m.get(bench); rr = runs(meth, bench) if meth else {}
        vals = [x[0][key] * sc for x in rr.values() if key in x[0]]; row[name] = ms(vals)
        for s, (mm, src) in rr.items():
            if key in mm: recs.append({"experiment": "E4", "arm": label, "method": meth, "seed": s, "benchmark": bench, "metric": key, "value": mm[key], "source": src})
    rows.append(row)
lines = [f"{'Arm':58s}" + "".join(f"{c[0]:>20s}" for c in COLS)] + [f"{r['arm']:58s}" + "".join(f"{f(r[c[0]]):>20s}" for c in COLS) for r in rows]
dev = {}
for fpath in glob.glob(str(R / "E4DEV" / "E4DEV_ground_e4_poesoff_eta*_dev_presence_dev_n600_s*" / "metrics.json")):
    d = json.load(open(fpath)); dev.setdefault(d["manifest"]["model"], []).append(100 * d["metrics"]["accuracy"])
lines += ["", "DEV step-size sweep (presence_dev n=600, train-OFF ckpts): " + "; ".join(f"{k.replace('ground_e4_poesoff_','').replace('_dev','')}: {st.mean(v):.2f}±{(st.stdev(v) if len(v)>1 else 0):.2f} (n={len(v)})" for k, v in sorted(dev.items()))]
mv = {}
for fpath in glob.glob(str(R / "E47" / "E47_ground_e4_poesoff_*" / "metrics.json")) + glob.glob(str(R / "E47" / "E47_ground_gx23_*" / "metrics.json")):
    d = json.load(open(fpath)); mv[d["manifest"]["model"] + f"_s{d['manifest']['seed']}"] = {k: v for k, v in d["metrics"].items() if isinstance(v, (int, float))}
if mv: lines += ["", "POES step statistics (E47 protocol; eta x1):"] + [f"  {k}: " + ", ".join(f"{a}={b:.4g}" for a, b in list(v.items())[:8]) for k, v in sorted(mv.items())]
txt = "\n".join(lines); print(txt)
exp = RUN_ROOT / "experiments" / "E4_poes_factorial"; exp.mkdir(parents=True, exist_ok=True)
json.dump({"rows": rows, "dev_sweep": dev, "movement": mv, "note": __doc__}, open(exp / "metrics.json", "w"), indent=1, default=str)
if recs:
    with open(exp / "metrics.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
(exp / "results.md").write_text("# E4 — POES training × inference factorial\n\n```\n" + txt + "\n```\n\nMatched: same Stage-II data, objectives (task CE + routing CE + membership hinge), budget and backbone; the only difference is whether the POES step is applied during training (train-ON differentiates through it). Infeasibility note: a train-OFF checkpoint has an untrained step size (eta_init = 0.05), so the infer-ON arm uses a DEV-selected multiplier of that value — not a trained scale.\n")
