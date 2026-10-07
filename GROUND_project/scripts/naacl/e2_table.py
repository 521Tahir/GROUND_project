"""E2 — matched visual-calibration / adaptation controls under the v4.2.7 claim rule. Reads POPE (n=1000/seed) and
AMBER-d (n=3000) metrics for: frozen backbone; evidence-only fusion without ontology closure/conflict (no hierarchy lift,
lambda_c = 0; `ground_gx23s_notbox`, DEV-refit fusion); generic write-back control (`ground_e35_writeback_v427`, DEV-refit
fusion); LoRA-only (`ground_e35_lora_only`, no claim branch, unaffected by the claim-rule change); deployed GROUND
(`ground_gx23s`); w/o claim fusion (`ground_gx23s_nofusion`). Trainable parameters/steps from E43 where recorded."""
import glob, json, os, statistics as st, csv, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
ROWS = [("Frozen backbone Qwen2.5-VL-7B (no training)", "qwen2_5_vl_7b", "0 trainable"), ("Evidence-only binary fusion, no T-Box closure/conflict (lens + DEV-refit fusion; v4.2.7)", "ground_gx23s_notbox", "20.7 M GROUND modules (same checkpoints)"),
        ("Generic learned write-back correction (E35 ckpts; DEV-refit fusion; v4.2.7)", "ground_e35_writeback_v427", "write-back matrices + router/projection (E35)"), ("LoRA-only, same data/budget (E35; no claim branch)", "ground_e35_lora_only", "LoRA r=64 on q,k,v,o,gate,up,down"),
        ("GROUND deployed (v4.2.7, config A)", "ground_gx23s", "20.7 M (router 2.18 M, projection 0.92 M, AGCA 15.42 M, vis_router 2.18 M)"), ("  GROUND w/o claim fusion (inference-only)", "ground_gx23s_nofusion", "same checkpoints"),
        ("GROUND legacy runtime (v4.2.5)", "ground_gx23", "same checkpoints"), ("  no T-Box, legacy runtime (E29, v4.2.5)", "ground_gx23_notbox", "same checkpoints"), ("  write-back, legacy claim path (E35, v4.2.5)", "ground_e35_writeback", "")]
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
KEYS = [("POPE acc", "pope", "accuracy", 100), ("POPE-R F1", "pope", "f1_random", 100), ("POPE-P F1", "pope", "f1_popular", 100), ("POPE-A F1", "pope", "f1_adversarial", 100),
        ("POPE-A prec", "pope", "precision_adversarial", 100), ("POPE-A rec", "pope", "recall_adversarial", 100), ("yes-rate", "pope", "yes_rate", 100), ("AMBER-d F1", "amber_d", "descriminative_task_f1", 1)]
table, records = [], []
for label, m, params in ROWS:
    row = {"method": label, "key": m, "params": params}
    for name, bench, key, sc in KEYS:
        rr = runs(m, bench); vals = [x[0][key] * sc for x in rr.values() if key in x[0]]
        row[name] = ms(vals); row[name + "_src"] = [x[1] for x in rr.values()]
        for s, (mm, src) in rr.items():
            if key in mm: records.append({"experiment": "E2", "variant": m, "seed": s, "benchmark": bench, "metric": key, "value": mm[key], "source": src})
    table.append(row)
hdr = f"{'Control':78s}" + "".join(f"{k[0]:>16s}" for k in KEYS); lines = [hdr]
for r in table: lines.append(f"{r['method']:78s}" + "".join(f"{f(r[k[0]]):>16s}" for k in KEYS))
txt = "\n".join(lines); print(txt)
exp = RUN_ROOT / "experiments" / "E2_matched_controls"; exp.mkdir(parents=True, exist_ok=True)
json.dump({"rows": table, "note": __doc__, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(exp / "metrics.json", "w"), indent=1, default=str)
if records:
    with open(exp / "metrics.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(records[0].keys())); w.writeheader(); w.writerows(records)
(exp / "results.md").write_text("# E2 — matched controls under the v4.2.7 claim rule\n\n```\n" + txt + "\n```\n\n" + "\n".join(f"- {r['method']}: {r['params']}" for r in table) + "\n\nAll rows: same backbone, same benchmark files/harness/seeds; controls' fusion coefficients fitted on the same DEV pool (presence_dev n=600) with the same procedure; inference knobs frozen. Visual evidence (image) is never removed.\n")
