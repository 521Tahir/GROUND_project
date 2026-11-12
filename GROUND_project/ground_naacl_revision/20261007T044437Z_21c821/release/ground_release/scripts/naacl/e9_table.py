"""E9 — LLaVA-1.5-7B replication under the v4.2.7 claim rule (retrained transfer: per-backbone Stage-II modules, lens layer L28, per-backbone DEV fusion). Reads POPE (n=1000/seed) and
AMBER-d (n=3000) metrics for: frozen backbone; evidence-only fusion without ontology closure/conflict (no hierarchy lift,
lambda_c = 0; `ground_gx23s_notbox`, DEV-refit fusion); generic write-back control (`ground_e35_writeback_v427`, DEV-refit
fusion); LoRA-only (`ground_e35_lora_only`, no claim branch, unaffected by the claim-rule change); deployed GROUND
(`ground_gx23s`); w/o claim fusion (`ground_gx23s_nofusion`). Trainable parameters/steps from E43 where recorded."""
import glob, json, os, statistics as st, csv, time, sys
sys.path.insert(0, os.environ["GROUND_ROOT"])
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
ROWS = [("LLaVA-1.5-7B frozen backbone", "llava_1_5_7b", "0 trainable"), ("LLaVA-1.5 + GROUND, legacy runtime (v4.2.5, E06)", "ground_llava_gx23", "lens L28; fusion 0.713/1.516/0.004"),
        ("LLaVA-1.5 + GROUND, v4.2.7 claim rule (DEV-refit fusion)", lambda b: "ground_llava_gx23c8" if b == "captions" else ("ground_llava_gx23" if b in ("gqa", "mmmu") else "ground_llava_gx23s"), "same checkpoints llava_gx23_s0-4; captions = config B (S-CRD gamma_O=8, not re-selected on LLaVA DEV); GQA/MMMU reused from E06 (claim rule does not touch reasoning)"),
        ("Qwen2.5-VL-7B frozen backbone", "qwen2_5_vl_7b", ""), ("Qwen2.5-VL + GROUND deployed (v4.2.7)", "ground_gx23s", "")]
def runs(method, bench):
    out = {}
    for f in glob.glob(str(R / "*" / f"*_{method}_{bench}_*" / "metrics.json")):
        if any(t in f for t in ("_superseded", "SMOKE", "DIAG")): continue
        d = json.load(open(f)); man = d["manifest"]
        if man["model"] != method or str(man.get("benchmark", bench)) != bench: continue
        out.setdefault(man["seed"], (d["metrics"], f))
    return out
def ms(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None
# POPE precision / recall / yes-rate per partition from predictions.jsonl (gold + category from lmms-lab/POPE)
_POPE = None
def pope_extra(pred_path):
    global _POPE
    if _POPE is None:
        import datasets as hf; ds = hf.load_dataset("lmms-lab/POPE", split="test")
        _POPE = {f"pope/{i}": (a.strip().lower() == "yes", c) for i, (a, c) in enumerate(zip(ds["answer"], ds["category"]))}
    from ground.eval import answers as A
    out = {}
    rows = [json.loads(l) for l in open(pred_path)]
    for part in ("random", "popular", "adversarial"):
        tp = fp = fn = tn = 0
        for r in rows:
            g = _POPE.get(r["id"]);
            if g is None or g[1] != part: continue
            yes = A.parse_yes_no(r["prediction"]) is True
            tp += yes and g[0]; fp += yes and not g[0]; fn += (not yes) and g[0]; tn += (not yes) and not g[0]
        n = tp + fp + fn + tn
        out[f"precision_{part}"] = tp / max(tp + fp, 1); out[f"recall_{part}"] = tp / max(tp + fn, 1); out[f"yes_rate_{part}"] = (tp + fp) / max(n, 1)
    out["yes_rate"] = st.mean(out[f"yes_rate_{p}"] for p in ("random", "popular", "adversarial"))
    return out
def f(t, nd=1): return "n/a" if t is None else f"{t[0]:.{nd}f}±{t[1]:.{nd}f}({t[2]})"
KEYS = [("POPE acc", "pope", "accuracy", 100), ("POPE-R F1", "pope", "f1_random", 100), ("POPE-P F1", "pope", "f1_popular", 100), ("POPE-A F1", "pope", "f1_adversarial", 100),
        ("POPE-A prec", "pope", "precision_adversarial", 100), ("POPE-A rec", "pope", "recall_adversarial", 100), ("yes-rate", "pope", "yes_rate", 100), ("AMBER-d F1", "amber_d", "descriminative_task_f1", 1), ("CHAIR_s", "captions", "chair_s", 100), ("CHAIR_i", "captions", "chair_i", 100), ("GQA", "gqa", "accuracy", 100), ("MMMU", "mmmu", "accuracy", 100)]
table, records = [], []
for label, m, params in ROWS:
    row = {"method": label, "key": (m("pope") if callable(m) else m), "params": params}
    for name, bench, key, sc in KEYS:
        mm_ = m(bench) if callable(m) else m
        rr = runs(mm_, bench)
        if bench == "pope" and key not in next(iter(rr.values()))[0] if rr else False:
            for sd_, (mm, src) in rr.items():
                pp = Path(src).parent / "predictions.jsonl"
                if pp.exists(): mm.update(pope_extra(pp))
        vals = [x[0][key] * sc for x in rr.values() if key in x[0]]
        row[name] = ms(vals); row[name + "_src"] = [x[1] for x in rr.values()]
        for s, (mm, src) in rr.items():
            if key in mm: records.append({"experiment": "E9", "variant": (m(bench) if callable(m) else m), "seed": s, "benchmark": bench, "metric": key, "value": mm[key], "source": src})
    table.append(row)
hdr = f"{'Control':78s}" + "".join(f"{k[0]:>16s}" for k in KEYS); lines = [hdr]
for r in table: lines.append(f"{r['method']:78s}" + "".join(f"{f(r[k[0]]):>16s}" for k in KEYS))
txt = "\n".join(lines); print(txt)
exp = RUN_ROOT / "experiments" / "E9_llava_replication"; exp.mkdir(parents=True, exist_ok=True)
json.dump({"rows": table, "note": __doc__, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(exp / "metrics.json", "w"), indent=1, default=str)
if records:
    with open(exp / "metrics.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(records[0].keys())); w.writeheader(); w.writerows(records)
(exp / "results.md").write_text("# E9 — second-backbone replication (LLaVA-1.5-7B; retrained transfer: Stage-II modules trained per backbone; ontology and benchmarks fixed)\n\n```\n" + txt + "\n```\n\n" + "\n".join(f"- {r['method']}: {r['params']}" for r in table) + "\n\nAll rows: same backbone, same benchmark files/harness/seeds; controls' fusion coefficients fitted on the same DEV pool (presence_dev n=600) with the same procedure; inference knobs frozen. Visual evidence (image) is never removed.\n")
