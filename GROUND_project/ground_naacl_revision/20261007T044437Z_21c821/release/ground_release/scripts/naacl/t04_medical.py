"""Table 4 (medical transfer) — recovered provenance + re-evaluation under the current claim rule.
Rows: same-backbone methods on VQA-RAD and SLAKE (accuracy %), GROUND medical (legacy runtime `ground_med_th`, E23) and
GROUND medical under the v4.2.7 entity_strict rule (`ground_med_v427`, E23b; fusion coefficients NOT refit — disclosed).
Medical ontology: SLAKE KG + train labels (see Table XVII caption); evidence head trained on SLAKE train; 5 Stage-II seeds."""
import glob, json, os, statistics as st, csv, time
from pathlib import Path
RUN_ROOT = Path(os.environ["RUN_ROOT"]); R = Path(os.environ["GROUND_RESULTS"])
ROWS = [("Qwen2.5-VL-7B (frozen)", "qwen2_5_vl_7b"), ("VCD", "vcd"), ("OPERA", "opera"), ("SPIN", "spin"), ("KG/Ontology-RAG", "kg_rag"), ("Post-hoc DL verifier", "posthoc_verifier"),
        ("GROUND medical, legacy claim rule (E23)", "ground_med_th"), ("GROUND medical, v4.2.7 claim rule, fusion not refit (E23b)", "ground_med_v427"), ("GROUND medical variant `ground_med` (E23; see Table XVII caption)", "ground_med"), ("GROUND medical variant `ground_med_x` (E23)", "ground_med_x")]
def runs(method, bench):
    out = {}
    for f in glob.glob(str(R / "*" / f"*_{method}_{bench}_*" / "metrics.json")):
        if any(t in f for t in ("_superseded", "SMOKE", "DIAG", "_dev")): continue
        d = json.load(open(f)); man = d["manifest"]
        if man["model"] != method or str(man.get("benchmark", bench)) != bench: continue
        out.setdefault(man["seed"], (d["metrics"], f))
    return out
def ms(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None
f_ = lambda t: "n/a" if t is None else f"{t[0]:.1f}±{t[1]:.1f}({t[2]})"
table, recs = [], []
for label, m in ROWS:
    row = {"method": label, "key": m}
    for b in ("vqa_rad", "slake"):
        rr = runs(m, b); row[b] = ms([100 * x[0]["accuracy"] for x in rr.values() if "accuracy" in x[0]]); row[b + "_n"] = [x[0].get("n") for x in rr.values()][:1]
        for s, (mm, src) in rr.items(): recs.append({"experiment": "T04", "variant": m, "seed": s, "benchmark": b, "metric": "accuracy", "value": mm.get("accuracy"), "n": mm.get("n"), "source": src})
    table.append(row)
lines = [f"{'Method':62s}{'VQA-RAD acc':>16s}{'SLAKE acc':>16s}{'n (VQA-RAD/SLAKE)':>22s}"] + [f"{r['method']:62s}{f_(r['vqa_rad']):>16s}{f_(r['slake']):>16s}{str(r['vqa_rad_n']+r['slake_n']):>22s}" for r in table]
txt = "\n".join(lines); print(txt)
exp = RUN_ROOT / "experiments" / "T04_medical"; exp.mkdir(parents=True, exist_ok=True); tb = RUN_ROOT / "tables" / "table4"; tb.mkdir(parents=True, exist_ok=True)
json.dump({"rows": table, "note": __doc__}, open(exp / "metrics.json", "w"), indent=1, default=str)
if recs:
    with open(exp / "metrics.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
(exp / "results.md").write_text("# T04 — medical transfer\n\n```\n" + txt + "\n```\n\nBaseline rows are frozen decoders (harness seeds). The reviewed PDF's Table 4 (55.3→56.1, 53.0→54.5) does not match these runs. Keep medical transfer out of the main conclusions.\n")
(tb / "table.md").write_text("```\n" + txt + "\n```\n"); json.dump({"sources": [r["source"] for r in recs]}, open(tb / "provenance.json", "w"), indent=1)
