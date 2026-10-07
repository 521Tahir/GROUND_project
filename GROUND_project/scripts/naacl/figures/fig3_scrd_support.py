"""Figure 3 (revision) — S-CRD effect split by COCO-gold support: for every contested penalty event (p_before >= 0.05) whose
concept maps to a COCO category, we label it SUPPORTED (gold object present in the image) or UNSUPPORTED (absent) and report
(a) mean/median probability drop, (b) suppression rate (p_after < p_before/2), (c) emission: whether the concept name appears
in the final caption (retention of supported content / correction of unsupported content). Data: E49 trace (seed 0, 60 DEV
captions, config B). COCO gold is incomplete: 'unsupported' = not annotated, not necessarily false."""
import glob, json, os, sys, statistics as st
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S; S.use()
sys.path.insert(0, os.environ["GROUND_ROOT"]); from ground.eval.chair import COCO_SYNONYMS
R = Path(os.environ["GROUND_RESULTS"]); RUN_ROOT = Path(os.environ["RUN_ROOT"])
d = Path(sorted(glob.glob(str(R / "E49" / "E49_ground_gx23c_scrd_trace_n*_s0")))[-1])
name2coco = {}
for obj, syns in COCO_SYNONYMS.items():
    for w in [obj] + list(syns): name2coco.setdefault(w.lower(), obj)
ev = {"supported": [], "unsupported": []}
for r in map(json.loads, open(d / "trace.jsonl")):
    gold = set(r["gold_objects"]); cap = (r["caption"] or "").lower()
    for e in r["events"]:
        if e["p_before"] < 0.05: continue
        c = name2coco.get((e.get("concept_name") or "").lower())
        if c is None: continue
        key = "supported" if c in gold else "unsupported"
        ev[key].append({"drop": e["p_before"] - e["p_after"], "rel": (e["p_before"] - e["p_after"]) / e["p_before"], "suppressed": e["p_after"] < 0.5 * e["p_before"], "emitted": (e.get("concept_name") or "").lower() in cap, "conflict": e["weighted_conflict_penalty"] > 0, "visual": e["visual_penalty"] > 0})
stats = {k: {"n": len(v), "mean_drop": st.mean(x["drop"] for x in v), "median_drop": st.median(x["drop"] for x in v), "mean_rel_drop": st.mean(x["rel"] for x in v), "suppression_rate": st.mean(x["suppressed"] for x in v), "emitted_rate": st.mean(x["emitted"] for x in v), "conflict_term_rate": st.mean(x["conflict"] for x in v)} for k, v in ev.items() if v}
print(json.dumps(stats, indent=1))
fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.8)); keys = ["supported", "unsupported"]; cols = [S.GROUND, S.DIV_NEG]
for ax, (metric, lab) in zip(axs, (("mean_drop", "mean probability drop (p_before − p_after)"), ("suppression_rate", "suppression rate (p_after < p_before/2)"), ("emitted_rate", "concept emitted in final caption"))):
    vals = [stats[k][metric] for k in keys]; bars = ax.bar([0, 1], vals, color=cols, width=0.6); S.bar_value_labels(ax, bars, "{:.3f}" if metric == "mean_drop" else "{:.2f}")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"{k}\n(n={stats[k]['n']})" for k in keys], fontsize=8); ax.set_ylabel(lab, fontsize=8); ax.grid(axis="x", visible=False); ax.set_ylim(0, max(vals) * 1.3)
fig.suptitle("S-CRD on contested COCO-checkable tokens, split by gold support (60 DEV captions, seed 0, config B). COCO gold is incomplete: 'unsupported' = not annotated.", x=0.01, ha="left", fontsize=8, color=S.INK2)
out = S.save(fig, "fig3_scrd_support"); print(out)
exp = RUN_ROOT / "experiments" / "E5b_scrd_support"; exp.mkdir(parents=True, exist_ok=True)
json.dump({"source": str(d), "stats": stats, "note": __doc__}, open(exp / "metrics.json", "w"), indent=1)
import csv
with open(exp / "metrics.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["experiment", "support", "metric", "value", "n"]); [w.writerow(["E5b", k, mk, v, stats[k]["n"]]) for k in stats for mk, v in stats[k].items() if mk != "n"]
(exp / "results.md").write_text("# E5b — S-CRD selectivity by gold support (from the E49 trace)\n\n| support | n events | mean drop | median drop | suppression rate | emitted in caption | conflict-term events |\n|---|---|---|---|---|---|---|\n" + "\n".join(f"| {k} | {v['n']} | {v['mean_drop']:.3f} | {v['median_drop']:.3f} | {v['suppression_rate']:.2f} | {v['emitted_rate']:.2f} | {v['conflict_term_rate']:.2f} |" for k, v in stats.items()) + "\n\nIf the supported and unsupported rows are similar, S-CRD suppression is not selective for visual support on this trace.\n")
