"""Figure (E3) — axiom intervention: flip rate and mean |ΔP(yes)| per claim kind under relevant removal, matched irrelevant
removal and restoration; caption mention rates of the dependent ancestor under T0 / T_rel / T_irr. Reads E3 metrics JSON."""
import glob, json, os, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S; S.use()
R = os.environ["GROUND_RESULTS"]
fs = sorted(glob.glob(f"{R}/E3/E3_*_axiom_intervention_*/metrics.json"))
if not fs: sys.exit("no E3 runs")
cl = [f for f in fs if "_captions_" not in f and "_claims_" not in f] or fs; cp = [f for f in fs if "_captions_" in f]
m = json.load(open(cl[-1]))["metrics"]
if cp: m["captions"] = json.load(open(cp[-1]))["metrics"]["captions"]; m["caption_source"] = cp[-1]
kinds = ["dep", "self", "coexist", "unrel"]; conds = [("T_rel", "relevant removal", S.DIV_NEG), ("T_irr", "matched irrelevant removal", S.MUTED), ("T_rest", "restoration", S.OTHER)]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0)); x = np.arange(len(kinds)); w = 0.26
for ax, (metric, lab, nd) in zip(axs[:2], (("flip_rate", "answer flip rate", 1), ("mean_abs_dP_yes", "mean |ΔP(yes)| (fused)", 3))):
    for i, (c, cl, col) in enumerate(conds):
        ys = [(m["claims"][k].get(c) or {}).get(metric) for k in kinds]; ys = [0 if v is None else v for v in ys]
        bars = ax.bar(x + (i - 1) * w, ys, width=w, color=col, label=cl); S.bar_value_labels(ax, bars, "{:.2f}" if nd == 1 else "{:.3f}")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}\n(n={m['claims'][k]['n_claims']})" for k in kinds], fontsize=8); ax.set_ylabel(lab, fontsize=8); ax.grid(axis="x", visible=False)
axs[0].legend(fontsize=7, loc="upper right")
ax = axs[2]; cc = [("T0", S.GROUND), ("T_rel", S.DIV_NEG), ("T_irr", S.MUTED)]
for i, (c, col) in enumerate(cc):
    v = m["captions"].get(c, {}); ys = [v.get("dep_mention_rate", 0), v.get("C_mention_rate", 0), v.get("gold_retention", 0)]
    bars = ax.bar(np.arange(3) + (i - 1) * w, ys, width=w, color=col, label=c); S.bar_value_labels(ax, bars, "{:.2f}")
ax.set_xticks(np.arange(3)); ax.set_xticklabels(["ancestor D\nmentioned", "concept C\nmentioned", "COCO-gold\nretention"], fontsize=8); ax.set_ylabel("rate in captions (config B, S-CRD on)", fontsize=8); ax.legend(fontsize=7); ax.grid(axis="x", visible=False)
fig.suptitle(f"Axiom intervention (fixed geometry, symbolic channel; {m['n_images']} DEV images, seed 0). Claims: config A (restoration identical: {m['restoration_identical']}). Captions: config B, S-CRD on (run-to-run floor: restoration changes 13.7% of captions)", x=0.01, ha="left", fontsize=8, color=S.INK2)
print(S.save(fig, "fig_e3_intervention"))
