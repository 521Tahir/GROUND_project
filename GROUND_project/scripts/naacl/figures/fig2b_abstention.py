"""Figure 2 (revision, right panel) — router abstention and calibration at non-mention vs mention positions (E6 abstention audit)."""
import glob, json, os, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S; S.use()
R = os.environ["GROUND_RESULTS"]; fs = sorted(glob.glob(f"{R}/E6/E6_gx23_s*_abstention_n*_s*/metrics.json"))
if not fs: sys.exit("no abstention run")
m = json.load(open(fs[-1]))["metrics"]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
ax = axs[0]; ax.bar([0, 1], [m["mention_mean_p"], m["nonmention_mean_p"]], color=[S.GROUND, S.MUTED], width=0.55); ax.set_xticks([0, 1]); ax.set_xticklabels([f"mention\n(n={m['mention_positions']})", f"non-mention\n(n={m['nonmention_positions']})"], fontsize=8)
ax.set_ylabel("mean routing probability p_t", fontsize=8); ax.set_ylim(0, 1); ax.set_title("Abstention gate by position type", fontsize=9); ax.grid(axis="x", visible=False)
for i, v in enumerate([m["mention_routed_frac(p>0.5)"], m["nonmention_routed_frac(p>0.5)"]]): ax.annotate(f"routed (p>0.5): {100*v:.0f}%", (i, 0.05), ha="center", fontsize=7.5, color=S.INK)
ax = axs[1]; vals = [m["top1_acc_at_mention"], m["top5_acc_at_mention"], m["top8_acc_at_mention"], m["abstention_precision"], m["abstention_recall"]]
bars = ax.bar(range(5), vals, color=[S.GROUND] * 3 + [S.OTHER] * 2, width=0.6); S.bar_value_labels(ax, bars, "{:.2f}")
ax.set_xticks(range(5)); ax.set_xticklabels(["top-1", "top-5", "top-8", "abst. prec.", "abst. recall"], fontsize=8); ax.set_ylim(0, 1.1); ax.set_title(f"Retrieval at mentions; abstention P/R (ECE of p_t as mention predictor = {m['ece_p_as_mention_predictor']:.3f})", fontsize=8.5); ax.grid(axis="x", visible=False)
fig.suptitle(f"Router audit on {m['n_images']} DEV images (teacher-forced own captions, emitting position q−1)", x=0.01, ha="left", fontsize=8, color=S.INK2)
print(S.save(fig, "fig2b_abstention"))
