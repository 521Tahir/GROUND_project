"""E47 — what the trained POES step does to the hidden state (η×1, the trained step; the deployed scale is η=0).
Paired box-energy before/after at category mentions, the cosine between h and h', the relative step size, and the
fraction of states inside the mentioned concept's box before vs after."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S
S.use(); R = Path(os.environ["GROUND_RESULTS"])
d = sorted(glob.glob(str(R / "E47" / "E47_ground_gx23_poes_movement_n*_s0")))[-1]; z = np.load(d + "/movement.npz"); m = json.load(open(d + "/metrics.json"))["metrics"]
fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
ax = axs[0]; eb, ea = z["e_before"], z["e_after"]; lim = max(eb.max(), ea.max()) * 1.05
ax.plot([0, lim], [0, lim], color=S.MUTED, lw=0.8, ls="--"); ax.scatter(eb, ea, s=6, color=S.GROUND, alpha=0.45, linewidths=0)
ax.set_xlabel("box energy E(x, B_c) before POES"); ax.set_ylabel("after one POES step"); ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
ax.set_title(f"Energy falls for {100*m['frac_energy_decreased']:.0f}% of {m['n_mentions']} mentions", fontsize=8.5)
ax.annotate(f"mean {m['box_energy_before_mean']:.2f} → {m['box_energy_after_mean']:.2f}", (0.03, 0.95), xycoords="axes fraction", fontsize=7.5, color=S.INK2, va="top")
ax = axs[1]; one_m = np.clip(1 - z["cos"], 1e-6, None); ax.hist(np.log10(one_m), bins=40, color=S.GROUND, alpha=0.85); ax.set_xlabel("log₁₀(1 − cos(h, h′))"); ax.set_ylabel("mentions"); ax.set_title(f"Direction preserved: cos ≥ {m['cos_p05']:.4f} for 95%", fontsize=8.5)
ax.annotate(f"mean cos {m['cos_mean']:.4f}", (0.97, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=7.3, color=S.INK2)
ax = axs[2]; ax.hist(z["rel"], bins=40, color=S.BACKBONE, alpha=0.85); ax.set_xlabel("‖h′ − h‖ / ‖h‖"); ax.set_ylabel("mentions"); ax.set_title(f"Relative step: mean {m['rel_step_mean']:.3f}, p95 {m['rel_step_p95']:.3f}", fontsize=8.5); ax.axvline(0.05, color=S.INK2, lw=0.8, ls="--"); ax.annotate("trust-region cap", (0.05, ax.get_ylim()[1] * 0.9), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=7.3, color=S.INK2)
ax = axs[3]; vals = [100 * m["inside_box_before"], 100 * m["inside_box_after"]]; bars = ax.bar([0, 1], vals, color=[S.MUTED, S.GROUND], width=0.6); S.bar_value_labels(ax, bars)
ax.set_xticks([0, 1]); ax.set_xticklabels(["before", "after"]); ax.set_ylabel("% of states inside the\nmentioned concept's box"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False); ax.set_title("Box membership of x = Π(h)", fontsize=8.5)
fig.suptitle("POES movement at category mentions (E47; DEV COCO captions, teacher-forced, trained step η₀×1; the deployed configuration uses η = 0 so the hidden state is left unchanged at inference)", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
print(S.save(fig, "fig_poes"))
