"""E50 — inference-time component grid on one trained checkpoint set (3 seeds each; the full model has 5):
POPE-adv F1 for {claim fusion on/off} × {AGCA on/off} (+ POES on), CHAIR_s and OCR-in for {S-CRD on/off} × {AGCA on/off}.
Also the training-time ablations from Table VII (no-OMP / no-CRD / no-AGCA retrained) for reference, if present."""
import glob, json, os, statistics as st, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S
S.use(); R = Path(os.environ["GROUND_RESULTS"])
def cells(pat, key):
    v = []
    for p in glob.glob(str(R / pat / "metrics.json")):
        if "_superseded" in p: continue
        m = json.load(open(p))["metrics"]
        if key in m: v.append(m[key] * 100)
    return v
def grid(ax, rows, cols, getter, title, lower_better=False, fmt="{:.1f}"):
    M = np.full((len(rows), len(cols)), np.nan); N = np.zeros_like(M, dtype=int)
    for i, (rl, rk) in enumerate(rows):
        for j, (cl, ck) in enumerate(cols):
            v = getter(rk, ck)
            if v: M[i, j] = st.mean(v); N[i, j] = len(v)
    vmin, vmax = np.nanmin(M), np.nanmax(M); cmap = matplotlib.colors.LinearSegmentedColormap.from_list("s", S.SEQ[:5])
    im = ax.imshow(M if not lower_better else -M, cmap=cmap, aspect="auto", vmin=-vmax if lower_better else vmin, vmax=-vmin if lower_better else vmax)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isnan(M[i, j]): ax.text(j, i, "pending", ha="center", va="center", fontsize=7.5, color=S.MUTED); continue
            val = M[i, j]; dark = (val - vmin) / (vmax - vmin + 1e-9) > 0.55 if not lower_better else (vmax - val) / (vmax - vmin + 1e-9) > 0.55
            ax.text(j, i, fmt.format(val) + f"\n(n={N[i, j]})", ha="center", va="center", fontsize=8, color="white" if dark else S.INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols]); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_title(title, fontsize=9); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.0))
# POPE: rows = claim fusion, cols = AGCA
def g_pope(fusion, agca):
    name = {("on", "on"): "ground_gx23", ("on", "off"): "ground_gx23_agcaoff", ("off", "on"): "ground_gx23_nofusion", ("off", "off"): "ground_gx23_nofusion_agcaoff"}[(fusion, agca)]
    return cells(f"E*/E*_{name}_pope_n1000_s*", "f1_adversarial")
grid(axs[0], [("fusion on", "on"), ("fusion off", "off")], [("AGCA on (λ=0.5)", "on"), ("AGCA off (λ=0)", "off")], g_pope, "POPE-adv F1 ↑  (claim fusion × AGCA)")
def g_cap(scrd, agca, key):
    name = {("on", "on"): "ground_gx23", ("on", "off"): "ground_gx23_agcaoff", ("off", "on"): "ground_gx23_noscrd", ("off", "off"): "ground_gx23_noscrd_agcaoff"}[(scrd, agca)]
    return cells(f"E*/E*_{name}_captions_n500_s*", key)
grid(axs[1], [("S-CRD on", "on"), ("S-CRD off", "off")], [("AGCA on", "on"), ("AGCA off", "off")], lambda a, b: g_cap(a, b, "chair_s"), "CHAIR_s ↓  (S-CRD × AGCA)", lower_better=True)
grid(axs[2], [("S-CRD on", "on"), ("S-CRD off", "off")], [("AGCA on", "on"), ("AGCA off", "off")], lambda a, b: g_cap(a, b, "ocr_in"), "OCR-in ↑  (S-CRD × AGCA)")
bb_pope = cells("E*/E*_qwen2_5_vl_7b_pope_n1000_s*", "f1_adversarial"); bb_ch = cells("E*/E*_qwen2_5_vl_7b_captions_n500_s*", "chair_s"); bb_ocr = cells("E*/E*_qwen2_5_vl_7b_captions_n500_s*", "ocr_in")
fig.suptitle(f"Inference-time component grid on the trained GROUND-X checkpoints (E50; seeds 0–2, full model 0–4). Backbone reference: POPE-adv F1 {st.mean(bb_pope):.1f}, CHAIR_s {st.mean(bb_ch):.1f}, OCR-in {st.mean(bb_ocr):.1f}.", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
print(S.save(fig, "fig_components"))
