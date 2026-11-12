"""E51 — geometry dimension sensitivity d ∈ {64, 128, 256} (seed 0): Stage-1 fidelity, CCR_assert, POPE-adv F1, CHAIR_s / OCR-in.
d = 128 is the deployed model (geometry_v23_s0 / gx23_s0); d = 64 and 256 come from scripts/e51_dims_chain.sh
(method names ground_gx23_d64 / ground_gx23_d256, exp E51). Pending cells are drawn as 'pending'."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S
S.use(); R = Path(os.environ["GROUND_RESULTS"]); CK = Path(os.environ["GROUND_CKPT"])
def one(pat, key, scale=100):
    ps = [p for p in glob.glob(str(R / pat / "metrics.json")) if "_superseded" not in p]
    if not ps: return None
    m = json.load(open(ps[0]))["metrics"]; return m[key] * scale if key in m else None
dims = [64, 128, 256]
def meth(d): return "ground_gx23" if d == 128 else f"ground_gx23_d{d}"
def geo(d): return CK / ("geometry_v23_s0" if d == 128 else f"geometry_v23_d{d}_s0")
rows = {}
for d in dims:
    f = geo(d) / "stage1_metrics.json"; fid = json.load(open(f))["fidelity_final"] * 100 if f.exists() else None
    E = "E19/E19" if d == 128 else "E51/E51"     # d=128 = the canonical deployed run (E19); d=64/256 from the E51 chain
    rows[d] = {"fidelity": fid, "ccr": one(f"{E}_{meth(d)}_certify_n200_s0", "ccr_assertion"), "pope": one(f"{E}_{meth(d)}_pope_n1000_s0", "f1_adversarial"),
               "chair": one(f"{E}_{meth(d)}_captions_n500_s0", "chair_s"), "ocr": one(f"{E}_{meth(d)}_captions_n500_s0", "ocr_in")}
panels = [("fidelity", "Stage-1 fidelity (%)", False), ("pope", "POPE-adv F1", False), ("ccr", "CCR_assert (%)", False), ("chair", "CHAIR_s ↓", True), ("ocr", "OCR-in ↑", False)]
fig, axs = plt.subplots(1, 5, figsize=(12, 2.7))
for ax, (k, lab, lower) in zip(axs, panels):
    xs = [d for d in dims if rows[d][k] is not None]; ys = [rows[d][k] for d in xs]
    ax.plot(xs, ys, "-o", color=S.GROUND, ms=5, lw=1.4)
    for d, y in zip(xs, ys): ax.annotate(f"{y:.1f}", (d, y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.3, color=S.INK2)
    for d in dims:
        if rows[d][k] is None: ax.annotate("pending", (d, np.mean(ys) if ys else 0), ha="center", va="center", fontsize=7, color=S.MUTED)
    ax.set_xscale("log", base=2); ax.set_xticks(dims); ax.set_xticklabels([str(d) for d in dims]); ax.set_xlabel("d_E = d_H"); ax.set_ylabel(lab); ax.set_xlim(48, 340)
    if ys: ax.set_ylim(min(ys) - (max(ys) - min(ys) + 2) * 0.6, max(ys) + (max(ys) - min(ys) + 2) * 0.6)
    ax.axvline(128, color=S.GRID, lw=0.8); 
axs[0].annotate("deployed", (128, axs[0].get_ylim()[0]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=S.INK2)
fig.suptitle("Geometry dimension sensitivity (E51; seed 0; Stage 1 + Stage 2 retrained per d; v23c T-Box)", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
print(S.save(fig, "fig_dims")); print(json.dumps(rows, indent=0))
