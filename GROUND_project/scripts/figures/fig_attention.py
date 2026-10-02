"""E48 — AGCA attention maps. For DEV images with a probe-concept mention, the head-averaged attention from the emitting
position q−1 to the visual tokens at an AGCA layer, with the ontology bias off (λ=0) and on (deployed λ), plus the
captured bias map itself and the ABox entities. Rows: first N images in capture order (no selection by appearance)."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(__file__)); import style as S
S.use(); R = Path(os.environ["GROUND_RESULTS"])
d = Path(sorted(glob.glob(str(R / "E48" / "E48_ground_gx23_attention_s0")))[-1]); index = json.load(open(d / "index.json"))
N = int(os.environ.get("E48_ROWS", 4)); recs = index[:N]; layer = recs[0]["layers"][0]
lam_keys = sorted({k.split("_")[1] for r in recs for k in np.load(d / f"img{r['image_id']}.npz").files if k.startswith("attn_lam")})
lam_dep = [k for k in lam_keys if k != "lam0.0"][0]
def _mass(a, r, cname):
    gh, gw = a.shape; m = np.zeros_like(a, dtype=bool)
    for e in r.get("entities", []):
        if e["concept"] != cname: continue
        x0, y0, x1, y1 = e["bbox"]; m[int(y0 * gh):max(int(np.ceil(y1 * gh)), int(y0 * gh) + 1), int(x0 * gw):max(int(np.ceil(x1 * gw)), int(x0 * gw) + 1)] = True
    return float(a[m].sum() / max(a.sum(), 1e-9)) if m.any() else float("nan")
fig, axs = plt.subplots(N, 4, figsize=(10.5, 2.55 * N))
for i, r in enumerate(recs):
    z = np.load(d / f"img{r['image_id']}.npz"); img = plt.imread(d / f"img{r['image_id']}.jpg"); H, W = img.shape[:2]; q, cname = r["mentions"][0]; g = tuple(r["grid"])
    ax = axs[i, 0]; ax.imshow(img); ax.axis("off"); ax.set_title(f"COCO {r['image_id']} · mention “{cname}” (q={q})", fontsize=8, loc="left")
    for e in r.get("entities", [])[:8]:
        x0, y0, x1, y1 = e["bbox"]; colr = S.GROUND if e["concept"] == cname else S.MUTED
        ax.add_patch(Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False, edgecolor=colr, lw=1.0 if e["concept"] == cname else 0.6))
        if e["concept"] == cname: ax.annotate(f"{e['concept']} {e['prob']:.2f}", (x0 * W, y0 * H), xytext=(1, -1), textcoords="offset points", fontsize=6, color="white", va="top", bbox=dict(boxstyle="square,pad=0.1", fc=colr, ec="none"))
    a0 = z[f"attn_lam0.0_L{layer}_q{q}"]; a1 = z[f"attn_{lam_dep}_L{layer}_q{q}"]; vmax = max(a0.max(), a1.max())
    for j, (a, t) in enumerate(((a0, f"attention, λ = 0 (layer {layer})"), (a1, f"attention, λ = {lam_dep[3:]} (deployed)"))):
        ax = axs[i, j + 1]; ax.imshow(img, alpha=0.35); ax.imshow(a, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#ffffff00"] + list(S.SEQ[1:5])), extent=(0, W, H, 0), alpha=0.85, vmin=0, vmax=vmax, interpolation="nearest"); ax.axis("off")
        ax.set_title(t + f"  (sum on {cname} boxes: {_mass(a, r, cname):.2f})", fontsize=7.6, loc="left")
    ax = axs[i, 3]; bk = f"bias_L{layer}_q{q}"
    if bk in z.files:
        b = z[bk]; lim = np.abs(b).max() + 1e-9; ax.imshow(img, alpha=0.35); ax.imshow(b, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", [S.DIV_NEG, "#ffffff00", S.DIV_POS]), extent=(0, W, H, 0), alpha=0.85, vmin=-lim, vmax=lim, interpolation="nearest"); ax.set_title(f"AGCA bias b (|b|max {lim:.2f})", fontsize=7.6, loc="left")
    else: ax.text(0.5, 0.5, "bias not captured", ha="center", va="center", transform=ax.transAxes, color=S.MUTED)
    ax.axis("off")
fig.suptitle(f"AGCA attention at the emitting position of a probe-concept mention (E48; teacher-forced DEV captions, head-averaged, layer {layer}); ABox boxes of the mentioned concept in blue", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
print(S.save(fig, "fig_attention"))
