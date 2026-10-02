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
        ax.set_title(t, fontsize=7.6, loc="left"); mm = _mass(a, r, cname)
        ax.annotate(f"mass on {cname} boxes {mm:.2f}" if not np.isnan(mm) else f"no ABox entity for {cname}", (0.02, 0.03), xycoords="axes fraction", fontsize=6.6, color=S.INK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=S.GRID, lw=0.4, alpha=0.9))
    ax = axs[i, 3]; bk = f"bias_L{layer}_q{q}"
    if bk in z.files:
        b = z[bk]; lim = np.abs(b).max() + 1e-9; ax.imshow(img, alpha=0.35); ax.imshow(b, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", [S.DIV_NEG, "#ffffff00", S.DIV_POS]), extent=(0, W, H, 0), alpha=0.85, vmin=-lim, vmax=lim, interpolation="nearest"); ax.set_title(f"AGCA bias b (|b|max {lim:.2f}; {(np.abs(b) > 0.1).mean()*100:.1f}% of cells with |b| > 0.1)", fontsize=7.6, loc="left")
    else: ax.text(0.5, 0.5, "bias not captured", ha="center", va="center", transform=ax.transAxes, color=S.MUTED)
    ax.axis("off")
fig.suptitle(f"AGCA attention at the emitting position of a probe-concept mention (E48; teacher-forced DEV captions, head-averaged, layer {layer}); ABox boxes of the mentioned concept in blue", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
print(S.save(fig, "fig_attention"))

# ---- quantitative summary over all captured images / mentions / layers + E48 stats JSON (R1) ----
import hashlib, time
from datetime import datetime, timezone
sys.path.insert(0, os.environ["GROUND_ROOT"]); from ground.eval.harness import git_state
t0 = time.time(); rows = []
for r in index:
    z = np.load(d / f"img{r['image_id']}.npz")
    for q, cname in r["mentions"]:
        for li in r["layers"]:
            k0, k1, kb = f"attn_lam0.0_L{li}_q{q}", f"attn_{lam_dep}_L{li}_q{q}", f"bias_L{li}_q{q}"
            if k0 not in z.files or k1 not in z.files: continue
            a0, a1 = z[k0], z[k1]; m0, m1 = _mass(a0, r, cname), _mass(a1, r, cname)
            b = z[kb] if kb in z.files else None
            rows.append({"image_id": r["image_id"], "concept": cname, "layer": li, "mass0": m0, "mass1": m1, "l1_change": float(np.abs(a1 - a0).sum()), "max_change": float(np.abs(a1 - a0).max()),
                         "bias_nonzero_frac": float((np.abs(b) > 0.1).mean()) if b is not None else None, "bias_absmax": float(np.abs(b).max()) if b is not None else None, "bias_mean_nonzero": float(np.abs(b).mean()) if b is not None else None})
l1 = np.array([x["l1_change"] for x in rows]); mx = np.array([x["max_change"] for x in rows]); has = [x for x in rows if not np.isnan(x["mass0"])]
m0 = np.array([x["mass0"] for x in has]); m1 = np.array([x["mass1"] for x in has]); bz = np.array([x["bias_nonzero_frac"] for x in rows if x["bias_nonzero_frac"] is not None]); bm = np.array([x["bias_mean_nonzero"] for x in rows if x["bias_mean_nonzero"] is not None])
metrics = {"n_images": len(index), "n_mention_layer_pairs": len(rows), "lambda_deployed": float(lam_dep[3:]), "layers": index[0]["layers"], "attn_l1_change_mean": float(l1.mean()), "attn_l1_change_max": float(l1.max()), "attn_max_cell_change_mean": float(mx.mean()),
           "n_with_abox_entity": len(has), "mass_on_mention_boxes_lam0_mean": float(m0.mean()) if len(has) else None, "mass_on_mention_boxes_lamdep_mean": float(m1.mean()) if len(has) else None, "mass_delta_mean": float((m1 - m0).mean()) if len(has) else None,
           "bias_nonzero_frac_mean": float(bz.mean()) if len(bz) else None, "bias_mean_abs": float(bm.mean()) if len(bm) else None, "bias_absmax_mean": float(np.mean([x["bias_absmax"] for x in rows if x["bias_absmax"] is not None])) if len(bz) else None}
out = R / "E48" / "E48_attention_stats_s0"; out.mkdir(parents=True, exist_ok=True)
man = {"run_id": out.name, "exp": "E48", "model": "analysis_attention_stats", "benchmark": "attention", "seed": 0, "n": len(rows), "source": str(d), "git": git_state(Path(os.environ["GROUND_ROOT"])), "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(), "wall_s": time.time() - t0}
js = json.dumps({"manifest": man, "metrics": metrics}, indent=1); (out / "metrics.json").write_text(js); (out / "run_manifest.json").write_text(json.dumps(man, indent=1)); (out / "metrics.sha").write_text(hashlib.sha256(js.encode()).hexdigest()[:16])
print(json.dumps(metrics, indent=1))
fig2, axs2 = plt.subplots(1, 3, figsize=(10, 2.8))
ax = axs2[0]; ax.plot([0, 1], [0, 1], color=S.MUTED, lw=0.8, ls="--"); ax.scatter(m0, m1, s=14, color=S.GROUND, alpha=0.75, linewidths=0); ax.set_xlabel("attention mass on the mention's ABox boxes, λ = 0"); ax.set_ylabel(f"same, λ = {lam_dep[3:]}"); ax.set_xlim(0, max(1e-3, m0.max(), m1.max()) * 1.1); ax.set_ylim(0, max(1e-3, m0.max(), m1.max()) * 1.1); ax.set_aspect("equal"); ax.set_title(f"mass on the mention boxes ({len(has)} pairs with an entity)", fontsize=8.5)
ax = axs2[1]; ax.hist(l1, bins=30, color=S.BACKBONE, alpha=0.85); ax.set_xlabel("L1 change of the visual attention row (λ=0 → deployed)"); ax.set_ylabel("mention × layer"); ax.set_title(f"attention-row L1 change: mean {l1.mean():.3f}", fontsize=8.5)
ax = axs2[2]; ax.hist(100 * bz, bins=30, color=S.MUTED, alpha=0.85); ax.set_xlabel("% of visual cells with |bias| > 0.1"); ax.set_ylabel("mention × layer"); ax.set_title(f"{100*bz.mean():.0f}% of cells with |b| > 0.1; mean |b| {bm.mean():.2f}, mean max |b| {np.mean([x["bias_absmax"] for x in rows if x["bias_absmax"] is not None]):.2f}", fontsize=8.5)
fig2.suptitle(f"AGCA effect summary over {len(index)} DEV images, {len(rows)} mention×layer pairs (E48): the deployed bias (λ = {lam_dep[3:]}) leaves the attention rows essentially unchanged", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
print(S.save(fig2, "fig_attention_stats"))
