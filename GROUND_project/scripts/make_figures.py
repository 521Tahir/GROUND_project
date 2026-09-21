#!/usr/bin/env python3
"""Regenerate manuscript figures from results JSON only (R1). Missing inputs
produce a figure with a "pending" note instead of a fabricated curve.
  Fig 4  ontology coverage/corruption (E09 stage-1 fidelity; POPE-adv when landed)
  Fig 5  inference-knob sweeps on DEV (GXDEV: S-CRD tau, POES eta, AGCA lambda)
  Fig 6  AGCA scaling with |C| (E12)
  Fig 7  Table III per-seed distributions (E19 vs E03/E04 baselines)
  Fig 8  controls: real vs consistently-shuffled vs random (E19/E07)
  Fig 9  reliability diagrams (CAL first-token distributions)
  Fig 10 assertion-level certification vs margin (E19 certify)
usage: python scripts/make_figures.py [--out reports/figures]
"""
import argparse, glob, json, os, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(os.environ["GROUND_RESULTS"]); CK = Path(os.environ["GROUND_CKPT"])
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="reports/figures"); a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

def metric_vals(exp, key, bench, k):
    out = {}
    for d in glob.glob(str(R / exp / f"{exp}_{key}_{bench}_*")):
        mp = Path(d) / "metrics.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            if k in m["metrics"]: out[m["manifest"]["seed"]] = m["metrics"][k]
    return out

def pending(ax, msg):
    ax.text(0.5, 0.5, f"pending: {msg}", ha="center", va="center", transform=ax.transAxes); ax.set_axis_off()

# ---- Fig 4: coverage / corruption --------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
pts = []
for v, x in (("cov25", 25), ("cov50", 50), ("cov75", 75)):
    fs = [json.loads(Path(f).read_text())["fidelity_final"] for f in glob.glob(str(CK / f"e09v23_{v}_s*" / "stage1_metrics.json"))]
    if fs: pts.append((x, st.mean(fs), st.stdev(fs) if len(fs) > 1 else 0))
full = [json.loads(Path(f).read_text())["fidelity_final"] for f in glob.glob(str(CK / "geometry_v23_s*" / "stage1_metrics.json"))]
if full: pts.append((100, st.mean(full), st.stdev(full) if len(full) > 1 else 0))
if pts:
    xs, ys, es = zip(*sorted(pts)); ax[0].errorbar(xs, ys, yerr=es, marker="o"); ax[0].set_xlabel("axiom coverage (%)"); ax[0].set_ylabel("stage-1 fidelity"); ax[0].set_title("Fig 4a coverage")
else: pending(ax[0], "E09 coverage stage-1")
pts = []
for v, x in (("cor10", 10), ("cor20", 20)):
    fs = [json.loads(Path(f).read_text())["fidelity_final"] for f in glob.glob(str(CK / f"e09v23_{v}_s*" / "stage1_metrics.json"))]
    if fs: pts.append((x, st.mean(fs), st.stdev(fs) if len(fs) > 1 else 0))
if full: pts.append((0, st.mean(full), st.stdev(full) if len(full) > 1 else 0))
if len(pts) > 1:
    xs, ys, es = zip(*sorted(pts)); ax[1].errorbar(xs, ys, yerr=es, marker="o"); ax[1].set_xlabel("corrupted axioms (%)"); ax[1].set_title("Fig 4b corruption")
else: pending(ax[1], "E09 corruption stage-1")
fig.tight_layout(); fig.savefig(OUT / "fig4_coverage_corruption.png", dpi=150); plt.close(fig)

# ---- Fig 5: DEV sweeps ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
def dev(name, bench, k):
    fs = glob.glob(str(R / "GXDEV" / f"GXDEV_{name}_{bench}_*" / "metrics.json"))
    return json.loads(Path(fs[0]).read_text())["metrics"][k] if fs else None
sc = [(0.3, dev("gx22_B22sc0321_dev", "captions", "chair_s")), (0.5, dev("gx22_B22sc0521_dev", "captions", "chair_s") or dev("ground_gx22_dev", "captions", "chair_s")), (0.7, dev("gx22_B22sc0721_dev", "captions", "chair_s"))]
sc = [(x, y) for x, y in sc if y is not None]
if sc: ax[0].plot(*zip(*sc), marker="o"); ax[0].set_xlabel("S-CRD τ"); ax[0].set_ylabel("CHAIR_s (DEV)"); ax[0].set_title("Fig 5a")
else: pending(ax[0], "S-CRD DEV sweep")
eta = [(m, dev(f"gx22_C22eta{str(m).replace('.','')}_dev", "presence_dev", "acc_dev")) for m in (0, 0.5, 2, 4)]
eta = [(x, y) for x, y in eta if y is not None]
if eta: ax[1].plot(*zip(*eta), marker="o"); ax[1].set_xlabel("POES η multiplier"); ax[1].set_ylabel("presence acc (DEV)"); ax[1].set_title("Fig 5b")
else: pending(ax[1], "POES DEV sweep")
lam = [(l, dev(f"gx22_C22lam{l}_dev", "presence_dev", "acc_dev")) for l in (0, 1, 2)]
lam = [(x, y) for x, y in lam if y is not None]
if lam: ax[2].plot(*zip(*lam), marker="o"); ax[2].set_xlabel("AGCA λ"); ax[2].set_title("Fig 5c")
else: pending(ax[2], "AGCA λ DEV sweep")
fig.tight_layout(); fig.savefig(OUT / "fig5_dev_sweeps.png", dpi=150); plt.close(fig)

# ---- Fig 6: E12 scaling ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 3.2))
fs = glob.glob(str(R / "E12" / "*agca_scaling*" / "metrics.json"))
if fs:
    m = json.loads(Path(fs[0]).read_text())["metrics"]
    for mode in ("dense", "sparse", "rank"):
        pts = sorted((int(k.split("_")[1]), v) for k, v in m.items() if k.startswith(f"{mode}_") and k.endswith("_ms") and isinstance(v, (int, float)))
        if pts: ax.plot(*zip(*pts), marker="o", label=mode)
    ax.set_xscale("log"); ax.set_xlabel("|C|"); ax.set_ylabel("ms / AGCA call"); ax.legend(); ax.set_title("Fig 6 AGCA scaling")
else: pending(ax, "E12 scale_bench")
fig.tight_layout(); fig.savefig(OUT / "fig6_agca_scaling.png", dpi=150); plt.close(fig)

# ---- Fig 7: Table III per-seed -----------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
cols = [("pope", "f1_adversarial", 100, "POPE-adv F1"), ("captions", "chair_s", 100, "CHAIR_s ↓"), ("amber_d", "descriminative_task_f1", 1, "AMBER F1"), ("mmhal", "mmhal_score", 1, "MMHal")]
rows = [("backbone", "E03", "qwen2_5_vl_7b"), ("VCD", "E03", "vcd"), ("OPERA", "E03", "opera"), ("SPIN", "E03", "spin"), ("MR-MKG", "E03", "mrmkg"), ("KG-RAG", "E03", "kg_rag"), ("GROUND-X", "E19", "ground_gx23")]
for ax, (b, k, sc, title) in zip(axs, cols):
    data = [[v * sc for v in metric_vals(exp, key, b, k).values()] for _, exp, key in rows]
    if any(data):
        ax.boxplot([d if d else [float("nan")] for d in data], labels=[r[0] for r in rows]); ax.tick_params(axis="x", rotation=60, labelsize=7); ax.set_title(title)
    else: pending(ax, title)
fig.suptitle("Fig 7 Table III per-seed distributions (5 seeds)"); fig.tight_layout(); fig.savefig(OUT / "fig7_table3_seeds.png", dpi=150); plt.close(fig)

# ---- Fig 8: controls ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.4))
ctrl = [("real", "E19", "ground_gx23"), ("shuffled (consistent)", "E07", "ground_gx23_shuffled"), ("random geometry", "E07", "ground_gx23_random")]
mets = [("pope", "accuracy", 100, "POPE acc"), ("amber_d", "descriminative_task_f1", 1, "AMBER F1"), ("certify", "ccr_assertion", 100, "CCR_assert")]
width = 0.25; any_data = False
for i, (lab, exp, key) in enumerate(ctrl):
    ys, es = [], []
    for b, k, sc, _ in mets:
        v = [x * sc for x in metric_vals(exp, key, b, k).values()]
        ys.append(st.mean(v) if v else 0); es.append(st.stdev(v) if len(v) > 1 else 0); any_data |= bool(v)
    ax.bar([j + i * width for j in range(len(mets))], ys, width, yerr=es, label=lab)
if any_data: ax.set_xticks([j + width for j in range(len(mets))]); ax.set_xticklabels([m[3] for m in mets]); ax.legend(); ax.set_title("Fig 8 real vs shuffled vs random ontology (5 seeds where landed)")
else: pending(ax, "E07 controls")
fig.tight_layout(); fig.savefig(OUT / "fig8_controls.png", dpi=150); plt.close(fig)

# ---- Fig 9: reliability -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.5, 4))
fs = glob.glob(str(R / "CAL" / "CAL_ground_gx23_calib_*_s0" / "predictions.jsonl"))
if fs:
    conf, corr = [], []
    for f in fs:
        for l in Path(f).read_text().splitlines():
            r = json.loads(l); 
            if "confidence" in r and "correct" in r: conf.append(r["confidence"]); corr.append(float(r["correct"]))
    if conf:
        bins = [0.2, 0.4, 0.6, 0.8, 1.0]; xs, ys = [], []
        for lo, hi in zip([0] + bins[:-1], bins):
            idx = [i for i, c in enumerate(conf) if lo <= c < hi or (hi == 1.0 and c == 1.0)]
            if idx: xs.append(st.mean(conf[i] for i in idx)); ys.append(st.mean(corr[i] for i in idx))
        ax.plot([0, 1], [0, 1], "--", color="gray"); ax.plot(xs, ys, marker="o"); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title("Fig 9 reliability (GROUND-X, seed 0)")
    else: pending(ax, "per-example confidences in CAL predictions")
else: pending(ax, "CAL predictions")
fig.tight_layout(); fig.savefig(OUT / "fig9_reliability.png", dpi=150); plt.close(fig)

# ---- Fig 10: certification per seed ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 3.2))
v = metric_vals("E19", "ground_gx23", "certify", "ccr_assertion"); s_ = metric_vals("E07", "ground_gx23_random", "certify", "ccr_assertion"); sh = metric_vals("E07", "ground_gx23_shuffled", "certify", "ccr_assertion")
if v:
    for lab, d in (("real", v), ("shuffled", sh), ("random", s_)):
        if d: ax.scatter([lab] * len(d), [100 * x for x in d.values()])
    ax.set_ylabel("CCR_assertion (%)"); ax.set_title("Fig 10 assertion-level certification, margin 0.05")
else: pending(ax, "E19 certify")
fig.tight_layout(); fig.savefig(OUT / "fig10_certification.png", dpi=150); plt.close(fig)
print("figures written to", OUT, sorted(p.name for p in OUT.glob("fig*.png")))
