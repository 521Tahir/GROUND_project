"""E53 — publication figures from results JSON only (R1). Each figure reads run dirs, never typed numbers.
  fig_runtime      ms/token, tokens/s, prefill, peak memory, added params per method (E11, 3 repeats)
  fig_scaling      AGCA kernel ms and memory vs ontology size, dense vs sparse vs rank-r
  fig_coverage     stage-1 fidelity (own vs clean T-Box, E34/E41) and POPE-adv/GQA/MMMU vs coverage/corruption
  fig_geometry     geometry variants: fidelity and downstream
  fig_forest       GROUND − baseline deltas with image-clustered 95% CIs + reasoning non-inferiority
  fig_sweeps       DEV sweeps λ, k, β0 and POES scale η when available
  fig_reliability  reliability diagrams from first-token confidences (CAL)
"""
import glob, json, os, statistics as st, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import style as S
S.use()
R = Path(os.environ["GROUND_RESULTS"]); CK = Path(os.environ["GROUND_CKPT"])
def runs(pattern, key):
    out = {}
    for mp in glob.glob(str(R / pattern / "metrics.json")):
        if "_superseded" in mp: continue
        m = json.load(open(mp))
        if key in m["metrics"]: out[mp] = m["metrics"][key]
    return list(out.values())
def ms(v): return (st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)) if v else (float("nan"), 0, 0)

# ---------------- fig_runtime ----------------
def fig_runtime():
    rows = [("Qwen2.5-VL-7B", "qwen2_5_vl_7b_r*"), ("GROUND (deployed, η = 0)", "ground_gx23_fastpath2_r*"), ("GROUND v4.2.7 η = 0 (shared card)", "E11b:ground_gx23s_eta0_r*"), ("GROUND v4.2.7 POES η×1 (shared card)", "E11b:ground_gx23s_eta1_r*"), ("GROUND (earlier implementation, zero step computed)", "ground_gx23"),
            ("VCD", "vcd_r*"), ("OPERA", "opera_r*"), ("SPIN", "spin_r*"), ("Post-hoc verifier", "posthoc_verifier_r*")]
    keys = [("decode_ms_per_tok", "Decode latency (ms / token) ↓"), ("tokens_per_s", "Throughput (tokens / s) ↑"), ("prefill_ms", "Prefill (ms) ↓"), ("peak_mem_gb", "Peak GPU memory (GB) ↓")]
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, (k, lab) in zip(axs, keys):
        vals = [ms(runs((f"{pat.split(':')[0]}/{pat.split(':')[0]}_{pat.split(':')[1]}_cost_n20_s0" if ":" in pat else f"E11/E11_{pat}_cost_n20_s0"), k)) for _, pat in rows]
        y = np.arange(len(rows))[::-1]
        for yi, (mu, sd, n), (name, _) in zip(y, vals, rows):
            col = S.GROUND if name.startswith("GROUND (dep") else (S.BACKBONE if name.startswith("Qwen") else (S.MUTED if "pre-4" in name else S.OTHER))
            ax.barh(yi, mu, color=col, height=0.62, xerr=sd if n > 1 else None, error_kw=dict(ecolor=S.INK2, lw=0.6, capsize=2))
            if not np.isnan(mu): ax.annotate(f"{mu:.1f}", (mu, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.2, color=S.INK2)
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows] if ax is axs[0] else [""] * len(rows)); ax.set_xlabel(lab); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.22)
    fig.suptitle("Inference cost on one idle A6000 (batch 1, 20 COCO images, 256 new tokens; mean ± sd over 3 repeats)", x=0.01, ha="left", fontsize=9, fontweight="bold")
    return S.save(fig, "fig_runtime")

# ---------------- fig_scaling ----------------
def fig_scaling():
    _p = R / "E12b" / "E12b_agca_scaling_s0" / "metrics.json"; _d = 128 if _p.exists() else 64
    m = json.load(open(_p if _p.exists() else R / "E12" / "E12_agca_scaling_s0" / "metrics.json"))["metrics"]
    Ns = sorted({int(k.split("_")[1]) for k in m}); modes = [("dense", "dense κ matrix", S.MUTED), ("sparse", "sparse gather", S.BACKBONE), ("rank", "rank-64 signatures (deployed)", S.GROUND)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, (key, lab) in zip(axs, (("ms", "AGCA bias time per call (ms, log)"), ("peak_gb", "Peak memory (GB, log)"))):
        for mode, name, col in modes:
            xs = [n for n in Ns if m.get(f"{mode}_{n}", {}).get("status") == "ok"]; ys = [m[f"{mode}_{n}"][key] for n in xs]
            ax.plot(xs, ys, "-o", color=col, ms=4, label=name)
            oom = [n for n in Ns if m.get(f"{mode}_{n}", {}).get("status") not in (None, "ok")]
            if oom and xs: ax.annotate("OOM at %s" % f"{min(oom):,}", (xs[-1], ys[-1]), xytext=(8, -2), textcoords="offset points", fontsize=7, color=S.MUTED, ha="left", va="center")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("ontology size |N_C| (concepts)"); ax.set_ylabel(lab); ax.set_xlim(Ns[0] * 0.8, Ns[-1] * 1.6)
        ax.legend(loc="center right", fontsize=7.5)
    axs[0].set_title(f"Attention-bias time vs ontology size (d={_d}, rank 64, fp32, k=8, m=4)"); axs[1].set_title("Peak memory of the bias computation (kernel only)")
    return S.save(fig, "fig_scaling")

# ---------------- fig_coverage ----------------
def fig_coverage():
    e34 = json.load(open(R / "E34" / "E34_ontology_audit_s0" / "metrics.json"))["metrics"]["e41_clean_reference_fidelity"]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.9))
    ax = axs[0]
    for var_set, lab, col, xs in ((("cov25", "cov50", "cov75", "full"), "coverage", S.GROUND, (25, 50, 75, 100)),):
        own, clean = [], []
        for v in var_set:
            keys = [k for k in e34 if k.startswith(v)]
            o = [e34[k]["fidelity_vs_own_tbox"]["overall"] for k in keys if "fidelity_vs_own_tbox" in e34[k]]; c = [e34[k]["fidelity_vs_clean_tbox"]["overall"] for k in keys]
            own.append(st.mean(o) if o else (st.mean(c) if v == "full" else np.nan)); clean.append(st.mean(c))
            own_sd = (st.stdev(o) if len(o) > 1 else 0.0); clean_sd = (st.stdev(c) if len(c) > 1 else 0.0)
            ax.errorbar([xs[len(own) - 1]], [own[-1]], yerr=[own_sd], color=S.MUTED, lw=0.8, capsize=2); ax.errorbar([xs[len(clean) - 1]], [clean[-1]], yerr=[clean_sd], color=S.GROUND, lw=0.8, capsize=2)
        ax.plot(xs, own, "-o", color=S.MUTED, label="vs own (reduced) T-Box"); ax.plot(xs, clean, "-o", color=S.GROUND, label="vs clean deployed T-Box")
        ax.annotate("vs own reduced T-Box", (xs[0], own[0]), xytext=(6, 5), textcoords="offset points", fontsize=7.5, color=S.MUTED); ax.annotate("vs clean deployed T-Box", (xs[0], clean[0]), xytext=(6, -3), textcoords="offset points", fontsize=7.5, color=S.GROUND)
    ax.set_xlabel("T-Box coverage (%)"); ax.set_ylabel("Stage-1 geometric fidelity"); ax.set_ylim(0.2, 1.05); ax.set_xlim(15, 108); ax.set_title("Stage-1 fidelity vs reference (3 fits per variant, ±SD)")
    def cell(method, bench, key):
        return ms(runs(f"E*/E*_{method}_{bench}_*", key))
    variants = [("cov25", "25% cov."), ("cov50", "50%"), ("cov75", "75%"), ("cor10", "10% corr."), ("cor20", "20% corr.")]
    for ax, (bench, key, lab) in zip(axs[1:], (("pope", "f1_adversarial", "POPE-adv F1"), ("gqa", "accuracy", "GQA accuracy"))):
        fw = [ms(runs(f"FW/FW_ground_gx23s_fw_{v}_{bench}_*", key)) for v, _ in variants]
        use_fw = all(f[2] >= 2 for f in fw)
        if use_fw:
            full = cell("ground_gx23s", bench, key)[0] * 100; ys = [f[0] * 100 for f in fw]; errs = [f[1] * 100 for f in fw]
        else:
            full = cell("ground_gx23", bench, key)[0] * 100; ys = [cell(f"ground_e09v23_{v}", bench, key)[0] * 100 for v, _ in variants]; errs = None
        x = np.arange(len(variants)); cols = [S.SEQ[2], S.SEQ[3], S.SEQ[4], S.DIV_NEG, S.DIV_NEG]
        bars = ax.bar(x, ys, color=cols, width=0.62, yerr=errs, error_kw=dict(ecolor=S.INK2, lw=0.6, capsize=2)); S.bar_value_labels(ax, bars)
        if use_fw: lab = lab + " (fixed weights, 3 seeds)"
        ax.axhline(full, color=S.GROUND, lw=1.2, ls="--"); ax.annotate(f"full T-Box {full:.1f}", (len(variants) - 0.5, full), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=7.5, color=S.GROUND)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in variants], rotation=0, fontsize=7.5); ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
        lo = min(ys + [full]); ax.set_ylim(lo - 4, max(ys + [full]) + 3); ax.set_title(f"{lab}: reduced / corrupted T-Box")
    return S.save(fig, "fig_coverage")

# ---------------- fig_geometry ----------------
def fig_geometry():
    variants = [("full product (deployed)", "geometry_v23", "ground_gx23", S.GROUND), ("box only", "e08v23_box_only", None, S.MUTED), ("cone only", "e08v23_cone_only", None, S.MUTED),
                ("single space (no cones)", "e08v23_single_space", "ground_e08v23_single_space", S.OTHER), ("fixed curvature", "e08v23_fixed_curvature", "ground_e08v23_fixed_curvature", S.OTHER)]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.9))
    fids = []
    for name, pref, _, _ in variants:
        fs = [json.load(open(f))["fidelity_final"] for f in glob.glob(str(CK / f"{pref}_s*" / "stage1_metrics.json"))]
        fids.append(ms(fs))
    x = np.arange(len(variants))
    bars = axs[0].bar(x, [f[0] for f in fids], yerr=[f[1] for f in fids], color=[v[3] for v in variants], width=0.62, error_kw=dict(ecolor=S.INK2, lw=0.6, capsize=2))
    S.bar_value_labels(axs[0], bars, "{:.3f}"); axs[0].axhline(0.95, color=S.DIV_NEG, lw=1, ls="--"); axs[0].annotate("deployment gate 0.95", (1.5, 0.95), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.5, color=S.DIV_NEG)
    axs[0].set_xticks(x); axs[0].set_xticklabels([v[0].replace(" (deployed)", "") for v in variants], rotation=20, ha="right", fontsize=7.5); axs[0].set_ylabel("Stage-1 fidelity (3 seeds)"); axs[0].set_ylim(0, 1.08); axs[0].grid(axis="x", visible=False); axs[0].set_title("Geometry variants: fidelity")
    for ax, (bench, key, lab) in zip(axs[1:], (("pope", "f1_adversarial", "POPE-adv F1 (seed 0)"), ("certify", "ccr_assertion", "CCR_assert % (seed 0)"))):
        ys, cols, labs = [], [], []
        for name, pref, mkey, col in variants:
            if mkey is None: continue
            v = runs(f"E*/E*_{mkey}_{bench}_*_s0", key); ys.append(st.mean(v) * 100 if v else np.nan); cols.append(col); labs.append(name.replace(" (deployed)", ""))
        xx = np.arange(len(ys)); bars = ax.bar(xx, ys, color=cols, width=0.62); S.bar_value_labels(ax, bars)
        ax.set_xticks(xx); ax.set_xticklabels(labs, rotation=20, ha="right", fontsize=7.5); ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
        if ys: ax.set_ylim(min(ys) - 3 if bench == "pope" else 0, max(ys) + 2)
    axs[1].set_title("Downstream (gate-passing variants)"); axs[2].set_title("Certification")
    fig.suptitle("Box-only and cone-only fail the fidelity gate and are not deployed; downstream and certification shown for gate-passing variants (seed 0, n=1000 / n=200)", x=0.01, ha="left", fontsize=8, fontweight="normal", color=S.INK2)
    return S.save(fig, "fig_geometry")

# ---------------- fig_forest ----------------
def fig_forest():
    import glob as _g; _src = (sorted(_g.glob(str(R / "E39b" / "E39b_stats_ground_gx23s_s0" / "metrics.json"))) or [str(R / "E39" / "E39_stats_v2_s0" / "metrics.json")])[-1]; m = json.load(open(_src))["metrics"]
    labels, deltas, lo, hi, cols, holm = [], [], [], [], [], []
    names = {"qwen2_5_vl_7b": "backbone", "vcd": "VCD", "opera": "OPERA", "spin": "SPIN", "mrmkg": "MR-MKG", "kg_rag": "KG/Ontology-RAG", "posthoc_verifier": "post-hoc verifier"}
    for other, r in m["pope"].items():
        v = r["accuracy"]; labels.append(f"POPE acc vs {names.get(other, other)}"); deltas.append(v["delta"] * 100); lo.append(v["ci_lo"] * 100); hi.append(v["ci_hi"] * 100)
        holm.append(m["p_holm"].get(f"pope:{other}:accuracy", 1.0)); cols.append(S.GROUND)
    for b, v in m["reasoning"].items():
        labels.append(f"{b} vs backbone"); deltas.append(v["delta"] * 100); lo.append(v["ci_lo"] * 100); hi.append(v["ci_hi"] * 100); holm.append(m["p_holm"].get(f"reasoning:{b}", 1.0)); cols.append(S.OTHER)
    fig, ax = plt.subplots(figsize=(6.8, 0.32 * len(labels) + 1.2))
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color=S.INK2, lw=0.8); ax.axvspan(-1, 0, color="#f3f3f0", zorder=0)
    for yi, d, l, h, c, p in zip(y, deltas, lo, hi, cols, holm):
        ax.plot([l, h], [yi, yi], color=c, lw=1.6); ax.plot([d], [yi], "o", color=c, ms=5)
        ax.annotate(f"{d:+.2f} [{l:+.2f}, {h:+.2f}]  p$_{{Holm}}$" + ("<0.001" if p < 0.001 else f"={p:.3f}") + (" *" if p < 0.05 else ""), (max(hi) + 0.15, yi), va="center", fontsize=7.3, color=S.INK2)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8); ax.set_xlabel("Δ accuracy (pp), GROUND − comparator; 95% image-clustered bootstrap CI (B=10,000)")
    ax.set_xlim(min(lo) - 0.3, max(hi) + 3.6); ax.grid(axis="y", visible=False)
    ax.set_title("Paired differences, image-clustered 95% CIs; shaded: 1 pp non-inferiority margin; * significant after Holm")
    return S.save(fig, "fig_forest")

# ---------------- fig_sweeps ----------------
def fig_sweeps():
    panels = [("λ (AGCA bias)", [("0.0", "lam0.0"), ("0.25", "lam0.25"), ("0.5", "lam0.5"), ("1.0", "lam1.0"), ("2.0", "lam2.0")], "gqa_dev", "accuracy", "0.5"),
              ("router top-k", [("1", "k1"), ("4", "k4"), ("8", "k8"), ("16", "k16"), ("32", "k32")], "gqa_dev", "accuracy", "8"),
              ("POES scale η (×trained η₀)", [("0", None), ("0.25", "eta0.25_dev"), ("0.5", "eta0.5_dev"), ("1", "eta1_dev"), ("2", "eta2_dev")], "gqa_dev", "accuracy", "0")]
    fig, axs = plt.subplots(1, 5, figsize=(13, 2.8))
    for ax, (title, pts, bench, key, dep) in zip(axs[:3], panels):
        xs, ys, es = [], [], []
        for lab, tag in pts:
            v = runs(f"E10/E10_ground_gx23_{tag}_{bench}_*", key) if tag else runs(f"E10/E10_ground_gx23_lam0.5_{bench}_*", key)   # η=0 = deployed config (λ=0.5, k=8), 3 seeds
            if v: xs.append(lab); mu, sd, n = ms(v); ys.append(mu * 100); es.append(sd * 100)
        if len(xs) < 2: ax.text(0.5, 0.5, "η sweep running\n(E50)", ha="center", va="center", transform=ax.transAxes, color=S.MUTED); ax.set_xlabel(title); continue
        x = np.arange(len(xs)); ax.errorbar(x, ys, yerr=es, fmt="-o", color=S.GROUND, ms=4.5, lw=1.4, capsize=2, ecolor=S.INK2, elinewidth=0.6)
        for xi, lab in zip(x, xs):
            if lab == dep: ax.annotate("deployed", (xi, ys[xi]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7, color=S.GROUND)
        ax.set_xticks(x); ax.set_xticklabels(xs); ax.set_xlabel(title); ax.set_ylabel("GQA-dev accuracy (%)"); ax.set_ylim(min(ys) - 2.5, max(ys) + 2.5)
        if title.startswith("POES"):   # separate panel (no dual axis): presence-dev F1 (n=600) on the same η grid
            ps = [(lab, (runs(f"E10/E10_ground_gx23_{tag}_presence_dev_*", "f1_dev") if tag else runs("GXDEV/GXDEV_ground_gx23_full_dev_presence_dev_n600_*", "f1_dev"))) for lab, tag in pts]
            px = [i for i, (lab, v) in enumerate(ps) if v]; py = [ms(ps[i][1])[0] * 100 for i in px]; pe = [ms(ps[i][1])[1] * 100 for i in px]
            ax5 = axs[4]; ax5.errorbar(range(len(px)), py, yerr=pe, fmt="-s", color=S.GROUND, ms=4.5, lw=1.4, capsize=2, ecolor=S.INK2, elinewidth=0.6)
            ax5.set_xticks(range(len(px))); ax5.set_xticklabels([ps[i][0] for i in px]); ax5.set_xlabel(title); ax5.set_ylabel("presence-dev F1 (%)"); ax5.set_ylim(min(py) - 2.5, max(py) + 2.5)
            ax5.annotate("deployed\n(1 seed)", (0, py[0]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7, color=S.GROUND)
    ax = axs[3]; xs, ocr, ch = [], [], []
    for b in ("1.0", "2.0", "4.0", "8.0"):
        o = runs(f"E10/E10_ground_gx23_b0{b}_dev_captions_*", "ocr_in"); c = runs(f"E10/E10_ground_gx23_b0{b}_dev_captions_*", "chair_s")
        if o and c: xs.append(b); ocr.append(ms(o)[0] * 100); ch.append(ms(c)[0] * 100)
    if xs:
        x = np.arange(len(xs)); ax.plot(x, ocr, "-o", color=S.GROUND, ms=4.5); ax.plot(x, ch, "-s", color=S.BACKBONE, ms=4.5)
        S.label_end(ax, x[-1], ocr[-1], "OCR-in ↑", S.GROUND); S.label_end(ax, x[-1], ch[-1], "CHAIR_s ↓", S.BACKBONE)
        ax.set_xticks(x); ax.set_xticklabels(xs); ax.set_xlabel("β₀ (CRD strength)"); ax.set_ylabel("% (captions dev, n=200)"); ax.set_xlim(-0.3, len(xs) + 0.9)
    else: ax.text(0.5, 0.5, "pending", ha="center", transform=ax.transAxes)
    fig.suptitle("Development-set sensitivity (GROUND-X v2.3, seeds 0–2; test data never used for selection)", x=0.01, ha="left", fontsize=9, fontweight="bold")
    return S.save(fig, "fig_sweeps")

# ---------------- fig_reliability ----------------
def fig_reliability():
    def load(method, bench):
        conf, corr = [], []
        for p in glob.glob(str(R / "CAL" / f"CAL_{method}_calib_{bench}_*" / "predictions.jsonl")):
            if "_superseded" in p: continue
            for l in open(p):
                r = json.loads(l); conf.append(max(r["probs"])); corr.append(int(r["pred"] == r["gold"]))
        return np.array(conf), np.array(corr)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
    bins = np.linspace(0, 1, 11)
    for ax, bench in zip(axs, ("scienceqa", "aokvqa", "mmmu")):
        ax.plot([0, 1], [0, 1], color=S.MUTED, lw=0.8, ls="--")
        for method, lab, col in (("qwen2_5_vl_7b", "backbone", S.BACKBONE), ("ground_gx23", "GROUND-X", S.GROUND), ("vti", "VTI", S.OTHER)):
            conf, corr = load(method, bench)
            if not len(conf): continue
            idx = np.digitize(conf, bins) - 1; xs, ys, ws = [], [], []
            for b in range(10):
                mk = idx == b
                if mk.sum() >= 20: xs.append(conf[mk].mean()); ys.append(corr[mk].mean()); ws.append(mk.sum())
            ece = float(np.sum([w / len(conf) * abs(x - y) for x, y, w in zip(xs, ys, ws)]))
            ax.plot(xs, ys, "-o", color=col, ms=4, lw=1.4, label=f"{lab} (ECE {ece:.3f}, n={len(conf):,})")
        ax.set_xlabel("confidence (max first-token letter prob.)"); ax.set_ylabel("accuracy in bin"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(bench.replace("scienceqa", "ScienceQA-IMG").replace("aokvqa", "A-OKVQA").replace("mmmu", "MMMU"))
        ax.legend(loc="upper left", fontsize=7)
    fig.suptitle("Reliability diagrams (first-token distributions, 500 questions × 5 seeds; bins with ≥ 20 samples)", x=0.01, ha="left", fontsize=9, fontweight="bold")
    return S.save(fig, "fig_reliability")

if __name__ == "__main__":
    for fn in (fig_runtime, fig_scaling, fig_coverage, fig_geometry, fig_forest, fig_sweeps, fig_reliability):
        try: print(fn())
        except Exception as e: print(fn.__name__, "FAILED:", repr(e))
