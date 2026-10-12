"""V1 figures (paper/figures/*.pdf|png) drawn from results/TABLE_DATA and results/FIGURE_DATA only. Colours: one fixed categorical order
(GROUND-ONTO blue, strongest compiler orange, in-context grey, others teal); no dual axes; direct labels where <= 4 series."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"; TD = V1 + "/results/TABLE_DATA"; FD = V1 + "/paper/figures"; os.makedirs(FD, exist_ok=True)
C_ONTO, C_COT, C_CTX, C_OTH, C_LIGHT = "#1f5fbf", "#d9822b", "#7a7a7a", "#2a9d8f", "#b9cbe8"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True})
def J(n):
    p = f"{TD}/{n}.json"; return json.load(open(p)) if os.path.exists(p) else None
def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(f"{FD}/{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig); print("figure", name)
# ---------------------------------------------------------------- method overview
fig, ax = plt.subplots(figsize=(7.4, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off"); ax.grid(False)
def box(x, y, w, h, t, fc, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35", fc=fc, ec="#333333", lw=0.7, ls=ls)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.6)
def arr(x1, y1, x2, y2, t=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#333333"))
    if t: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, t, ha="center", fontsize=5.8, color="#444444")
SYM, CACHE, DEC = "#fbe3c9", "#d7efe9", "#cfe0f7"
box(1, 20, 17, 11, "user T-Box $\\mathcal{T}_u$ (fragment F)\nunions, add/remove edits\n(any names)", "white", ls="--")
box(23, 20, 19, 11, "validating compiler\n$L(Q)=\\{c\\in V:\\mathcal{T}_u\\models c\\sqsubseteq Q\\}$\nOK / PARTIAL / INVALID", SYM)
box(1, 2, 17, 11, "image $I$", "white")
box(23, 2, 19, 11, "leaf evidence, once per image\nMLLM margin $s(c)$ (+ lens $\\hat e$)\ndetector score $d(c)$", CACHE)
box(47, 2, 19, 11, "DEV-calibrated leaf\nprobability\n$p(c)=\\sigma(w_c\\cdot[s,d,1])$", CACHE)
box(47, 20, 19, 11, "sequential check over $L(Q)$\n(prevalence order; stop at\nfirst certified positive)", DEC)
box(71, 11, 27, 13, "three-valued answer\nYES (witness leaf $c$)\nNO (all of $L(Q)$ scored, $\\leq\\tau$)\nUNKNOWN (missing coverage)", DEC)
arr(18, 25.5, 23, 25.5); arr(18, 7.5, 23, 7.5); arr(42, 7.5, 47, 7.5); arr(42, 25.5, 47, 25.5); arr(56.5, 13, 56.5, 20); arr(66, 25.5, 71, 20); arr(66, 7.5, 71, 14)
ax.text(32.5, 33.2, "image-free, ms per ontology", ha="center", fontsize=6, color="#8a5a1a"); ax.text(44, 0.0, "cached and shared by every ontology and question", ha="center", fontsize=6, color="#1d6b62")
save(fig, "fig_v1_method")
# ---------------------------------------------------------------- name intervention
NI = J("name_intervention")
if NI:
    MS = [("B1 (rules in context)", "B1", C_CTX), ("B1-c (member list in context)", "B1-c", C_CTX), ("B2-7B + A4 evidence", "B2\n7B", C_OTH),
          ("B2-32B + A4 evidence", "B2\n32B", C_OTH), ("B2-32B-CoT + A4 evidence", "B2\n32B-CoT", C_COT), ("GROUND-ONTO (A4)", "GROUND-\nONTO", C_ONTO)]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, o in zip(axs, ("o1", "o2")):
        x = np.arange(len(MS)); w = 0.38
        for j, (rn, hatch, alph) in enumerate((("neutral", "", 0.45), ("misleading", "", 1.0))):
            vals = [100 - NI.get(f"{o}/{rn}", {}).get(m, {}).get("NI", np.nan) for m, _, _ in MS]
            bars = ax.bar(x + (j - 0.5) * w, vals, w - 0.03, color=[c for _, _, c in MS], alpha=alph, edgecolor="white", linewidth=0.6)
            for xi, v in zip(x + (j - 0.5) * w, vals):
                if not np.isnan(v): ax.text(xi, v + 0.8, f"{v:.0f}" if v >= 1 else f"{v:.1f}", ha="center", fontsize=5.6)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in MS], fontsize=6.2); ax.set_title(f"{o}")
        ax.set_ylim(0, 45)
    axs[0].set_ylabel("answers changed (%)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc="#888888", alpha=0.45, label="neutral renaming (nonce $\\rightarrow$ nonce)"), Patch(fc="#888888", label="misleading renaming (nonce $\\rightarrow$ unrelated real object name)")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06)); fig.subplots_adjust(bottom=0.25)
    save(fig, "fig_v1_name_intervention")
# ---------------------------------------------------------------- W6
DC = J("difficult_cases")
if DC:
    E2, E3, E1 = DC["E2_missing_coverage"], DC["E3_incorrect_evidence"], DC["E1_large_unions"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2)); fig.subplots_adjust(wspace=0.5)
    r = [float(k) for k in E2]
    ax = axs[0]; ax.plot(r, [E2[k]["cw_unjustified_no"][0] for k in E2], "-o", ms=3.5, lw=1.6, color=C_CTX); ax.plot(r, [E2[k]["tv_unjustified_no"][0] for k in E2], "-o", ms=3.5, lw=1.6, color=C_ONTO)
    ax.text(r[-1], E2[list(E2)[-1]]["cw_unjustified_no"][0], " closed world", fontsize=6, va="center", color=C_CTX); ax.text(r[-1], E2[list(E2)[-1]]["tv_unjustified_no"][0] + 0.8, " three-valued", fontsize=6, va="bottom", color=C_ONTO)
    ax.set_xlabel("leaves without evidence $\\rho$"); ax.set_ylabel("unjustified 'no' (%)"); ax.set_title("(a) missing coverage"); ax.set_xlim(-0.01, 0.5)
    ax = axs[1]; ax.plot(r, [E2[k]["cw_acc"][0] for k in E2], "-o", ms=3.5, lw=1.6, color=C_CTX); ax.plot(r, [E2[k]["tv_acc_answered"][0] for k in E2], "-o", ms=3.5, lw=1.6, color=C_ONTO)
    ax.plot(r, [E2[k]["tv_coverage"][0] for k in E2], "--", lw=1.2, color=C_LIGHT)
    ax.text(r[-1], E2[list(E2)[-1]]["cw_acc"][0], " closed-world acc.", fontsize=6, va="center", color=C_CTX); ax.text(r[-1], E2[list(E2)[-1]]["tv_acc_answered"][0], " acc. when answered", fontsize=6, va="center", color=C_ONTO)
    ax.text(r[-1], E2[list(E2)[-1]]["tv_coverage"][0], " coverage", fontsize=6, va="center", color="#6b86b8")
    ax.set_xlabel("$\\rho$"); ax.set_ylabel("%"); ax.set_title("(b) accuracy and coverage"); ax.set_xlim(-0.01, 0.52)
    ax = axs[2]; k = [int(x) for x in E1][:-1]
    ax.plot(k, [E1[str(x)]["A0"]["fpr"] for x in k], "-o", ms=3.5, lw=1.6, color=C_CTX); ax.plot(k, [E1[str(x)]["A4"]["fpr"] for x in k], "-o", ms=3.5, lw=1.6, color=C_ONTO)
    ax.text(k[-1], E1[str(k[-1])]["A0"]["fpr"], " A0", fontsize=6, va="center", color=C_CTX); ax.text(k[-1], E1[str(k[-1])]["A4"]["fpr"], " V1", fontsize=6, va="center", color=C_ONTO)
    ax.set_xscale("log", base=2); ax.set_xlabel("union size $k$ (random leaf sets)"); ax.set_ylabel("false-positive rate (%)"); ax.set_title("(c) large unions")
    save(fig, "fig_v1_w6")
# ---------------------------------------------------------------- risk-coverage
AG = J("aggregation")
if AG:
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for b, c, ls in (("o1", C_ONTO, "-"), ("o2", C_COT, "-"), ("WordNet", C_OTH, "-"), ("OpenImages", C_CTX, "-")):
        rc = sorted(AG[b]["A5 abstention (risk-coverage)"]["curve"], key=lambda z: -z["coverage"])
        ax.plot([z["coverage"] for z in rc], [z["risk"] for z in rc], ls, marker="o", ms=3, lw=1.4, color=c, label=b.replace("OpenImages", "Open Images"))
    ax.set_xlabel("coverage (% answered)"); ax.set_ylabel("risk (% errors among answered)"); ax.invert_xaxis(); ax.legend(frameon=False, fontsize=6.5)
    ax.set_title("Abstention band around the DEV threshold (V1)")
    save(fig, "fig_v1_risk_coverage")
# ---------------------------------------------------------------- cost curves
CO = J("cost_model")
if CO:
    cur = CO["curves"]; Os = CO["curve_axes"]["ontologies"]; qs = CO["curve_axes"]["questions_per_image_per_ontology"]; qi = qs.index(10) if 10 in qs else len(qs) - 1
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    style = {"GROUND-ONTO cold (cache all leaves)": (C_ONTO, "-", "GROUND-ONTO (cold cache)"), "GROUND-ONTO on demand (sequential, no cache)": (C_LIGHT, "--", "GROUND-ONTO (no cache)"),
             "B2-32B-CoT compile + cached evidence": (C_COT, "-", "B2-32B-CoT + evidence"), "B1-c in context (7B)": (C_CTX, "-", "B1-c in context 7B"),
             "B1-c in context (VL-32B)": (C_CTX, ":", "B1-c in context VL-32B"), "Direct CoT (7B)": (C_OTH, "-", "direct CoT 7B"), "Direct CoT (VL-32B)": (C_OTH, ":", "direct CoT VL-32B")}
    for m, (c, ls, lab) in style.items():
        ys = [cur[f"O={o}"].get(m, [np.nan] * len(qs))[qi] for o in Os]
        if all(np.isnan(y) for y in ys): continue
        ax.plot(Os, ys, ls, lw=1.5, color=c, marker="o", ms=2.8, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("ontologies (or versions) queried on the same images"); ax.set_ylabel("GPU seconds per question")
    ax.set_title(f"Cost per question ({qs[qi]} questions / image / ontology)"); ax.legend(frameon=False, fontsize=5.8, loc="lower left")
    save(fig, "fig_v1_cost")
