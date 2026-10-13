"""V2 figures from JSON (paper/figures/v2/*.pdf). Missing sources -> the figure is skipped and listed. Palette: fixed categorical order
(blue, orange, aqua, yellow, magenta) with secondary encodings (markers / hatching) so identity is never colour-only."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; TD = V2 + "/results/TABLE_DATA"; FD = V2 + "/results/FIGURE_DATA"; OUTD = V2 + "/paper/figures/v2"; os.makedirs(OUTD, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]; INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 2})
def J(n):
    p = f"{TD}/{n}.json"; return json.load(open(p)) if os.path.exists(p) else None
made, skipped = [], []
def save(fig, name): fig.savefig(f"{OUTD}/{name}.pdf", bbox_inches="tight"); plt.close(fig); made.append(name)

# ---- Fig. method: the four layers ----
fig, ax = plt.subplots(figsize=(7.0, 2.6)); ax.set_axis_off(); ax.set_xlim(0, 126); ax.set_ylim(0, 38)
def box(x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=col, lw=1.6))
    ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=7.6, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=5.9, color=INK2, linespacing=1.3)
def arrow(x0, y0, x1, y1): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1.1))
box(1, 20, 27, 17, "1. Visual evidence", "cached per image x leaf\nMLLM yes/no margin\n+ OWLv2 detector\n-> calibrated $p(c\\mid I)$", C[0])
box(33, 20, 27, 17, "2. Leaf decisions", "$T$: $p>\\tau_{hi}$    $F$: $p\\leq\\tau_{lo}$\n$U$: in between, or\nno evidence\n(band chosen on DEV)", C[1])
box(1, 1, 27, 16, "3. Compilation", "versioned user ontology\n-> leaf set or formula\nok / partial / rejected\nincremental on edits", C[2])
box(65, 11, 27, 17, "4. Exact value", "supervaluation over\ncompletions of $U$ leaves\nKleene if unate,\nelse enumerate", C[3])
box(97, 11, 28, 17, "Answer + certificate", "YES/NO: min. witness\nUNKNOWN: 2 completions\nREJECTED: reason\nindependent verifier", C[4])
arrow(28.6, 28.5, 32.4, 28.5); arrow(60.6, 26, 64.4, 23); arrow(28.6, 9, 64.4, 15); arrow(92.6, 19.5, 96.4, 19.5)
ax.text(40, 3.2, "edits never invalidate cached evidence", fontsize=6.2, color=INK2, style="italic")
save(fig, "fig_v2_method")

# ---- Fig. ablation: V1 vs V2 forced accuracy and V2 selective accuracy per evidence source (o1, WordNet) ----
ab = J("ablation")
if ab:
    ev = ["plain-Qwen margin", "OWLv2 only", "A0 fused (GROUND lens)", "A4-plain (plain margin + OWLv2)", "A4 (fused + OWLv2; V1 deployed)"]
    lab = ["plain MLLM", "OWLv2", "fused (lens)", "A4-plain", "A4 (V1)"]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=False)
    for ax, b in zip(axs, ["o1", "o2", "WordNet", "OpenImages"]):
        cells = ab["benchmarks"][b]["cells"]; x = range(len(ev))
        v1 = [cells[f"exact reasoner | {e}"]["acc_v1_rule"] for e in ev]; v2 = [cells[f"exact reasoner | {e}"]["acc_v2"] for e in ev]; sel = [cells[f"exact reasoner | {e}"]["v2_selective_acc"] for e in ev]
        ax.plot([i - 0.18 for i in x], v1, "o", ms=4.5, color=C[0], label="V1 rule (forced)"); ax.plot(list(x), v2, "s", ms=4.5, color=C[1], label="V2 rule (forced)")
        ax.plot([i + 0.18 for i in x], sel, "^", ms=4.5, color=C[2], label="V2, determinate answers only")
        ax.set_title(b, fontsize=8); ax.set_xticks(list(x)); ax.set_xticklabels(lab, rotation=55, ha="right", fontsize=6.5)
    axs[0].set_ylabel("TEST accuracy (%)"); h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.06)); fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "fig_v2_ablation")
else: skipped.append("fig_v2_ablation")

# ---- Fig. reliability (A4, historical TEST) ----
rel = [f for f in sorted(os.listdir(FD)) if f.startswith("reliability_")] if os.path.exists(FD) else []
if rel:
    fig, ax = plt.subplots(figsize=(3.2, 2.6)); ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
    for k, f in enumerate(rel):
        d = json.load(open(f"{FD}/{f}")); B = [b for b in d["bins"] if b["n"] >= 20]
        ax.plot([b["mean_p"] for b in B], [b["freq"] for b in B], marker="os^D"[k % 4], ms=4, color=C[k % len(C)], label=d["model"])
    ax.set_xlabel("mean predicted probability (bin)"); ax.set_ylabel("observed frequency"); ax.legend(fontsize=6.5, frameon=False); ax.set_title("Leaf reliability (bins with $n\\geq20$)", fontsize=8)
    save(fig, "fig_v2_reliability")
else: skipped.append("fig_v2_reliability")

# ---- Fig. missing evidence (o1-Bool, V2 band) ----
m3 = J("m3_semantics"); ms = (((m3 or {}).get("o1-Bool") or {}).get("v2_banded") or {}).get("missing_same_semantics")
if ms:
    r = sorted(ms, key=float); fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.plot([float(x) for x in r], [ms[x]["coverage"] for x in r], marker="o", ms=4, color=C[0], label="determinate answers (%)")
    ax.plot([float(x) for x in r], [ms[x]["acc_determinate"] for x in r], marker="s", ms=4, color=C[1], label="accuracy on determinate (%)")
    ax.set_xlabel("fraction of leaves without evidence"); ax.set_ylim(0, 100); ax.legend(fontsize=6.5, frameon=False, loc="lower left"); ax.set_title("o1-Bool, one semantics", fontsize=8)
    save(fig, "fig_v2_missing")
else: skipped.append("fig_v2_missing")

# ---- Fig. edit streams: affected concepts and new leaf queries per version ----
ed = J("edits")
if ed:
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for k, (b, R) in enumerate(ed.items()):
        if "rows" not in R: continue
        rows = R["rows"][1:]; x = [r["k"] for r in rows]; cum = []; s = 0
        for r in rows: s += r["new_leaves_needed"]; cum.append(s)
        axs[0].plot(x, [r["affected"] for r in rows], marker="os^D"[k % 4], ms=3, lw=1.2, color=C[k], label=b)
        axs[1].plot(x, cum, marker="os^D"[k % 4], ms=3, lw=1.5, color=C[k], label=b)
    axs[0].set_xlabel("edit"); axs[0].set_ylabel("concepts recompiled"); axs[1].set_xlabel("edit"); axs[1].set_ylabel("cum. new leaf queries")
    axs[0].legend(fontsize=6.5, frameon=False, ncol=2); fig.tight_layout(); save(fig, "fig_v2_edits")
else: skipped.append("fig_v2_edits")

# ---- Fig. confirmatory forest plot ----
h = J("heldout")
if h and any("methods" in (h.get(b) or {}) for b in ("Retail-CLOSED", "Bool-V2")):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=False)
    for ax, b in zip(axs, ("Retail-CLOSED", "Bool-V2")):
        M = (h.get(b) or {}).get("methods", {}); ms_ = [m for m in M if "ci_twoway" in M[m]]
        for y, m in enumerate(ms_):
            r = M[m]; ax.plot(r["ci_twoway"], [y, y], color=C[0], lw=2); ax.plot(r["ci_img"], [y, y], color=C[1], lw=4, alpha=0.6); ax.plot([r["delta_v2_minus"]], [y], "o", color=INK, ms=3)
        ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(range(len(ms_))); ax.set_yticklabels([m.replace(" + same evidence and rule", "").replace("GROUND-ONTO", "G-ONTO") for m in ms_], fontsize=6)
        ax.set_title(b + " (fresh TEST)", fontsize=8); ax.set_xlabel("$\\Delta$ acc., V2 $-$ method (pts)")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color=C[1], lw=4, alpha=0.6), Line2D([0], [0], color=C[0], lw=2), Line2D([0], [0], marker="o", color=INK, lw=0, ms=3)],
               ["95% CI, images", "95% CI, images x categories", "point estimate"], loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); save(fig, "fig_v2_confirm")
else: skipped.append("fig_v2_confirm")
print("made", made, "skipped", skipped)
