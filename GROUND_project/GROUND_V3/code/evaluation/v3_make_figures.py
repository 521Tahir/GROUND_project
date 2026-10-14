"""V3 figures from result JSON (GROUND_V3/paper/figures/*.pdf). Missing sources -> the data figure is skipped and listed.
Palette: fixed categorical order (blue, orange, aqua, yellow, magenta, violet); identity is never colour-only (markers / direct labels)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; TD = V3 + "/results/TABLE_DATA"; OUTD = V3 + "/paper/figures"; os.makedirs(OUTD, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]; INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 2})
def J(n):
    p = f"{TD}/{n}.json"; return json.load(open(p)) if os.path.exists(p) else None
made, skipped = [], []
def save(fig, name): fig.savefig(f"{OUTD}/{name}.pdf", bbox_inches="tight"); plt.close(fig); made.append(name)

# ---- Fig. 1: architecture with the acquisition loop and closure-bound certificates ----
fig, ax = plt.subplots(figsize=(7.2, 3.2)); ax.set_axis_off(); ax.set_xlim(0, 160); ax.set_ylim(0, 56)
def box(x, y, w, h, title, body, col, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=col, lw=1.6, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.2, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=5.6, color=INK2, linespacing=1.3)
def arrow(x0, y0, x1, y1, txt=None, rad=0.0, tx=None, ty=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1.1, connectionstyle=f"arc3,rad={rad}"))
    if txt: ax.text(tx if tx is not None else (x0 + x1) / 2, ty if ty is not None else (y0 + y1) / 2 + 1.2, txt, ha="center", fontsize=5.6, color=INK2, style="italic")
box(1, 27, 34, 19, "Visual evidence", "cached per image, leaf\nMLLM margin, OWLv2\n$\\rightarrow$ calibrated $p(c\\mid I)$\nontology-independent", C[0])
box(1, 1, 34, 19, "Compilation", "ontology version $v$\n$\\rightarrow$ formula $f_Q$ over leaves\nok / partial / rejected\nedit: recompile closure", C[2])
box(42, 27, 29, 19, "Leaf decisions", "$T$ if $p>\\tau_{hi}$; $F$ if $p\\leq\\tau_{lo}$\n$U$ in between or\nnot yet queried\n(band from DEV)", C[1])
box(79, 14, 34, 22, "Exact supervaluation", "1. strong Kleene\n2. unate formula: exact\n3. SAT($f_Q\\wedge\\delta$), SAT($\\neg f_Q\\wedge\\delta$)\nno enumeration cap\nsolver limit: ERROR", C[3])
box(121, 27, 38, 19, "Answer + certificate", "YES/NO: minimal witness\nUNKNOWN: 2 completions\nREJECTED: reason\nbound to closure hash", C[4])
box(121, 1, 38, 19, "Independent verifier", "re-derives $f_Q$ from the\nraw definitions\nchecks scores vs. band\nZ3; no producer code", C[5], dashed=True)
arrow(35.6, 36.5, 41.4, 36.5); arrow(71.6, 34, 78.4, 30); arrow(35.6, 10.5, 78.4, 19); arrow(113.6, 31, 120.4, 35)
arrow(140, 26.4, 140, 20.6, "checked by", tx=148, ty=22.6)
arrow(96, 36.6, 18, 46.6, "while $U$: query a leaf on which the two SAT models differ", rad=0.32, tx=58, ty=53.0)
save(fig, "fig_v3_method")

# ---- Fig. 2: evidence acquisition (mean leaf queries per question) ----
aq = J("v3_acquisition"); h3 = J("v3_heldout"); p2 = J("v3_posthoc2")
rows = []
if aq:
    for b, lab in (("o1-Bool", "o1-Bool (hist.)"), ("Bool-V2", "Bool-V2 (post-review)"), ("Retail-CLOSED", "Retail (post-review)")):
        rows.append((lab, {s: aq[b]["strategies"][s]["mean_queries"] for s in ("exhaustive", "prevalence", "random", "uncertainty", "proof")}))
aq3 = (h3 or {}).get("acquisition_Bool-V3")
if aq3:
    d3 = {s: aq3[s]["mean_queries"] for s in ("exhaustive", "prevalence", "random", "proof")}
    if p2: d3.update({"eig": p2["acquisition_BoolV3_baselines"]["eig"]["mean_queries"], "uncertainty": p2["acquisition_BoolV3_baselines"]["uncertainty"]["mean_queries"]})
    rows.append(("Bool-V3 (confirmatory)", d3))
if rows:
    fig, ax = plt.subplots(figsize=(3.3, 2.5)); S = [("exhaustive", "all leaves of the formula", "o"), ("random", "random order", "^"), ("uncertainty", "prior-uncertainty order", "v"),
                                                     ("prevalence", "prevalence order (V2)", "s"), ("eig", "information gain (WMC)", "P"), ("proof", "proof-guided (ours)", "D")]
    y = np.arange(len(rows))[::-1]
    for yy, r in zip(y, rows): ax.plot([min(r[1].values()), max(r[1].values())], [yy, yy], color=GRID, lw=2, zorder=1)
    for k, (s_, lab, mk) in enumerate(S):
        pts = [(r[1][s_], yy) for r, yy in zip(rows, y) if s_ in r[1]]
        if pts: ax.scatter([a for a, _ in pts], [b for _, b in pts], marker=mk, s=34, color=C[k], edgecolor="white", linewidth=0.8, zorder=3, label=lab)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5); ax.set_xlabel("mean leaf queries per question (identical answers)", fontsize=7.5); ax.grid(axis="y", visible=False)
    ax.legend(fontsize=6.6, frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.24), ncol=2, columnspacing=0.8, handletextpad=0.3); ax.set_xlim(0, None)
    save(fig, "fig_v3_acquisition")
else: skipped.append("fig_v3_acquisition")

# ---- Fig. 3: PartialMix three-state outcomes (stacked share of gold states answered correctly / as NO / ...) ----
pm = ((h3 or {}).get("PartialMix") or {}).get("methods")
if pm:
    order = [("GROUND-ONTO V3 (exact, three-state)", "GROUND-ONTO$_{V3}$"), ("(b) (a) with NO read as UNKNOWN", "B1-c, NO$\\rightarrow$UNK"),
             ("(c) three-way prompt (argmax)", "B1-c, 3-way prompt"), ("(d) (a) + confidence abstention at V3 coverage", "B1-c + abstention"), ("(a) B1-c-open binary (forced)", "B1-c, forced")]
    order = [o for o in order if o[0] in pm]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.9), sharey=True)
    for ax, (key, title) in zip(axs, (("yes_recall", "gold YES: answered YES (%)"), ("justified_no_recall", "gold NO: answered NO (%)"), ("unknown_recall", "gold UNKNOWN: answered UNKNOWN (%)"))):
        vals = [pm[k][key] or 0 for k, _ in order]; yy = np.arange(len(order))[::-1]
        ax.barh(yy, vals, color=[C[0]] + [C[1 + i % 5] for i in range(len(order) - 1)], height=0.62, edgecolor="white", linewidth=2)
        for v, y_ in zip(vals, yy): ax.text(v + 1.5, y_, f"{v:.1f}", va="center", fontsize=6, color=INK)
        ax.set_title(title, fontsize=7); ax.set_xlim(0, 112); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(np.arange(len(order))[::-1]); axs[0].set_yticklabels([o[1] for o in order], fontsize=6.5); save(fig, "fig_v3_partialmix")
else: skipped.append("fig_v3_partialmix")
print("made", made, "skipped", skipped)
