"""One entry point for every paper artifact (Goal-Command-Final §17). Reads only result files / run-derived JSON; no typed numbers.
1. rebuilds all tables (build_paper_tables*.py, build_muslr_depth.py, oc_* table scripts) unless --figures-only
2. draws the new figures into figures_final/ (PDF + PNG + SVG) and copies run-derived figures produced by earlier generators
3. writes FINAL_PAPER_TABLES.tex and FINAL_PAPER_FIGURES.tex (figure / figure* blocks with captions and labels)
4. runs consistency checks (duplicate labels, missing graphics, missing captions, metric arrows, excluded/old model names, '--'/TBD cells)
Model naming is fixed in NAME below and used everywhere."""
import json, os, re, sys, glob, shutil, subprocess, csv, statistics as st, textwrap
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; O = W + "/ontocontrol"; F = W + "/figures_final"; T = W + "/paper_tables"
os.makedirs(F, exist_ok=True)
PY = sys.executable
NAME = {"ground": "GROUND", "onto": "GROUND-ONTO", "tl": "GROUND-TL"}
C_G, C_B, C_BB, C_N, C_SH = "#1f5fbf", "#d9822b", "#7a7a7a", "#2a9d8f", "#b0b0b0"   # GROUND, best baseline, backbone, other, shuffled
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
def save(fig, name):
    for ext in ("pdf", "png", "svg"): fig.savefig(f"{F}/{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig); return name
FIGS = []   # (name, caption, label, star)
def reg(name, cap, star=False): FIGS.append((name, cap, "fig:" + name.replace("fig_", ""), star))
def cellval(s):
    m = re.match(r"\s*(-?\d[\d.]*)(?:±([\d.]+))?(?:\s*\((\d+)\))?", s.replace("$\\pm$", "±"))
    return (float(m.group(1)), float(m.group(2) or 0), int(m.group(3) or 1)) if m else None
def read_tex(name):
    rows, hdr = [], None
    for line in open(f"{T}/{name}.tex"):
        line = line.strip()
        if not line.endswith("\\\\") or line.startswith("%") or "multicolumn" in line: continue
        cells = [re.sub(r"\\textbf\{(.*)\}", r"\1", c.strip()) for c in line[:-2].split(" & ")]
        if hdr is None: hdr = cells; continue
        rows.append(cells)
    return hdr, rows
# ------------------------------------------------------------------ 1. tables
if "--figures-only" not in sys.argv:
    env = dict(os.environ)
    for cmd in (["scripts/build_paper_tables.py"], ["scripts/build_paper_tables_rest.py"], ["scripts/build_muslr_depth.py"], ["scripts/oc_five_seed.py"],
                ["scripts/oc_generality_analyse.py"], ["scripts/build_factorial.py"], ["scripts/oc_extra_analyse.py"], ["scripts/final_statistics.py"], ["scripts/collect_final_results.py"]):
        subprocess.run([PY] + cmd, cwd=W, env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([PY, "scripts/oc_five_seed.py"], cwd=W, env={**env, "OC_SUFFIX": "_o2"}, check=True, stdout=subprocess.DEVNULL)
    if os.path.exists(W + "/ontocontrol_lvis/leaves_gx23_s0.jsonl"): subprocess.run([PY, "scripts/oc_lvis_analyse.py"], cwd=W, check=False, stdout=subprocess.DEVNULL)
    subprocess.run([PY, "scripts/collect_final_results.py"], cwd=W, check=True, stdout=subprocess.DEVNULL)
# ------------------------------------------------------------------ 2a. Figure A: architecture
fig, ax = plt.subplots(figsize=(7.0, 2.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
def box(x, y, w, h, text, fc, ec="#333333", style="round,pad=0.4", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=0.8, ls=ls)); ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333"))
FROZEN, TRAIN, OFF, INF = "#e8e8e8", "#cfe0f7", "#fbe3c9", "#d7efe9"
box(1, 27, 13, 9, "image $I$\n+ prompt $X$", "white"); box(19, 27, 20, 9, "frozen MLLM\n(Qwen2.5-VL-7B,\nvision + LM frozen)", FROZEN)
box(44, 27, 17, 9, "region lens /\nimage ABox $\\hat e(C|I)$", TRAIN); box(66, 27, 15, 9, "generation\n(claim fusion,\nS-CRD captions)", INF); box(86, 27, 13, 9, "certificate /\njoint check", INF)
box(1, 6, 18, 11, "user ontology $\\mathcal{T}_u$\n(custom / redefined\ncategories)", OFF, ls="--"); box(24, 6, 18, 11, "DL compilation\nleaves$_{\\mathcal{T}_u}(Q)$\n(offline, image-free)", OFF)
box(47, 6, 19, 11, "cached leaf evidence\n$s(C|I)=a\\,m+b\\,\\hat e+c$\n(once per image)", INF); box(71, 6, 24, 11, "GROUND-ONTO decision\n$\\max_{C} s(C|I) > \\tau$", INF)
arr(14, 31.5, 19, 31.5); arr(39, 31.5, 44, 31.5); arr(61, 31.5, 66, 31.5); arr(81, 31.5, 86, 31.5); arr(19, 11.5, 24, 11.5); arr(42, 11.5, 47, 11.5); arr(66, 11.5, 71, 11.5)
arr(29, 27, 56, 17); arr(52, 27, 56, 17)
for i, (c, l) in enumerate(((FROZEN, "frozen"), (TRAIN, "trained (Stage I/II)"), (OFF, "offline / symbolic"), (INF, "inference-only"))):
    ax.add_patch(FancyBboxPatch((2 + 24 * i, 0.3), 3, 2.2, boxstyle="round,pad=0.1", fc=c, ec="#333333", lw=0.5)); ax.text(6 + 24 * i, 1.4, l, va="center", fontsize=6.5)
reg(save(fig, "fig_A_architecture"), "GROUND with ontology-controllable grounding. Top: deployed generation path (frozen backbone, trained region lens/ABox, claim fusion for short answers, S-CRD for captions, certificate). Bottom: GROUND-ONTO compiles a user ontology into grounded leaves by entailment and decides queries from cached leaf evidence, without further training or model calls per ontology.", star=True)
# ------------------------------------------------------------------ 2b. Figure B: dataset comparison (Tables I/II)
def best_rows(name, ground_labels):
    hdr, rows = read_tex(name); out = []
    for j, h in enumerate(hdr[1:], 1):
        lower = "downarrow" in h; vals = {r[0]: cellval(r[j]) for r in rows if cellval(r[j])}
        native = {"LLaVA-1.5-7B", "LLaVA-NeXT-7B", "InternVL2.5-8B", "mPLUG-Owl3-7B"}
        g = {k: v for k, v in vals.items() if k in ground_labels}; b = {k: v for k, v in vals.items() if k not in ground_labels and k not in native and "backbone" not in k}
        bb = next(v for k, v in vals.items() if "backbone" in k)
        gk = (min if lower else max)(g, key=lambda k: g[k][0]); bk = (min if lower else max)(b, key=lambda k: b[k][0])
        out.append((re.sub(r"\$.*?\$", "", h.replace("CHAIR$_s$", "CHAIRs").replace("CHAIR$_i$", "CHAIRi")).strip(), lower, (gk, g[gk]), (bk, b[bk]), bb))
    return out
panels = best_rows("main_hallucination", {"GROUND released v4.2.7"}) + best_rows("main_reasoning", {"GROUND released v4.2.7", "GROUND-TL (task-LoRA, RTCONFIRM)"})
fig, axs = plt.subplots(2, 7, figsize=(7.2, 3.4))
for ax, (metric, lower, (gk, gv), (bk, bv), bbv) in zip(axs.flat, panels):
    xs = [0, 1, 2]; vals = [bbv, bv, gv]; cols = [C_BB, C_B, C_G]
    ax.bar(xs, [v[0] for v in vals], yerr=[v[1] for v in vals], color=cols, width=0.7, error_kw=dict(lw=0.6, capsize=1.5))
    lo = min(v[0] - v[1] for v in vals); hi = max(v[0] + v[1] for v in vals); pad = (hi - lo) * 0.6 + 0.5; ax.set_ylim(max(0, lo - pad), hi + pad * 0.5)
    ax.set_xticks(xs); ax.set_xticklabels(["backbone", bk.split(" (")[0][:10], gk.replace("GROUND released v4.2.7", "GROUND").replace("GROUND-TL (task-LoRA, RTCONFIRM)", "GROUND-TL")], rotation=55, ha="right", fontsize=6)
    ax.set_title(f"{metric}{' (lower=better)' if lower else ''}", fontsize=6.3)
axs.flat[-1].axis("off") if len(panels) < 14 else None
fig.tight_layout(w_pad=0.4, h_pad=0.6)
reg(save(fig, "fig_B_dataset_comparison"), "Per-metric comparison of the backbone, the strongest same-backbone baseline (named under each bar) and the best GROUND configuration; mean $\\pm$ SD over 5 seeds; each panel has its own scale. KG/Ontology-RAG is excluded by author decision.", star=True)
# ------------------------------------------------------------------ 2c. Figure C: performance-gap profile
gd = list(csv.DictReader(open(W + "/results/gap_dashboard.csv")))
cfgs = [("GROUND released v4.2.7 (A: gx23s binary / B: gx23c8 captions)", "GROUND v4.2.7", C_G, "o"), ("GROUND-TL (task-LoRA + modules, v21 ontology; RTCONFIRM reasoning)", "GROUND-TL", C_N, "s")]
metrics = list(dict.fromkeys(r["metric"] for r in gd))
fig, ax = plt.subplots(figsize=(7.0, 2.4))
for k, (cfg, lab, col, mk) in enumerate(cfgs):
    ys = [next((float(r["norm_gap"]) for r in gd if r["metric"] == m and r["ground_config"] == cfg and r["norm_gap"]), np.nan) for m in metrics]
    ax.scatter(np.arange(len(metrics)) + (k - 0.5) * 0.25, ys, color=col, marker=mk, s=22, label=lab, zorder=3)
ax.axhline(0, color="#333333", lw=0.8); ax.set_xticks(range(len(metrics))); ax.set_xticklabels([m.replace("CHAIR_s", "CHAIRs").replace("CHAIR_i", "CHAIRi") for m in metrics], rotation=40, ha="right")
ax.set_ylabel("normalized gap to strongest\nbaseline (>0 = GROUND wins)"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2); ax.grid(axis="y", alpha=0.3)
reg(save(fig, "fig_C_gap_profile"), "Signed normalized gap between each GROUND configuration and the strongest same-backbone baseline on every primary metric (gap divided by the pooled seed SD, floored at 0.5 units; direction-corrected so positive means GROUND is better). Source: results/gap\\_dashboard.csv.", star=True)
# ------------------------------------------------------------------ 2d. Figure D: component ablation (paired diffs, Table 13)
t13 = json.load(open("/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table13/table.json"))["rows"]
abl = {"ground_gx23s_nofusion": "w/o claim fusion", "ground_gx23s_notbox": "w/o T-Box reasoning", "ground_e35_lora_only": "LoRA-only control", "ground_e35_writeback_v427": "generic write-back", "ground_gx23": "legacy runtime v4.2.5"}
sel = [r for r in t13 if r["comparison"].split(" vs ")[1] in abl and r["comparison"].split(" vs ")[0] in ("POPE accuracy", "POPE f1_adversarial", "POPE f1_popular", "POPE f1_random")]
fig, ax = plt.subplots(figsize=(3.6, 2.8)); ys = np.arange(len(sel))
for y, r in zip(ys, sel):
    col = C_G if r["ci_lo"] > 0 else (C_B if r["ci_hi"] < 0 else C_BB)
    ax.errorbar(r["delta_pp"], y, xerr=[[r["delta_pp"] - r["ci_lo"]], [r["ci_hi"] - r["delta_pp"]]], fmt="o", color=col, ms=3.5, lw=0.9, capsize=1.5)
ax.axvline(0, color="#333333", lw=0.7); ax.set_yticks(ys); ax.set_yticklabels([f"{abl[r['comparison'].split(' vs ')[1]]}: {r['comparison'].split(' vs ')[0].replace('POPE ', '').replace('f1_', 'F1 ')}" for r in sel], fontsize=6)
ax.set_xlabel("deployed GROUND minus variant (pp), 95% CI")
reg(save(fig, "fig_D_ablation"), "Component ablations as paired differences (deployed GROUND v4.2.7 config A minus the variant) on POPE, image-clustered bootstrap 95% CIs (B = 10,000; Table 13). Blue: GROUND significantly better; grey: CI covers 0.")
# ------------------------------------------------------------------ 2e. Figure I: robustness (OntoControl corruption / coverage / evidence noise)
agg = json.load(open(O + "/ROBUSTNESS.json")); nz = json.load(open(O + "/NOISE_ROBUSTNESS.json"))["agg"]
fs = {s: json.load(open(O + f"/FIVE_SEED_RESULTS{s}.json")) for s in ("", "_o2")}
def b1c(sfx): return next(r["acc"] for r in fs[sfx] if r["ontology"] == "user" and r["method"].startswith("B1 compiled"))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
for k, (kind, xl) in enumerate((("corruption", "member corruption $\\rho$"), ("coverage", "member coverage $\\kappa$"))):
    for o, sfx, ls in (("o1", "", "-"), ("o2", "_o2", "--")):
        r = sorted([a for a in agg if a["ontology"] == o and a["kind"] == kind], key=lambda a: a["level"])
        axs[k].errorbar([a["level"] for a in r], [a["acc"] for a in r], yerr=[a["acc_sd"] for a in r], color=C_G, ls=ls, marker="o", ms=3, lw=1.4, capsize=1.5, label=f"GROUND-ONTO ({o})")
        axs[k].axhline(b1c(sfx), color=C_B, ls=ls, lw=0.9, label=f"best baseline, clean ontology ({o})")
    axs[k].set_xlabel(xl); axs[k].grid(alpha=0.3)
for o, ls in (("o1", "-"), ("o2", "--")):
    r = [a for a in nz if a["ontology"] == o]
    axs[2].plot([a["sigma"] for a in r], [a["GROUND-ONTO|acc"] for a in r], color=C_G, ls=ls, marker="o", ms=3, lw=1.4, label=f"GROUND-ONTO ({o})")
    axs[2].plot([a["sigma"] for a in r], [a["B2|acc"] for a in r], color=C_B, ls=ls, marker="s", ms=3, lw=1.0, label=f"B2 LLM-compiled ({o})")
    axs[2].plot([a["sigma"] for a in r], [a["B1-compiled|acc"] for a in r], color=C_N, ls=ls, marker="^", ms=3, lw=1.0, label=f"B1-compiled ({o})")
axs[2].set_xlabel("evidence noise $\\sigma$ (logit units)"); axs[2].grid(alpha=0.3)
axs[0].set_ylabel("TEST accuracy (%)"); axs[0].legend(frameon=False, fontsize=5.8, loc="lower left"); axs[2].legend(frameon=False, fontsize=5.5, loc="lower left")
fig.tight_layout()
reg(save(fig, "fig_I_robustness"), "Robustness of GROUND-ONTO. Left/centre: the ontology given to the method is corrupted (members replaced at rate $\\rho$) or truncated (members kept with probability $\\kappa$) while gold follows the true ontology; mean $\\pm$ SD over 5 Stage-II seeds of the mean of 10 draws; horizontal lines: best baseline with the clean ontology. Right: Gaussian noise added to every method's evidence scores (seed-0 evidence, 5 draws). Thresholds refit on DEV in every condition.", star=True)
# standard-model coverage/corruption (E09 fixed-weight runs), clean re-draw of the paper's Figure 4
R = os.environ.get("GROUND_RESULTS", "/ceph_data/tahirahmad/GROUND_v2/results")
def rv(pattern, key):
    v = [json.load(open(p))["metrics"][key] * 100 for p in glob.glob(f"{R}/{pattern}/metrics.json") if "_superseded" not in p and key in json.load(open(p))["metrics"]]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None
var = [("cov25", "25%\ncov."), ("cov50", "50%\ncov."), ("cov75", "75%\ncov."), ("cor10", "10%\ncorr."), ("cor20", "20%\ncorr.")]
fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.1))
for ax, (bench, key, lab) in zip(axs, (("pope", "f1_adversarial", "POPE-A F1"), ("gqa", "accuracy", "GQA accuracy"))):
    vals = [rv(f"FW/FW_ground_gx23s_fw_{v}_{bench}_*", key) for v, _ in var]; full = rv(f"E*/E*_ground_gx23s_{bench}_*_s[0-4]", key)
    ax.bar(range(len(var)), [v[0] for v in vals], yerr=[v[1] for v in vals], color=[C_G] * 3 + [C_B] * 2, width=0.65, error_kw=dict(lw=0.6, capsize=1.5))
    ax.axhline(full[0], color="#333333", ls="--", lw=0.9); ax.text(len(var) - 0.5, full[0], f"full T-Box {full[0]:.1f}", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(var))); ax.set_xticklabels([l for _, l in var], fontsize=6.3); ax.set_ylabel(lab); lo = min(v[0] - v[1] for v in vals); ax.set_ylim(lo - 3, max(v[0] + v[1] for v in vals) + 1.5)
fig.tight_layout()
reg(save(fig, "fig_I2_standard_coverage"), "Deployed GROUND (fixed weights, 3 seeds, mean $\\pm$ SD) when its own T-Box is reduced or corrupted at inference: POPE-A F1 and GQA barely move, i.e. the standard benchmarks are insensitive to the ontology (an honest null; compare the OntoControl dose-response in Figure~\\ref{fig:I_robustness}).")
# ------------------------------------------------------------------ 2f. Figure J: efficiency Pareto
hdr, rows = read_tex("efficiency"); eff = {r[0]: cellval(r[1]) for r in rows if cellval(r[1])}
hh, hr = read_tex("main_hallucination"); popeA = {r[0]: cellval(r[3]) for r in hr if cellval(r[3])}; chs = {r[0]: cellval(r[4]) for r in hr if cellval(r[4])}
alias = {"Qwen2.5-VL-7B backbone": "Qwen2.5-VL-7B (backbone)", "GROUND v4.2.7 config A (binary path)": "GROUND released v4.2.7", "GROUND v4.2.7 config B (captions, S-CRD)": "GROUND released v4.2.7"}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
MK = {"Qwen2.5-VL-7B backbone": ("x", C_BB), "VCD": ("v", C_B), "OPERA": ("^", C_B), "SPIN": ("<", C_B), "MR-MKG": (">", C_B), "Post-hoc DL verifier": ("D", C_B),
      "ASD/AOD": ("P", C_B), "VTI": ("*", C_B), "GROUND v4.2.7 config A (binary path)": ("o", C_G), "GROUND v4.2.7 config B (captions, S-CRD)": ("s", C_G)}
SH = {"Qwen2.5-VL-7B backbone": "backbone", "Post-hoc DL verifier": "post-hoc verifier", "GROUND v4.2.7 config A (binary path)": "GROUND (config A)", "GROUND v4.2.7 config B (captions, S-CRD)": "GROUND (config B)"}
handles = {}
for ax, (qual, lab, cfg) in zip(axs, ((popeA, "POPE-A F1 (higher better)", "config A"), (chs, "CHAIR$_s$ (lower better)", "config B"))):
    for k, v in eff.items():
        if "GROUND" in k and cfg not in k: continue
        q = qual.get(alias.get(k, k))
        if not q or k not in MK: continue
        mk, col = MK[k]
        h = ax.errorbar(v[0], q[0], xerr=v[1], yerr=q[1], fmt=mk, color=col, ms=5 if "GROUND" in k else 4, lw=0.5, capsize=1, mfc=col if "GROUND" in k else "white", mew=1.0)
        handles[SH.get(k, k)] = h
    ax.set_xlabel("decode latency (ms/token, lower better)"); ax.set_ylabel(lab); ax.grid(alpha=0.3)
fig.legend(list(handles.values()), list(handles.keys()), frameon=False, fontsize=6.3, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(rect=(0, 0.1, 1, 1))
reg(save(fig, "fig_J_efficiency_pareto"), "Quality versus decode latency (batch 1, 256 new tokens, idle A6000, mean $\\pm$ SD over 3 profiling repeats). Left: POPE-A F1 with GROUND config A; right: CHAIR$_s$ with GROUND config B (captions).", star=True)
# ------------------------------------------------------------------ 2g. Figure L: MuSLR depth
md = json.load(open(T + "/muslr_depth.json"))["results"]
depths = sorted([d for d in md["GROUND-TL"] if d != "all"], key=lambda s: int(s.replace("depth", "")))
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for lab, col, mk in (("Qwen2.5-VL-7B", C_BB, "x"), ("MR-MKG", C_B, "s"), ("GROUND v4.2.7", C_N, "^"), ("GROUND-TL", C_G, "o")):
    ax.plot([int(d.replace("depth", "")) for d in depths], [md[lab][d][0] for d in depths], marker=mk, color=col, ms=3.5, lw=1.2, label=lab)
ax.set_xlabel("MuSLR reasoning depth"); ax.set_ylabel("accuracy (%)"); ax.legend(frameon=False, fontsize=6); ax.grid(alpha=0.3)
reg(save(fig, "fig_L_muslr_depth"), "MuSLR accuracy by reasoning depth (pooled over 5 seeds per method; all other baselines in Table~\\ref{tab:muslr_depth}).")
# ------------------------------------------------------------------ 2h. Figure M: OntoControl across backbones
gen = json.load(open(O + "/GENERALITY.json"))
def qrow(sfx, pre): return next(r for r in fs[sfx] if r["ontology"] == "user" and r["method"].startswith(pre))
bars = {}
for sfx, on in (("", "o1"), ("_o2", "o2")):
    bars[("Qwen2.5-VL-7B", on)] = [(qrow(sfx, "B0")["acc"], 0), (qrow(sfx, "B1 compiled")["acc"], 0), (qrow(sfx, "B2")["acc"], 0), (qrow(sfx, "GROUND-ONTO (fused)")["acc"], qrow(sfx, "GROUND-ONTO (fused)")["acc_sd"]),
                                   (qrow(sfx, "GROUND-ONTO (fused) SHUFFLED")["acc"], qrow(sfx, "GROUND-ONTO (fused) SHUFFLED")["acc_sd"])]
    for X, lab in (("llava_1_5_7b", "LLaVA-1.5-7B"), ("internvl2_5_8b", "InternVL2.5-8B")):
        m = gen[X][on]["methods"]; bars[(lab, on)] = [(m[k]["acc"], 0) for k in ("B0 no definitions", "B1 compiled member list in context", "B2 LLM-compiled members + leaf evidence", "GROUND-ONTO compile-then-verify", "GROUND-ONTO SHUFFLED ontology")]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
mn = ["no definitions", "member list in context", "LLM-compiled (B2)", "GROUND-ONTO", "GROUND-ONTO, shuffled"]; cols = [C_BB, C_N, C_B, C_G, C_SH]
for ax, on in zip(axs, ("o1", "o2")):
    for i, bk in enumerate(("Qwen2.5-VL-7B", "LLaVA-1.5-7B", "InternVL2.5-8B")):
        for j, (v, e) in enumerate(bars[(bk, on)]): ax.bar(i + (j - 2) * 0.16, v, 0.15, yerr=e, color=cols[j], label=mn[j] if i == 0 else None, error_kw=dict(lw=0.6, capsize=1))
    ax.set_xticks(range(3)); ax.set_xticklabels(["Qwen2.5-VL-7B\n(GROUND, 5 seeds)", "LLaVA-1.5-7B\n(no GROUND training)", "InternVL2.5-8B\n(no GROUND training)"], fontsize=6.3)
    ax.set_title(f"user ontology {on}"); ax.set_ylim(40, 100); ax.grid(axis="y", alpha=0.3)
axs[0].set_ylabel("TEST accuracy (%)"); fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=6.5, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
reg(save(fig, "fig_M_ontocontrol"), "OntoControl: obeying a user ontology the backbone never saw (300 untouched TEST images, DEV thresholds). GROUND-ONTO leads every baseline on all three backbones and both independently generated ontologies; the shuffled-ontology control collapses. All 48 GROUND-ONTO comparisons are significant after Holm correction (statistics/FINAL\\_STATISTICAL\\_ANALYSIS.md).", star=True)
# ------------------------------------------------------------------ 2i. Figure N: OntoControl qualitative (real images, successes and failures)
try:
    import zipfile, io as _io
    from PIL import Image
    D = os.environ.get("GROUND_DATA", "/ceph_data/tahirahmad/GROUND_v2/data"); zimg = zipfile.ZipFile(f"{D}/coco/train2014.zip")
    ns = {"__name__": "x"}; import contextlib
    with contextlib.redirect_stdout(_io.StringIO()):
        os.environ["OC_SUFFIX"] = ""; exec(compile(open(W + "/scripts/oc_analyse.py").read(), "oa", "exec"), ns)
    res, table, U = ns["res"]["user"], ns["table"], ns["U"]; S, gt, tq = res["test"], res["gold_test"], res["test_q"]
    th = {r["method"]: r["threshold_dev"] for r in table if r["ontology"] == "user"}; G = "GROUND-ONTO (fused)"; B2 = "B2 LLM-compiled members + same grounded evidence (VisProg-style)"
    rng = np.random.default_rng(0); picks = []
    for want, n in ((("conflict", True, True, False), 3), (("any", True, True, True), 1), (("fail", False, None, None), 2)):
        cand = [i for i, q in enumerate(tq) if (want[0] != "conflict" or q["conflict"]) and ((S[G][i] > th[G]) == gt[i]) == want[1]
                and (want[2] is None or ((S[B2][i] > th[B2]) == gt[i]) == (not want[2]))]
        picks += [(want[0], int(i)) for i in rng.choice(cand, size=min(n, len(cand)), replace=False)]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 6.0))
    for ax, (kind, i) in zip(axs.flat, picks):
        q = tq[i]; img = Image.open(_io.BytesIO(zimg.read(f"train2014/{q['file']}"))).convert("RGB"); ax.imshow(img); ax.axis("off")
        d = U[q["category"]]; rule = "; ".join(f"{r['type']} {', '.join(r['of'][:6])}{'...' if len(r['of']) > 6 else ''}" for r in d["rules"])
        ok = lambda m: "yes" if S[m][i] > th[m] else "no"
        tag = {"conflict": "success (prior conflict)", "any": "success", "fail": "failure"}[kind]
        txt = (f"[{tag}] Is there a \"{q['category']}\"?\n" + textwrap.fill(f"user rule: {rule}", 52) + f"\npresent members: {', '.join(q.get('members_present', [])) or 'none'}"
               f"\ngold {'yes' if gt[i] else 'no'} | B2 LLM-compiled {ok(B2)} | GROUND-ONTO {ok(G)}")
        ax.set_title(txt, fontsize=5.6, loc="left")
    fig.tight_layout(h_pad=2.5)
    reg(save(fig, "fig_N_ontocontrol_examples"), "OntoControl examples drawn at random (fixed seed) from TEST, ontology o1, seed-0 evidence: prior-conflict successes, a generic success, and failures of GROUND-ONTO. Failures arise from leaf grounding (missed or hallucinated leaf objects), not from the compilation.", star=True)
except Exception as e:
    print("qualitative OntoControl figure skipped:", e)
# ------------------------------------------------------------------ 2j. copy run-derived figures from earlier generators
COPY = [("ground_naacl_revision/20261007T044437Z_21c821/figures/fig_confusion", "fig_E_router_confusion", "Concept-router diagnostics on 500 DEV captions: category confusion and top-k accuracy (E52)."),
        ("ground_naacl_revision/20261007T044437Z_21c821/figures/fig2b_abstention", "fig_E2_router_abstention", "Router abstention behaviour (E6)."),
        ("ground_naacl_revision/20261007T044437Z_21c821/code/GROUND_project/reports/figures/paper/fig_qual_pope", "fig_F_entity_examples", "Entity-grounded claim reasoning on POPE (E24, seed 0): corrected answers, a shared error and failures, with the entity evidence that enters Eq.~(14)."),
        ("experiments/ground_results_v2_recovery_20261008T073246Z/figures/fig_e3_selective", "fig_G_causal_intervention", "Causal axiom intervention (corrected E3): editing one axiom changes the dependent claims and leaves unrelated claims unchanged."),
        ("ground_naacl_revision/20261007T044437Z_21c821/figures/fig_geometry", "fig_H_geometry", "Geometry variants: Stage-I fidelity and downstream metrics (E08); a 2-D view is illustrative, fidelity is measured in all dimensions."),
        ("ground_naacl_revision/20261007T044437Z_21c821/code/GROUND_project/reports/figures/paper/fig_qual_captions", "fig_K_caption_examples", "Caption examples: corrected hallucinations, new errors and persistent errors (E24)."),
        ("ground_naacl_revision/20261007T044437Z_21c821/figures/fig_scrd", "fig_S_scrd_mechanism", "Mechanistic effect of S-CRD on token probabilities (E49)."),
        ("ground_naacl_revision/20261007T044437Z_21c821/figures/fig_scaling", "fig_S2_agca_scaling", "AGCA bias time and memory versus ontology size: dense versus sparse versus rank-$r$ (E12).")]
for src, dst, cap in COPY:
    for ext in ("pdf", "png"):
        p = f"/home/tahirahmad/GROUND_project/{src}.{ext}"
        if os.path.exists(p): shutil.copy(p, f"{F}/{dst}.{ext}")
    reg(dst, cap + " (run-derived figure from the earlier generator; copied unchanged.)")
# ------------------------------------------------------------------ 3. LaTeX inclusion files
TABLES = [("main_hallucination", "Hallucination results (Protocol A, Qwen2.5-VL-7B; mean $\\pm$ SD, n runs)."), ("main_reasoning", "Reasoning results (mean $\\pm$ SD, n runs)."),
          ("ontology_validation", "Ontology-candidate validation."), ("domain", "Cross-domain evaluation (VQA-RAD, SLAKE)."), ("ontology", "Ontology consistency on saved captions."),
          ("verification", "Verification and coverage diagnostics."), ("activated_constraints", "Activated-constraint diagnostics."), ("ablation", "Component ablations and controls."),
          ("router", "Routing comparisons."), ("geometry", "Geometric variants."), ("fidelity", "Per-type geometric fidelity."), ("sweep_dev_a", "DEV sweeps (AGCA $\\lambda$, router $k$)."),
          ("sweep_dev_b", "DEV sweep of CRD strength."), ("paired_stats", "Paired comparisons with the frozen backbone and baselines (B = 10,000, Holm)."), ("muslr_depth", "MuSLR accuracy by depth."),
          ("efficiency", "Inference efficiency."), ("ontocontrol", "OntoControl, user ontology o1 (5 seeds)."), ("ontocontrol_o2", "OntoControl, user ontology o2 (5 seeds)."),
          ("ontocontrol_generality", "OntoControl on other backbones without GROUND training."), ("robustness", "OntoControl robustness to ontology corruption and coverage."),
          ("noise_robustness", "OntoControl robustness to evidence noise."), ("ontocontrol_lexical", "OntoControl under misleading category names (lexical ambiguity)."), ("factorial", "Interpretation x decision factorial."), ("ontocontrol_wn", "OntoControl-WordNet (real ontology, user edits)."), ("compiler_detector", "Stronger compiler and detector evidence."), ("ontocontrol_lvis", "OntoControl-LVIS (long-tail vocabulary).")]
TL = ["% AUTO-GENERATED by scripts/generate_all_paper_artifacts.py"]
for name, cap in TABLES:
    if not os.path.exists(f"{T}/{name}.tex"): TL.append(f"% MISSING TABLE: {name}"); continue
    TL += ["\\begin{table*}[t]", "\\centering", "\\small", "\\resizebox{\\textwidth}{!}{%", f"\\input{{paper_tables/{name}}}", "}", f"\\caption{{{cap}}}", f"\\label{{tab:{name}}}", "\\end{table*}", ""]
open(W + "/FINAL_PAPER_TABLES.tex", "w").write("\n".join(TL) + "\n")
FL = ["% AUTO-GENERATED by scripts/generate_all_paper_artifacts.py"]
for name, cap, lab, star in FIGS:
    env = "figure*" if star else "figure"
    FL += [f"\\begin{{{env}}}[t]", "\\centering", f"\\includegraphics[width={'\\textwidth' if star else '\\columnwidth'}]{{figures_final/{name}.pdf}}", f"\\caption{{{cap}}}", f"\\label{{{lab}}}", f"\\end{{{env}}}", ""]
open(W + "/FINAL_PAPER_FIGURES.tex", "w").write("\n".join(FL) + "\n")
# ------------------------------------------------------------------ 4. checks
issues = []
labels = re.findall(r"\\label\{([^}]+)\}", open(W + "/FINAL_PAPER_TABLES.tex").read() + open(W + "/FINAL_PAPER_FIGURES.tex").read())
dups = {l for l in labels if labels.count(l) > 1}; issues += [f"duplicate label {d}" for d in dups]
for g in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", open(W + "/FINAL_PAPER_FIGURES.tex").read()):
    if not os.path.exists(f"{W}/{g}"): issues.append(f"missing graphic {g}")
refs = re.findall(r"\\ref\{([^}]+)\}", open(W + "/FINAL_PAPER_FIGURES.tex").read()); issues += [f"undefined ref {r}" for r in refs if r not in labels]
for name, _ in TABLES:
    p = f"{T}/{name}.tex"
    if not os.path.exists(p): issues.append(f"missing table {name}"); continue
    s = "\n".join(l for l in open(p).read().splitlines() if not l.lstrip().startswith("%"))
    if "TBD" in s: issues.append(f"{name}: TBD cell")
    for h in re.findall(r"CHAIR[^&\\]*?\\\$\\\\uparrow", s): issues.append(f"{name}: CHAIR marked higher-better")
    nd = s.count(" -- ");
    if nd: issues.append(f"{name}: {nd} '--' (no-run) cells")
    if "OMP" in s: issues.append(f"{name}: obsolete OMP name")
json.dump({"figures": [f[0] for f in FIGS], "tables": [t[0] for t in TABLES], "issues": issues}, open(F + "/ARTIFACT_CHECK.json", "w"), indent=1)
print(len(FIGS), "figures,", len(TABLES), "tables;", len(issues), "check notes:"); [print("  -", i) for i in issues]
