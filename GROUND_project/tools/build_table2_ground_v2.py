#!/usr/bin/env python
"""Build Table 2 with GROUND v2 trained results (3-seed mean±std).
Reads baselines from outputs/table2/summary.json and merges GROUND v2
checkpoint eval results from outputs/ground_v2_trained/.
Writes outputs/table2_ground_v2.md and outputs/table2_ground_v2.tex
"""
import json, glob, numpy as np
from pathlib import Path

# ── datasets ────────────────────────────────────────────────────────────────
DS_KEYS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa_img", "mmmu", "muslr"]
DS_LABELS = {
    "pope":          "POPE F1",
    "aokvqa":        "A-OKVQA",
    "okvqa":         "OK-VQA",
    "gqa":           "GQA",
    "scienceqa_img": "ScienceQA",
    "mmmu":          "MMMU",
    "muslr":         "MuSLR",
}
# eval_ground_v2.py saves under dataset key name (no _img suffix for scienceqa)
DS_EVAL_KEY = {
    "pope":          "pope",
    "aokvqa":        "aokvqa",
    "okvqa":         "okvqa",
    "gqa":           "gqa",
    "scienceqa_img": "scienceqa",
    "mmmu":          "mmmu",
    "muslr":         "muslr",
}

# ── method ordering & labels ─────────────────────────────────────────────────
METHODS = [
    ("llava_1_5",      "LLaVA-1.5"),
    ("llava_next",     "LLaVA-NeXT"),
    ("spin",           "SPIN"),
    ("vcd",            "VCD"),
    ("kg_onto_rag",    "KG/Onto-RAG"),
    ("qwen2_5_vl",     "Qwen2.5-VL (0-shot)"),
    ("crd_only",       "CRD-only†"),
    ("ground_v2",      "GROUND v2 (ours)"),
]

SEEDS = [13, 42, 100]

# ── load baselines from existing summary ─────────────────────────────────────
def load_baselines():
    summary = json.load(open("outputs/table2/summary.json"))
    data = {}
    for key, label in METHODS:
        if key == "ground_v2":
            continue
        m = summary["methods"].get(key)
        if m is None:
            continue
        dm = m.get("datasets_mean", {})
        row = {}
        for ds in DS_KEYS:
            dd = dm.get(ds, {})
            if ds == "pope":
                mean = dd.get("pope_f1_mean")
                std  = dd.get("pope_f1_std", 0.0)
            else:
                mean = dd.get("accuracy_mean")
                std  = dd.get("accuracy_std", 0.0)
            if mean is not None:
                row[ds] = (mean * 100, std * 100)
        data[key] = row
    return data

# ── load GROUND v2 results ───────────────────────────────────────────────────
def load_ground_v2():
    row = {}
    for ds in DS_KEYS:
        eval_ds = DS_EVAL_KEY[ds]
        vals = []
        for seed in SEEDS:
            # Stage 3 checkpoint results
            f = f"outputs/ground_v2_trained/s3_{eval_ds}_s{seed}.json"
            try:
                d = json.load(open(f))
                v = list(d["datasets"].values())[0]
                acc = v.get("pope_f1", v.get("accuracy"))
                if acc is not None:
                    vals.append(float(acc))
            except Exception:
                pass
        if vals:
            row[ds] = (float(np.mean(vals)), float(np.std(vals)))
    return row

# ── format helpers ────────────────────────────────────────────────────────────
def fmt_md(mean, std):
    return f"{mean:.1f}±{std:.1f}"

def fmt_tex(mean, std):
    return f"{mean:.1f}$\\pm${std:.1f}"

def best_in_col(data_rows, ds):
    """Return max mean across all methods for a dataset column."""
    vals = []
    for _, row in data_rows:
        if ds in row:
            vals.append(row[ds][0])
    return max(vals) if vals else None

# ── build table ──────────────────────────────────────────────────────────────
def build(data_rows):
    baselines = load_baselines()
    gv2 = load_ground_v2()

    rows = []
    for key, label in METHODS:
        if key == "ground_v2":
            rows.append((label, gv2))
        else:
            rows.append((label, baselines.get(key, {})))

    # compute column bests for bolding
    bests = {ds: best_in_col(rows, ds) for ds in DS_KEYS}

    return rows, bests

# ── markdown output ───────────────────────────────────────────────────────────
def write_markdown(rows, bests, path):
    header = "| Method | " + " | ".join(DS_LABELS[d] for d in DS_KEYS) + " |"
    sep    = "|--------|" + "|".join(["--------"] * len(DS_KEYS)) + "|"
    lines  = [
        "## Table 2 — Accuracy (mean ± std %, 3 seeds)",
        "",
        header, sep,
    ]
    for label, row in rows:
        cells = [label]
        for ds in DS_KEYS:
            if ds in row:
                mean, std = row[ds]
                s = fmt_md(mean, std)
                if abs(mean - bests[ds]) < 0.05:
                    s = f"**{s}**"
                cells.append(s)
            else:
                cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "† CRD-only = GROUND v2 without ontology retrieval.",
        "Best result per column in **bold**.",
        "GROUND v2 evaluated on Stage 3 checkpoint (3 seeds: 13, 42, 100).",
    ]
    Path(path).write_text("\n".join(lines))
    print(f"Markdown → {path}")

# ── latex output ──────────────────────────────────────────────────────────────
def write_latex(rows, bests, path):
    ncols = len(DS_KEYS)
    col_spec = "l" + "c" * ncols
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Comparison with baselines (accuracy mean\,$\pm$\,std over 3 seeds).}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + col_spec + r"}",
        r"\toprule",
        r"Method & " + " & ".join(DS_LABELS[d] for d in DS_KEYS) + r" \\",
        r"\midrule",
    ]
    for i, (label, row) in enumerate(rows):
        # separator before our model
        if label.startswith("GROUND"):
            lines.append(r"\midrule")
        cells = [label]
        for ds in DS_KEYS:
            if ds in row:
                mean, std = row[ds]
                s = fmt_tex(mean, std)
                if abs(mean - bests[ds]) < 0.05:
                    s = r"\textbf{" + s + r"}"
                cells.append(s)
            else:
                cells.append("---")
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ]
    Path(path).write_text("\n".join(lines))
    print(f"LaTeX → {path}")

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rows, bests = build(None)

    # Print to terminal
    print("\n" + "=" * 90)
    print("TABLE 2 — GROUND v2 vs Baselines (mean ± std %, 3 seeds)")
    print("=" * 90)
    header = f"{'Method':<24}" + "".join(f"{DS_LABELS[d]:>14}" for d in DS_KEYS)
    print(header)
    print("-" * 90)
    for label, row in rows:
        line = f"{label:<24}"
        for ds in DS_KEYS:
            if ds in row:
                mean, std = row[ds]
                mark = "*" if abs(mean - bests[ds]) < 0.05 else " "
                line += f"{mean:>10.1f}{mark:1}{std:>2.1f} "
            else:
                line += f"{'—':>14}"
        print(line)
    print("-" * 90)
    print("* = best in column")

    write_markdown(rows, bests, "outputs/table2_ground_v2.md")
    write_latex(rows, bests, "outputs/table2_ground_v2.tex")
