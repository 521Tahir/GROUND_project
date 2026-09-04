#!/usr/bin/env python3
"""Table 3 — MuSLR accuracy stratified by reasoning depth (2-3, 4-5, 6-7, 8-9).

Uses GROUND-v2-Impr. (3 seeds) from outputs/table2_extended/preds_ground_v2_improved_s*.jsonl
and baselines from outputs/table2_full/results/<method>/seed_*_test.jsonl.

Bootstrap 95% CI on accuracy per depth bin (10 000 resamples).
Writes: outputs/table3_final.{md,csv,tex}
"""
from __future__ import annotations
import json, glob, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, "src")

OUTDIR = Path("outputs")
OUTDIR.mkdir(exist_ok=True)
SEEDS  = [13, 42, 100]
BINS   = [("2–3", {2,3}), ("4–5", {4,5}), ("6–7", {6,7}), ("8–9", {8,9})]
N_BOOT = 10_000

METHODS = [
    ("internvl2_5",        "InternVL2.5"),
    ("mplug_owl3",         "mPLUG-Owl3"),
    ("llava_1_5",          "LLaVA-1.5"),
    ("llava_next",         "LLaVA-NeXT"),
    ("spin",               "SPIN"),
    ("vcd",                "VCD"),
    ("kg_onto_rag",        "KG/Onto-RAG"),
    ("qwen2_5_vl",         "Qwen2.5-VL"),
    ("crd_only",           "CRD-only"),
    ("ground",             "GROUND"),
    ("ground_v2",          "GROUND-v2"),
    ("ground_v2_improved", "GROUND-v2-Impr."),
]


# ── helpers ─────────────────────────────────────────────────────────────────

_LETTER = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
_CHOICE = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)

def resolve_letter(pred: str, prompt: str = "") -> str:
    m = _LETTER.match(str(pred).strip())
    if not m:
        return pred
    letter = m.group(1).upper()
    opts = {om.group(1).upper(): om.group(2).strip() for om in _CHOICE.finditer(prompt)}
    return opts.get(letter, pred)

def norm(t: str) -> str:
    t = str(t).lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())

def is_correct(pred: str, gold: str, prompt: str = "") -> int:
    pred_r = resolve_letter(pred, prompt)
    # also try stripping leading letter from gold answer choices like "B. The person..."
    gold_clean = re.sub(r"^[A-Fa-f]\.\s*", "", str(gold)).strip()
    p, g = norm(pred_r), norm(gold_clean)
    g_raw = norm(gold)
    return int(p == g or p == g_raw or (g and g in p) or (g and p in g)
               or (g_raw and g_raw in p) or (g_raw and p in g_raw))

def bootstrap_mean_ci(vals: list, n: int = N_BOOT, seed: int = 42):
    a = np.array(vals, dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = rng.choice(a, size=(n, len(a)), replace=True).mean(axis=1)
    return float(a.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ── load MuSLR depth map ────────────────────────────────────────────────────

def load_depth_maps():
    from datasets import load_dataset
    ds = load_dataset("Aiden0526/MuSLR", split="train", cache_dir="data/cache")
    id2depth   = {r["id"]: int(r["depth"]) for r in ds}   # "flickr30k_7760" -> 8
    idx2depth  = {i: int(ds[i]["depth"]) for i in range(len(ds))}  # 0 -> 8
    return id2depth, idx2depth


# ── load predictions ─────────────────────────────────────────────────────────

def load_improved(id2depth, idx2depth):
    """GROUND-v2-Impr.: preds_ground_v2_improved_s{seed}.jsonl with integer sample_id."""
    by_bin: dict = {b: [] for b, _ in BINS}
    by_bin["Overall"] = []
    for seed in SEEDS:
        path = Path("outputs/table2_extended") / f"preds_ground_v2_improved_s{seed}.jsonl"
        if not path.exists():
            continue
        for line in path.open():
            r = json.loads(line)
            if r.get("dataset") != "muslr":
                continue
            sid = r.get("sample_id")
            depth = idx2depth.get(int(sid)) if isinstance(sid, int) else id2depth.get(sid)
            if depth is None:
                continue
            ok = is_correct(r.get("prediction", ""), r.get("answer", ""), r.get("prompt", ""))
            by_bin["Overall"].append(ok)
            for label, dset in BINS:
                if depth in dset:
                    by_bin[label].append(ok)
    return by_bin

def load_multistage(id2depth, idx2depth):
    """GROUND-v2-MS: preds_ground_v2_multistage_s{seed}.jsonl"""
    by_bin: dict = {b: [] for b, _ in BINS}
    by_bin["Overall"] = []
    for seed in SEEDS:
        path = Path("outputs/table2_extended") / f"preds_ground_v2_multistage_s{seed}.jsonl"
        if not path.exists():
            continue
        for line in path.open():
            r = json.loads(line)
            if r.get("dataset") != "muslr":
                continue
            sid = r.get("sample_id")
            depth = idx2depth.get(int(sid)) if isinstance(sid, int) else id2depth.get(sid)
            if depth is None:
                continue
            ok = is_correct(r.get("prediction", ""), r.get("answer", ""), r.get("prompt", ""))
            by_bin["Overall"].append(ok)
            for label, dset in BINS:
                if depth in dset:
                    by_bin[label].append(ok)
    return by_bin

def load_baseline(method, id2depth):
    """Old-format baselines: seed_*_test.jsonl with string sample_id."""
    by_bin: dict = {b: [] for b, _ in BINS}
    by_bin["Overall"] = []
    base = Path("outputs/table2_full/results") / method
    for seed in SEEDS:
        for fname in [f"seed_{seed}_test.jsonl", f"seed_{seed}.jsonl"]:
            path = base / fname
            if not path.exists():
                continue
            for line in path.open():
                r = json.loads(line)
                if r.get("dataset") != "muslr":
                    continue
                sid = r.get("sample_id")
                depth = id2depth.get(str(sid))
                if depth is None:
                    continue
                ok = is_correct(r.get("prediction", ""), r.get("answer", ""), r.get("prompt", ""))
                by_bin["Overall"].append(ok)
                for label, dset in BINS:
                    if depth in dset:
                        by_bin[label].append(ok)
            break
    return by_bin


# ── format ──────────────────────────────────────────────────────────────────

def fmt(vals, bold=False):
    if not vals:
        return "—"
    mean, lo, hi = bootstrap_mean_ci(vals)
    if np.isnan(mean):
        return "—"
    s = f"{mean*100:.1f}"
    if bold:
        s = f"**{s}**"
    return s

def fmt_full(vals):
    if not vals:
        return "—"
    mean, lo, hi = bootstrap_mean_ci(vals)
    if np.isnan(mean):
        return "—"
    return f"{mean*100:.1f} [{lo*100:.1f},{hi*100:.1f}]"


# ── main ────────────────────────────────────────────────────────────────────

def main():
    print("[Table 3] Loading MuSLR depth map...", flush=True)
    id2depth, idx2depth = load_depth_maps()

    print("[Table 3] Loading predictions...", flush=True)
    data = {}
    for key, label in METHODS:
        if key == "ground_v2_improved":
            data[key] = load_improved(id2depth, idx2depth)
        else:
            data[key] = load_baseline(key, id2depth)
    data["ground_v2_multistage"] = load_multistage(id2depth, idx2depth)

    cols = [b for b, _ in BINS] + ["Overall"]
    all_methods = METHODS + [("ground_v2_multistage", "GROUND-v2-MS")]

    # find best per column (among all methods)
    best_val = {}
    for col in cols:
        best = max(
            (np.mean(data[k][col]) if data[k][col] else 0)
            for k, _ in all_methods
        )
        best_val[col] = best

    # ── Markdown ──────────────────────────────────────────────────────────
    hdr_cols = ["Depth 2–3", "Depth 4–5", "Depth 6–7", "Depth 8–9", "Overall"]
    lines = [
        "## Table 3 — MuSLR Accuracy Stratified by Reasoning Depth\n",
        "_Accuracy (%) on MuSLR, pooled over 3 seeds (13/42/100), 95% CI from 10,000-sample bootstrap._",
        "_Depth = number of reasoning inference steps required._\n",
        "| Method | " + " | ".join(hdr_cols) + " |",
        "|:---|" + ":---:|" * len(hdr_cols),
    ]
    for key, label in all_methods:
        cells = [label]
        row = data[key]
        for col in cols:
            vals = row[col]
            if not vals:
                cells.append("—")
                continue
            mean = np.mean(vals)
            is_best = abs(mean - best_val[col]) < 0.0005
            s = fmt(vals, bold=is_best)
            cells.append(s)
        lines.append("| " + " | ".join(cells) + " |")

    # gap table: GROUND-v2-Impr vs backbone (Qwen2.5-VL)
    lines += [
        "\n### GROUND-v2-Impr. vs Qwen2.5-VL backbone — gap by depth\n",
        "| Depth | GROUND-v2-Impr. | Qwen2.5-VL | Gap |",
        "|:---|:---:|:---:|:---:|",
    ]
    for col in cols:
        gv = np.mean(data["ground_v2_improved"][col]) * 100 if data["ground_v2_improved"][col] else float("nan")
        bb = np.mean(data["qwen2_5_vl"][col]) * 100 if data["qwen2_5_vl"][col] else float("nan")
        gap = gv - bb
        sign = "+" if gap >= 0 else ""
        lines.append(f"| {col} | {gv:.1f} | {bb:.1f} | **{sign}{gap:.1f}** |")

    md = "\n".join(lines)
    out_md = OUTDIR / "table3_final.md"
    out_md.write_text(md)
    print(md)

    # ── CSV ───────────────────────────────────────────────────────────────
    import csv, io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Method"] + hdr_cols)
    for key, label in all_methods:
        row = data[key]
        cells = [label]
        for col in cols:
            vals = row[col]
            cells.append(f"{np.mean(vals)*100:.2f}" if vals else "")
        w.writerow(cells)
    (OUTDIR / "table3_final.csv").write_text(buf.getvalue())

    # ── LaTeX ─────────────────────────────────────────────────────────────
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{MuSLR accuracy (\%) stratified by reasoning depth. Results pooled over 3 seeds;"
        r" 95\% CI via 10{,}000-sample bootstrap. \textbf{Bold} = best per depth.}",
        r"\label{tab:table3_depth}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
        "Method & " + " & ".join(hdr_cols) + r" \\",
        r"\midrule",
    ]
    for key, label in all_methods:
        if key == "ground_v2_improved":
            tex.append(r"\midrule")
        row = data[key]
        cells = [label.replace("&", r"\&")]
        for col in cols:
            vals = row[col]
            if not vals:
                cells.append("—")
                continue
            mean = np.mean(vals)
            is_best = abs(mean - best_val[col]) < 0.0005
            s = f"{mean*100:.1f}"
            cells.append(r"\textbf{" + s + "}" if is_best else s)
        tex.append(" & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUTDIR / "table3_final.tex").write_text("\n".join(tex))

    print(f"\n[Table 3] Written: {out_md}, table3_final.csv, table3_final.tex")


if __name__ == "__main__":
    main()
