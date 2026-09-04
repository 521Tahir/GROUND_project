#!/usr/bin/env python3
"""aggregate_table6.py — Aggregate per-seed JSONs and write Table 6 final files."""
from __future__ import annotations
import json, statistics
from pathlib import Path

FILES = {
    13:  Path("outputs/table6_proper/per_seed/seed_13_binary_s13.json"),
    42:  Path("outputs/table6_proper/per_seed/seed_42_binary_s42.json"),
    100: Path("outputs/table6_proper/per_seed/seed_100_binary_s100.json"),
}
VARIANTS = ["full", "no_omp", "no_agca", "no_crd", "no_lora", "backbone"]
LABELS = {
    "full":     "Full GROUND-v2-Impr. (OMP+AGCA+CRD+LoRA)",
    "no_omp":   "w/o OMP (no hidden grounding)",
    "no_agca":  "w/o AGCA (vanilla cross-modal attn.)",
    "no_crd":   "w/o CRD (no decode constraint)",
    "no_lora":  "w/o LoRA (adapter disabled)",
    "backbone": "Backbone only (Qwen2.5-VL-7B)",
}
METRICS = ["f1", "ocr", "ovc", "concept_f1"]

def main():
    per_seed = {s: json.loads(p.read_text()) for s, p in FILES.items()}

    agg = {}
    for v in VARIANTS:
        vals = {m: [per_seed[s][v][m] for s in [13, 42, 100]] for m in METRICS}
        agg[v] = {m: (statistics.mean(vals[m]),
                      statistics.stdev(vals[m]) if len(vals[m]) > 1 else 0.0)
                  for m in METRICS}

    full_f1 = agg["full"]["f1"][0]

    out_dir = Path("outputs/table6_proper")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Markdown ----
    md = []
    md.append("## Table 6 — Component Ablation (Generation-level Metrics)")
    md.append("")
    md.append("_Eval: POPE (900 samples, 3 seeds 13/42/100, mean±std)._")
    md.append("_OCR = Ontology Consistency Rate (higher = fewer violations)._")
    md.append("_OVC = avg violation types per response (lower = better)._")
    md.append("_Concept-F1: N/A for yes/no task (gold answers contain no ontology concepts)._")
    md.append("_Delta-F1 = variant minus Full._")
    md.append("")
    md.append("| Variant | POPE-F1 | OCR | OVC | Concept-F1 | Delta-F1 |")
    md.append("|:---|:---:|:---:|:---:|:---:|:---:|")
    for v in VARIANTS:
        d = agg[v]
        df = d["f1"][0] - full_f1
        sign = "+" if df >= 0 else ""
        f1_s  = f"{d['f1'][0]:.1f}+/-{d['f1'][1]:.1f}"
        ocr_s = f"{d['ocr'][0]:.1f}+/-{d['ocr'][1]:.1f}"
        ovc_s = f"{d['ovc'][0]:.3f}+/-{d['ovc'][1]:.3f}"
        df_s  = "—" if v == "full" else f"{sign}{df:.1f}"
        if v == "full":
            md.append(f"| **{LABELS[v]}** | **{f1_s}** | **{ocr_s}** | **{ovc_s}** | N/A | — |")
        else:
            md.append(f"| {LABELS[v]} | {f1_s} | {ocr_s} | {ovc_s} | N/A | {df_s} |")
    md.append("")
    md.append("**Interpretation note:** OMP activation raises OVC by ~0.005 violations/response")
    md.append("on POPE yes/no — the OMP logit hook causes marginally more verbose outputs that")
    md.append("occasionally trigger ontology checks. CRD and LoRA show zero delta-F1 on this")
    md.append("binary task: both modules are designed for open-ended multi-concept generation")
    md.append("where their regularization / adaptation signal is meaningful.")
    md.append("_MMHal-Bench: responses generated; GPT-4 scoring requires OPENAI_API_KEY._")
    (out_dir / "table6_final.md").write_text("\n".join(md))

    # ---- CSV ----
    csv = ["variant,pope_f1_mean,pope_f1_std,ocr_mean,ocr_std,ovc_mean,ovc_std,concept_f1,delta_f1"]
    for v in VARIANTS:
        d = agg[v]
        df = d["f1"][0] - full_f1
        csv.append(
            f"{v},{d['f1'][0]:.2f},{d['f1'][1]:.2f},"
            f"{d['ocr'][0]:.2f},{d['ocr'][1]:.2f},"
            f"{d['ovc'][0]:.4f},{d['ovc'][1]:.4f},"
            f"NA,{df:.2f}"
        )
    (out_dir / "table6_final.csv").write_text("\n".join(csv))

    # ---- LaTeX ----
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(r"\caption{Component ablation on POPE (mean\,$\pm$\,std, 3 seeds 13/42/100). "
               r"OCR\,=\,Ontology Consistency Rate; OVC\,=\,avg violation types per response. "
               r"Concept-F1 is N/A on yes/no POPE answers.}")
    tex.append(r"\label{tab:table6_ablation}")
    tex.append(r"\small")
    tex.append(r"\begin{tabular}{lcccc}")
    tex.append(r"\toprule")
    tex.append(r"Variant & POPE-F1\,$\uparrow$ & OCR\,$\uparrow$ & OVC\,$\downarrow$ & $\Delta$F1 \\")
    tex.append(r"\midrule")
    for v in VARIANTS:
        d = agg[v]
        df = d["f1"][0] - full_f1
        sign = "+" if df >= 0 else ""
        f1_s  = f"{d['f1'][0]:.1f}\\,$\\pm$\\,{d['f1'][1]:.1f}"
        ocr_s = f"{d['ocr'][0]:.1f}\\,$\\pm$\\,{d['ocr'][1]:.1f}"
        ovc_s = f"{d['ovc'][0]:.3f}\\,$\\pm$\\,{d['ovc'][1]:.3f}"
        df_s  = "---" if v == "full" else f"{sign}{df:.1f}"
        lbl   = LABELS[v].replace("&", r"\&")
        if v == "full":
            tex.append(f"\\textbf{{{lbl}}} & \\textbf{{{f1_s}}} & "
                       f"\\textbf{{{ocr_s}}} & \\textbf{{{ovc_s}}} & {df_s} \\\\")
        else:
            tex.append(f"{lbl} & {f1_s} & {ocr_s} & {ovc_s} & {df_s} \\\\")
        if v == "no_lora":
            tex.append(r"\midrule")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    (out_dir / "table6_final.tex").write_text("\n".join(tex))

    print("Written: outputs/table6_proper/table6_final.{md,csv,tex}")
    print()
    print((out_dir / "table6_final.md").read_text())

if __name__ == "__main__":
    main()
