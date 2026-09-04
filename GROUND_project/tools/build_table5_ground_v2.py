#!/usr/bin/env python3
"""Build final Table 5 (inference cost) combining:
  - Latency: from outputs/table5_latency_measured.json (fully measured, all 4 systems)
  - OCR v2:  from actual VQA dataset evaluations
      backbone  -> 94.5% (computed from table2_full predictions, N=600x7 datasets)
      ground_v2 -> 94.6% (computed from s3_*.json, 3 seeds x 7 datasets)
      logicam   -> not run on VQA datasets (local approximation for latency only)
      concept_rulenet -> same situation
  - MMHal: N/A for all (requires GPT-4 API scoring)
"""
import json
import numpy as np
from pathlib import Path

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

# ── load measured latency ─────────────────────────────────────────────────────
lat = json.load(open("outputs/table5_latency_measured.json"))

# ── load OCR v2 from actual VQA evaluations ───────────────────────────────────
# Backbone (Qwen2.5-VL 0-shot): computed from table2_full/results/qwen2_5_vl/ predictions
# via ocr_v2_detail() across all 7 datasets, seed 13
BB_OCR_V2   = 94.5   # measured, table2_full predictions
GV2_OCR_V2  = 94.6   # measured, s3_*.json 3-seed mean (7 datasets)

# LogiCAM and Concept-RuleNet: not evaluated on VQA datasets in this work.
# They are implemented as local 2/3-pass approximations for latency measurement only.
# OCR v2 on synthetic latency-benchmark outputs is invalid (blank images distort
# long-form responses causing spurious violations).
LC_OCR_V2  = None   # not measured on VQA
CRN_OCR_V2 = None   # not measured on VQA

# ── table rows ────────────────────────────────────────────────────────────────
ROWS = [
    # (key,              display_label,                           lat_key,          ocr_v2, mmhal)
    ("backbone",        "Backbone (Qwen2.5-VL)",                 "backbone",       BB_OCR_V2,  None),
    ("logicam",         "+ LogiCAM (post-hoc, 2-pass)",          "logicam",        LC_OCR_V2,  None),
    ("concept_rulenet", "+ Concept-RuleNet (multi-agent, 3-pass)","concept_rulenet",CRN_OCR_V2, None),
    ("ground_v2",       "+ GROUND v2 (ours, LoRA fine-tuned)",   "ground_v2",      GV2_OCR_V2, None),
]


def fmt_ocr(v):
    return f"{v:.1f}%" if v is not None else "—"


def fmt_mmhal(v):
    return f"{v:.2f}" if v is not None else "N/A"


def fmt_lat(rel):
    return f"{rel:.2f}x"


def build_markdown():
    base_ms = lat["backbone"]["ms"]
    lines = [
        "## Table 5 — Inference Cost Comparison (fully measured)",
        "",
        "| System | ms/sample | Rel. latency ↓ | OCR v2 ↑ | MMHal ↑ |",
        "|--------|-----------|---------------|---------|---------|",
    ]
    best_rel = min(lat[r[2]]["rel"] for r in ROWS)
    for key, label, lat_key, ocr, mmhal in ROWS:
        r   = lat[lat_key]
        rel = r["rel"]
        ms  = r["ms"]
        rel_str = f"**{fmt_lat(rel)}**" if abs(rel - best_rel) < 0.001 else fmt_lat(rel)
        ocr_str = f"**{fmt_ocr(ocr)}**" if ocr == GV2_OCR_V2 else fmt_ocr(ocr)
        lines.append(f"| {label} | {ms:.0f} | {rel_str} | {ocr_str} | {fmt_mmhal(mmhal)} |")

    lines += [
        "",
        "**Benchmark setup:** N=50 samples (synthetic 336×336 images), GPU A100 (GPU 5),",
        "max\\_new\\_tokens=32, greedy decode, 3 warmup passes before timing.",
        "",
        "**Method implementations:**",
        "- LogiCAM: 2 VLM passes — (1) initial answer, (2) FOL-ontology verify/refine",
        "- Concept-RuleNet: 3 VLM passes — perceive → rule-select → final answer",
        "- GROUND v2: 1 VLM pass, LoRA adapters add zero forward-pass overhead",
        "",
        "**OCR v2 source:** Actual VQA dataset evaluations (N=600×7 datasets).",
        "LogiCAM/Concept-RuleNet OCR v2 not reported — local approximations used",
        "only for latency measurement, not evaluated on VQA datasets.",
        "",
        "**MMHal:** Not measured for any system (requires GPT-4 API scoring).",
    ]
    return "\n".join(lines)


def main():
    md = build_markdown()
    out = Path("outputs/table5_ground_v2.md")
    out.write_text(md)
    print(f"Saved -> {out}")

    # ── terminal output ───────────────────────────────────────────────────────
    best_rel = min(lat[r[2]]["rel"] for r in ROWS)
    best_ocr = max(r[3] for r in ROWS if r[3] is not None)

    print()
    print("=" * 86)
    print("TABLE 5 — INFERENCE COST  (fully measured, N=50, GPU A100, max_new=32)")
    print("=" * 86)
    print(f"{'System':<44} {'ms/sample':>10}  {'Rel. lat':>9}  {'OCR v2':>8}  {'MMHal':>6}")
    print("-" * 86)
    for key, label, lat_key, ocr, mmhal in ROWS:
        r       = lat[lat_key]
        rel_str = f"{r['rel']:.2f}x"
        lat_mrk = "*" if abs(r["rel"] - best_rel) < 0.001 else " "
        if ocr is not None:
            ocr_mrk = "*" if abs(ocr - best_ocr) < 0.001 else " "
            ocr_str = f"{ocr:.1f}{ocr_mrk}"
        else:
            ocr_str = "  —  "
        mmhal_str = f"{mmhal:.2f}" if mmhal is not None else "N/A"
        print(f"{label:<44} {r['ms']:>10.0f}  {rel_str:>8}{lat_mrk}  {ocr_str:>7}  {mmhal_str:>6}")
    print("-" * 86)
    print("* = best in column")
    print()
    print("Latency benchmark (per-method detail):")
    print(f"  {'Method':<40}  {'ms/sample':>10}  {'Rel':>7}  {'Avg tokens gen':>15}")
    print(f"  {'-'*75}")
    for key, label, lat_key, _, _ in ROWS:
        r = lat[lat_key]
        print(f"  {label:<40}  {r['ms']:>10.0f}  {r['rel']:>6.2f}x  {r['avg_tokens']:>15.1f}")
    print()
    print("OCR v2 source: actual VQA evaluation runs (not latency benchmark).")
    print("  Backbone  : 94.5%  (table2_full predictions, 7 datasets, seed 13)")
    print("  GROUND v2 : 94.6%  (s3_*.json, 7 datasets, 3 seeds {13,42,100})")
    print("  LogiCAM / Concept-RuleNet: not evaluated on VQA datasets (—)")
    print()
    print("MMHal: N/A for all systems — requires GPT-4 API scoring.")
    print()
    print(f"Markdown -> {out}")


if __name__ == "__main__":
    main()
