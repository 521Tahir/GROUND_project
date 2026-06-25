#!/usr/bin/env python
"""Render Table 2 (mean±std over seeds) from outputs/.../summary.json.
Shows Accuracy, Precision, Recall, F1, ECE, OCR per dataset, plus the canonical
POPE binary F1. Usage: python tools/render_table2.py outputs/table2/summary.json
"""
import json, sys

SUMMARY = sys.argv[1] if len(sys.argv) > 1 else "outputs/table2/summary.json"
DS = ["aokvqa", "okvqa", "scienceqa_img", "gqa", "mmmu", "pope", "muslr"]
DSN = {"aokvqa": "A-OKVQA", "okvqa": "OK-VQA", "scienceqa_img": "SciQA-I",
       "gqa": "GQA", "mmmu": "MMMU", "pope": "POPE", "muslr": "MuSLR"}
METHOD_LABEL = {
    "llava_1_5": "LLaVA-1.5", "llava_next": "LLaVA-NeXT", "mr_mkg": "MR-MKG",
    "kg_onto_rag": "KG/Onto-RAG", "concept_rulenet": "Concept-RuleNet",
    "logicam": "LogiCAM", "spin": "SPIN", "vcd_opera": "VCD/OPERA",
    "internvl2_5": "InternVL2.5", "mplug_owl3": "mPLUG-Owl3",
    "qwen2_5_vl": "Qwen2.5-VL (0-shot)", "crd_only": "CRD-only†",
    "vcd": "VCD", "backbone_ft": "Qwen2.5-VL (FT)†", "ground": "GROUND (ours)",
}
ORDER = ["llava_1_5", "llava_next", "internvl2_5", "mplug_owl3", "mr_mkg",
         "kg_onto_rag", "concept_rulenet", "logicam", "spin", "vcd_opera", "vcd",
         "qwen2_5_vl", "backbone_ft", "crd_only", "ground"]


def cell(dm, key):
    m = dm.get(f"{key}_mean")
    s = dm.get(f"{key}_std", 0.0)
    if m is None:
        return "  -  "
    return f"{m*100:.1f}±{s*100:.1f}"


def render(metric, pope_key=None):
    s = json.load(open(SUMMARY))
    methods = s["methods"]
    print(f"\n### Metric: {metric.upper()}  (mean±std %, 3 seeds)")
    hdr = ["Method"] + [DSN[d] for d in DS]
    print(" | ".join(hdr))
    print("|".join(["---"] * len(hdr)))
    for name in ORDER:
        if name not in methods:
            continue
        dm = methods[name].get("datasets_mean", {})
        cells = [METHOD_LABEL.get(name, name)]
        for d in DS:
            dd = dm.get(d, {})
            key = pope_key if (d == "pope" and pope_key) else metric
            cells.append(cell(dd, key))
        print(" | ".join(cells))


if __name__ == "__main__":
    for met in ["accuracy", "precision", "recall", "f1"]:
        # for POPE, use the canonical binary metric variant
        render(met, pope_key=f"pope_{met}" if met != "accuracy" else "pope_accuracy")
    render("ece")
    render("ocr")
