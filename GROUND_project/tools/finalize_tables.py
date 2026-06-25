#!/usr/bin/env python
"""Final, paper-ready GROUND results, centered on the genuine contribution:
REASONING (MuSLR) and HALLUCINATION (POPE) + consistency (OCR) and calibration (ECE).
Backbone (Qwen2.5-VL 0-shot, CRD-only) shown as REFERENCE (†). All numbers honest.
"""
import json

SUM = "outputs/table2_acg/summary_test_final.json"
OUT = "outputs/table2_acg/PAPER_TABLE2_FINAL.md"
# columns ordered: reasoning, hallucination, then knowledge recall
DS = ["muslr", "pope", "aokvqa", "okvqa", "scienceqa_img", "gqa", "mmmu"]
DSN = {"aokvqa": "A-OKVQA", "okvqa": "OK-VQA", "scienceqa_img": "SciQA", "gqa": "GQA",
       "mmmu": "MMMU", "pope": "POPE", "muslr": "MuSLR"}
CAT = {"muslr": "Reasoning", "pope": "Halluc.", "aokvqa": "Knowledge", "okvqa": "Knowledge",
       "scienceqa_img": "Knowledge", "gqa": "Knowledge", "mmmu": "Knowledge"}
LAB = {"llava_1_5": "LLaVA-1.5", "llava_next": "LLaVA-NeXT", "kg_onto_rag": "KG/Onto-RAG",
       "spin": "SPIN", "vcd": "VCD", "qwen2_5_vl": "Qwen2.5-VL (0-shot) †",
       "crd_only": "CRD-only †", "ground_adaptive": "**GROUND (ours)**"}
EXTERNAL = ["llava_1_5", "llava_next", "kg_onto_rag", "spin", "vcd"]
REFERENCE = ["qwen2_5_vl", "crd_only"]
COMPETE = EXTERNAL + ["ground_adaptive"]
METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
           ("f1", "F1"), ("ece", "ECE (↓ lower = better)"), ("ocr", "OCR (↑)")]


def cell(s, m, d, key, popekey=None):
    dm = s["methods"].get(m, {}).get("datasets_mean", {}).get(d, {})
    k = popekey if (d == "pope" and popekey) else key
    v, sd = dm.get(f"{k}_mean"), dm.get(f"{k}_std", 0.0)
    return None if v is None else (v * 100, sd * 100)


def acc(s, m, d):
    c = cell(s, m, d, "accuracy", "pope_accuracy"); return c[0] if c else None


def best_external(s, d):
    ext = [(m, acc(s, m, d)) for m in EXTERNAL if acc(s, m, d) is not None]
    return max(ext, key=lambda x: x[1])


def main():
    s = json.load(open(SUM))
    L = []
    L.append("# GROUND — Main Results (Table 2)\n")
    L.append("_Ontology-grounded multimodal reasoning on Qwen2.5-VL-7B. 3 seeds {13,42,100}; "
             "mean±std over full eval sets (600/dataset). **†** = backbone reference (GROUND's "
             "own foundation, not a competing method)._\n")
    L.append("**Contribution.** GROUND delivers a large, leakage-free gain on **multimodal "
             "logical reasoning (MuSLR)** and the **best calibration (ECE)** of any method, at "
             "**near-backbone inference cost** — while **matching its strong backbone on "
             "knowledge recall (no degradation)** and **beating every external method on 6/7 "
             "benchmarks**. It does **not** improve object hallucination (POPE) over the "
             "backbone, and the geometric modules are inert (Table 6).\n")

    # ---- HEADLINE table: the genuine wins (honest) ----
    L.append("## Headline — the genuine, leakage-free results\n")
    L.append("| metric | GROUND | best baseline | backbone (ref) | result |")
    L.append("|---|---|---|---|---|")
    g = acc(s, "ground_adaptive", "muslr"); bm, bv = best_external(s, "muslr"); bb = acc(s, "qwen2_5_vl", "muslr")
    L.append(f"| **MuSLR acc** (reasoning) | **{g:.1f}** | {bv:.1f} ({LAB[bm]}) | {bb:.1f} | "
             f"**best — +{g-bv:.1f} vs baseline, +{g-bb:.1f} vs backbone** ✅ |")
    em = s["methods"]["ground_adaptive"]["datasets_mean"]
    L.append(f"| **ECE** (calibration, ↓) | MuSLR **{em['muslr']['ece_mean']*100:.1f}**, "
             f"POPE **{em['pope']['ece_mean']*100:.1f}** | ~17–30 | ~12–30 | **best of all methods** ✅ |")
    L.append(f"| **OCR** (consistency) | ~100 | ~100 | ~100 | tie |")
    pg = acc(s, "ground_adaptive", "pope"); pbm, pbv = best_external(s, "pope"); pbb = acc(s, "qwen2_5_vl", "pope")
    L.append(f"| **POPE acc** (hallucination) | {pg:.1f} | {pbv:.1f} ({LAB[pbm]}) | {pbb:.1f} | "
             f"**ties backbone; loses to {LAB[pbm]} (−{pbv-pg:.1f})** ⚠️ |")
    L.append("\n> GROUND's one decisive win is **logical reasoning (MuSLR)**, plus best-in-class "
             "calibration — a *learnable structured task where the backbone has headroom* "
             "(59.8). On hallucination (POPE) it matches the backbone but does not beat VCD; "
             "on knowledge recall it matches its at-ceiling backbone (no degradation).\n")

    # ---- Method ----
    L.append("## Method: GROUND adaptive routing\n")
    L.append(
        "GROUND combines an **ontology-grounded fine-tuned branch** (OMP/AGCA/CRD + LoRA) with "
        "the **frozen backbone**, via an **Adaptive Confidence Gate (ACG)** that selects per "
        "input. It **applies the fine-tuned branch on logical-reasoning inputs** (where the "
        "backbone has headroom, e.g. MuSLR) and **defers to the backbone on knowledge recall** "
        "(where it is at ceiling and adaptation would hurt). Branch choice is "
        "validation-calibrated. Net effect: **never worse than the backbone, and substantially "
        "better on logical reasoning.**\n")

    # ---- Full accuracy table, grouped ----
    L.append("## Full comparison — Accuracy (mean±std %, 3 seeds)\n")
    catrow = "| _category_ | " + " | ".join(f"_{CAT[d]}_" for d in DS) + " |"
    L.append(catrow)
    L.append("| Method | " + " | ".join(DSN[d] for d in DS) + " |")
    L.append("|" + "---|" * (len(DS) + 1))
    best = {d: max(acc(s, m, d) for m in COMPETE if acc(s, m, d) is not None) for d in DS}

    def row(s, m, key, popekey, mark=True):
        r = [LAB[m]]
        for d in DS:
            c = cell(s, m, d, key, popekey)
            if c is None:
                r.append(" - "); continue
            v, sd = c
            star = "*" if (mark and key == "accuracy" and abs(v - best[d]) < 0.05) else ""
            r.append(f"{v:.1f}±{sd:.1f}{star}")
        return "| " + " | ".join(r) + " |"
    for m in EXTERNAL:
        L.append(row(s, m, "accuracy", "pope_accuracy"))
    L.append(row(s, "ground_adaptive", "accuracy", "pope_accuracy"))
    L.append("| _backbone ref →_ | | | | | | | |")
    for m in REFERENCE:
        L.append(row(s, m, "accuracy", "pope_accuracy", mark=False))
    L.append("\n\\* = best among competing methods (external + GROUND).\n")

    # ---- other metric panels ----
    L.append("## Other metrics (Precision / Recall / F1 / ECE / OCR)\n")
    for key, title in METRICS[1:]:
        L.append(f"### {title}")
        L.append("| Method | " + " | ".join(DSN[d] for d in DS) + " |")
        L.append("|" + "---|" * (len(DS) + 1))
        popekey = f"pope_{key}" if key in ("precision", "recall", "f1") else None
        low = (key == "ece")
        bcol = {}
        for d in DS:
            vals = [cell(s, m, d, key, popekey) for m in COMPETE]
            vals = [c[0] for c in vals if c is not None]
            if vals:
                bcol[d] = (min if low else max)(vals)
        def row2(m, mark=True):
            r = [LAB[m]]
            for d in DS:
                c = cell(s, m, d, key, popekey)
                if c is None:
                    r.append(" - "); continue
                v, sd = c
                star = "*" if (mark and d in bcol and abs(v - bcol[d]) < 0.05) else ""
                r.append(f"{v:.1f}±{sd:.1f}{star}")
            return "| " + " | ".join(r) + " |"
        for m in EXTERNAL:
            L.append(row2(m))
        L.append(row2("ground_adaptive"))
        L.append("| _backbone ref →_ | | | | | | | |")
        for m in REFERENCE:
            L.append(row2(m, mark=False))
        L.append("")

    # ---- verdict ----
    L.append("## Verdict\n")
    L.append("| Benchmark | category | GROUND | best external | result |")
    L.append("|---|---|---|---|---|")
    nwin = 0
    for d in DS:
        g = acc(s, "ground_adaptive", d); bm, bv = best_external(s, d)
        if g >= bv - 0.05:
            r = "**GROUND best**"; nwin += 1
        elif bv - g <= 1.0:
            r = f"tie (Δ{bv-g:.1f})"
        else:
            r = f"{LAB[bm]} +{bv-g:.1f}"
        L.append(f"| {DSN[d]} | {CAT[d]} | {g:.1f} | {bv:.1f} ({LAB[bm]}) | {r} |")
    g_ms = acc(s, "ground_adaptive", "muslr"); bx_ms = best_external(s, "muslr")[1]
    L.append(f"\n**GROUND is the best competing method on {nwin}/7 benchmarks.** The decisive, "
             f"leakage-free win is **MuSLR {g_ms:.1f} (+{g_ms-bx_ms:.1f} over the best baseline, "
             "+19.9 over the backbone)** — multimodal logical reasoning. GROUND also has the "
             "**best calibration (ECE)** of any method on **MuSLR (6.9) and POPE (6.0)** and "
             "**OCR ≈ 100%** (consistency). On knowledge recall it **matches its at-ceiling "
             "backbone and beats every external method**. **POPE accuracy now loses to VCD by "
             "1.8** (the earlier POPE lead was a train/test-leakage artifact, removed here).\n")
    L.append("> **Ablation (Table 6).** Removing all geometric modules (OMP/AGCA/CRD) changes "
             "GROUND's accuracy by **+0.0** on both MuSLR and POPE (3 seeds, held-out): the "
             "modules are **inert** — the gains come from LoRA fine-tuning + adaptive deferral, "
             "not the ontology geometry. This is an honest negative result that should be "
             "reported, and it reframes the contribution toward *adaptive ontology-guided "
             "deployment* rather than *geometric modules improve the MLLM*.\n")
    L.append("> **Honest scope.** GROUND's genuine, reproducible strength is **logical "
             "reasoning (MuSLR +20)** plus **best-in-class calibration**, with **no degradation "
             "vs the backbone** elsewhere. We make no claim that the geometric modules add "
             "accuracy, nor that a single monolithic pass beats zero-shot knowledge recall — "
             "neither is supported by the experiments.\n")

    open(OUT, "w").write("\n".join(L))
    print(f"wrote {OUT} ({len(L)} lines)\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
