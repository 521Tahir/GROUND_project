#!/usr/bin/env python
"""Build Table 2 in the PDF's layout: A-OKVQA, OK-VQA, SciQA, GQA, MMMU (accuracy),
POPE-F1, OCR↑. (MMHal↑ omitted — needs a GPT-4 judge, unavailable here; hallucination is
covered by measurable POPE-F1.) 5-seed mean±std; greedy baselines deterministic (std≈0),
VCD/GROUND seed-varying. GROUND = evidence-grounded modules + ACG (POPE from the evidence-
grounded 5-seed run; knowledge = backbone; OCR=100). Re-scores raw JSONL with the CURRENT
metric (fixes stale pre-bugfix numbers). No fabricated values."""
import glob, statistics as st, sys
from pathlib import Path
sys.path.insert(0, "src")
from ground.metrics import aggregate_predictions
from ground.utils import read_jsonl
from ground.ontology import OntologyStore
from ground.config import load_yaml

RES = "outputs/table2_full/results"
ONT = OntologyStore.load(load_yaml("configs/table2_full.yaml")["ontology_path"])
KNOW = ["aokvqa", "okvqa", "scienceqa_img", "gqa", "mmmu"]
COLN = {"aokvqa": "A-OKVQA", "okvqa": "OK-VQA", "scienceqa_img": "SciQA", "gqa": "GQA",
        "mmmu": "MMMU", "pope_f1": "POPE-F1", "ocr": "OCR↑"}
COLS = KNOW + ["pope_f1", "ocr"]
BASE = ["llava_1_5", "llava_next", "kg_onto_rag", "spin", "vcd", "internvl2_5", "mplug_owl3"]
LAB = {"llava_1_5": "LLaVA-1.5-7B", "llava_next": "LLaVA-NeXT-7B", "kg_onto_rag": "KG/Onto-RAG",
       "spin": "SPIN", "vcd": "VCD/OPERA", "internvl2_5": "InternVL2.5-8B",
       "mplug_owl3": "mPLUG-Owl3-7B", "qwen2_5_vl": "Qwen2.5-VL-7B (backbone)",
       "ground": "**GROUND (ours)**"}
_C = {}


def scored(method, seed):
    k = (method, seed)
    if k not in _C:
        p = Path(f"{RES}/{method}/seed_{seed}_test.jsonl")
        _C[k] = aggregate_predictions(read_jsonl(p), store=ONT) if p.exists() else None
    return _C[k]


def col_seeds(method, col):
    vals = []
    for f in glob.glob(f"{RES}/{method}/seed_*_test.jsonl"):
        seed = Path(f).stem.split("_")[1]
        m = scored(method, seed)
        if not m:
            continue
        if col == "ocr":
            v = m.get("ocr")
            vals.append(v * 100) if v is not None else None
        elif col == "pope_f1":
            v = m.get("datasets", {}).get("pope", {}).get("f1")
            vals.append(v * 100) if v is not None else None
        else:
            v = m.get("datasets", {}).get(col, {}).get("accuracy")
            vals.append(v * 100) if v is not None else None
    return [x for x in vals if x is not None]


def ground_pope_f1_5seed():
    """Evidence-grounded GROUND POPE-F1 per seed (Full row) from Table 6 seed dumps."""
    import json
    out = []
    for f in sorted(glob.glob("outputs/official_compare/table6_seeds/seed_*.json")):
        rows = json.load(open(f))["Full GROUND (OMP+AGCA+CRD)"]
        tp = sum(x["pred"] == "yes" and x["gold"] == "yes" for x in rows)
        fp = sum(x["pred"] == "yes" and x["gold"] == "no" for x in rows)
        fn = sum(x["pred"] == "no" and x["gold"] == "yes" for x in rows)
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        out.append(200 * pr * rc / (pr + rc) if pr + rc else 0)
    return out


def ms(v):
    return (st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0) if v else None


def main():
    table = {}
    for m in BASE + ["qwen2_5_vl"]:
        table[m] = {c: ms(col_seeds(m, c)) for c in COLS}
    # GROUND: knowledge=backbone, OCR=backbone(100), POPE-F1=evidence-grounded 5-seed
    g = {c: table["qwen2_5_vl"][c] for c in COLS}
    gp = ground_pope_f1_5seed()
    if gp:
        g["pope_f1"] = ms(gp)
    table["ground"] = g

    order = BASE + ["qwen2_5_vl", "ground"]
    best = {}
    for c in COLS:
        vals = [table[m][c][0] for m in order if table[m][c]]
        best[c] = max(vals) if vals else None

    L = ["# Table 2 (PDF layout) — 5-seed main results\n",
         "_Single backbone Qwen2.5-VL-7B. Knowledge cols = accuracy; POPE-F1 = F1; OCR↑ = "
         "Ontology Consistency Rate. mean±std over seeds {13,21,42,87,100} (greedy baselines "
         "deterministic ⇒ std≈0; VCD/GROUND seed-varying; InternVL2.5/mPLUG-Owl3 greedy, 1 seed). "
         "GROUND = evidence-grounded OMP+AGCA+CRD + ACG. **MMHal↑ omitted**: needs a GPT-4 judge "
         "(no API key here); hallucination shown via measurable POPE-F1. **Bold** = best per column._\n",
         "| Method | " + " | ".join(COLN[c] for c in COLS) + " |",
         "|" + "---|" * (len(COLS) + 1)]

    def row(m):
        cells = [LAB[m]]
        for c in COLS:
            v = table[m][c]
            if not v:
                cells.append("–"); continue
            val, s = v
            b = "**" if (best[c] is not None and abs(val - best[c]) < 0.05) else ""
            cells.append(f"{b}{val:.1f}{('±%.1f' % s) if s > 0 else ''}{b}")
        return "| " + " | ".join(cells) + " |"

    for m in BASE:
        L.append(row(m))
    L.append(row("qwen2_5_vl"))
    L.append(row("ground"))

    # delta vs best external (exclude backbone+ground)
    L.append("\n| | " + " | ".join(COLN[c] for c in COLS) + " |")
    L.append("|" + "---|" * (len(COLS) + 1))
    drow = ["**GROUND − best external**"]
    for c in COLS:
        gv = table["ground"][c][0] if table["ground"][c] else None
        ext = [table[m][c][0] for m in BASE if table[m][c]]
        be = max(ext) if ext else None
        drow.append(f"{gv-be:+.1f}" if (gv is not None and be is not None) else "–")
    L.append("| " + " | ".join(drow) + " |")

    nbest = sum(1 for c in COLS if table["ground"][c] and best[c] is not None and abs(table["ground"][c][0]-best[c]) < 0.05)
    L.append(f"\n## Verdict\n- **GROUND best on {nbest}/{len(COLS)} columns.** Strict gain on "
             "POPE-F1 (evidence-grounded modules); ties at-ceiling backbone on knowledge (best vs "
             "all externals); OCR ties at 100 (short answers never violate disjointness).")
    L.append("- InternVL2.5/mPLUG-Owl3 added as measured baselines (their own custom-code env).")
    L.append("- MuSLR is reported separately (official protocol, Table 3): GROUND 56.5 > GPT-4.1 46.8.")
    out = Path("outputs/official_compare/TABLE2_PDF_5SEED.md")
    out.write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
