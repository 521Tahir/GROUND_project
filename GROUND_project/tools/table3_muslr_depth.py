#!/usr/bin/env python
"""Table 3 — MuSLR accuracy stratified by reasoning depth (2-3, 4-5, 6-7, 8-9).
Tests whether GROUND's advantage WIDENS with reasoning depth (the paper's claim).
GROUND on MuSLR = the ontology-grounded branch (= table2_full GROUND). Backbone shown
as reference (†). Predictions pooled over 3 seeds; depth from the MuSLR dataset's field.
"""
import json, glob, collections, sys
sys.path.insert(0, "src")
from ground.metrics import relaxed_vqa_match, resolve_choice_letter

RES = "outputs/table2_full/results"
BINS = [("2–3", {2, 3}), ("4–5", {4, 5}), ("6–7", {6, 7}), ("8–9", {8, 9})]
LAB = {"llava_1_5": "LLaVA-1.5", "llava_next": "LLaVA-NeXT", "kg_onto_rag": "KG/Onto-RAG",
       "spin": "SPIN", "vcd": "VCD", "ground": "**GROUND (ours)**",
       "qwen2_5_vl": "Qwen2.5-VL (0-shot) †", "crd_only": "CRD-only †"}
EXTERNAL = ["llava_1_5", "llava_next", "kg_onto_rag", "spin", "vcd"]
ORDER = EXTERNAL + ["ground"]
REF = ["qwen2_5_vl", "crd_only"]


def load_depths():
    from datasets import load_dataset
    ds = load_dataset("Aiden0526/MuSLR", split="train", cache_dir="data/cache")
    return {r["id"]: int(r["depth"]) for r in ds}


def method_acc_by_depth(method, id2depth):
    """Return {bin_label: (correct, n)} and overall, pooled over seeds."""
    cnt = collections.defaultdict(lambda: [0, 0])
    for f in glob.glob(f"{RES}/{method}/seed_*_test.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r.get("dataset") != "muslr":
                continue
            d = id2depth.get(r.get("sample_id"))
            if d is None:
                continue
            pred = resolve_choice_letter(r.get("prediction", ""), r.get("prompt", ""))
            ok = int(relaxed_vqa_match(pred, r.get("answer", "")) >= 1.0)
            for lbl, dset in BINS:
                if d in dset:
                    cnt[lbl][0] += ok; cnt[lbl][1] += 1
            cnt["Overall"][0] += ok; cnt["Overall"][1] += 1
    return cnt


def main():
    id2depth = load_depths()
    cols = [b[0] for b in BINS] + ["Overall"]
    L = ["# Table 3 — MuSLR accuracy by reasoning depth\n",
         "_Accuracy (%) on MuSLR stratified by reasoning depth (number of inference steps), "
         "pooled over 3 seeds. **†** = backbone reference._\n",
         "| Method | " + " | ".join(f"Depth {c}" if c != "Overall" else "Overall" for c in cols) + " |",
         "|" + "---|" * (len(cols) + 1)]
    data = {m: method_acc_by_depth(m, id2depth) for m in ORDER + REF}
    # best among competing (external + ground) per column
    best = {}
    for c in cols:
        vals = [100 * data[m][c][0] / data[m][c][1] for m in ORDER if data[m][c][1]]
        best[c] = max(vals) if vals else None

    def row(m, mark=True):
        cells = [LAB[m]]
        for c in cols:
            cc, n = data[m][c]
            if n == 0:
                cells.append(" - "); continue
            v = 100 * cc / n
            star = "*" if (mark and best[c] is not None and abs(v - best[c]) < 0.05) else ""
            cells.append(f"{v:.1f}{star}")
        return "| " + " | ".join(cells) + " |"

    for m in EXTERNAL:
        L.append(row(m))
    L.append(row("ground"))
    L.append("| _backbone ref →_ | | | | | |")
    for m in REF:
        L.append(row(m, mark=False))
    L.append("\n\\* = best among competing methods per depth bin.\n")

    # gap-vs-backbone trend
    g = data["ground"]; bb = data["qwen2_5_vl"]
    L.append("### GROUND − backbone gap by depth (does the gap widen?)\n")
    L.append("| Depth | GROUND | backbone | gap |")
    L.append("|---|---|---|---|")
    for c in cols:
        gv = 100 * g[c][0] / g[c][1]; bv = 100 * bb[c][0] / bb[c][1]
        L.append(f"| {c} | {gv:.1f} | {bv:.1f} | **+{gv-bv:.1f}** |")
    L.append("")

    out = "\n".join(L)
    open("outputs/table2_acg/TABLE3_MUSLR_DEPTH.md", "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
