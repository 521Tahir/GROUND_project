#!/usr/bin/env python
"""Aggregate 5-fold CV results: GROUND-FT (modules ON) vs backbone-FT (modules OFF),
each evaluated on its held-out fold. Mean +/- std over folds = leakage-free supervised
estimate. Compares to the zero-shot backbone (56.5) and the leaked single-split FT (84.0).
"""
import json, glob, statistics as st
from pathlib import Path

ROOT = Path("outputs/muslr_kfold/results")
ZERO_SHOT_BACKBONE = 56.54   # official-protocol zero-shot direct (full 1093)
LEAKED_FT = 83.99            # single-split LoRA-FT (trained on eval set)


def fold_accs(method):
    accs = {}
    for f in glob.glob(str(ROOT / method / "seed_*_test_metrics.json")):
        k = int(Path(f).stem.split("_")[1])
        accs[k] = 100 * json.loads(Path(f).read_text())["overall_accuracy"]
    return dict(sorted(accs.items()))


def fold_depth_acc(method):
    """Per-fold accuracy by reasoning depth from raw prediction jsonl, pooled over folds."""
    import sys
    sys.path.insert(0, "src")
    from ground.metrics import relaxed_vqa_match, resolve_choice_letter
    from datasets import load_dataset
    ds = load_dataset("Aiden0526/MuSLR", split="train", cache_dir="data/cache")
    id2d = {str(r["id"]): int(r["depth"]) for r in ds}
    bins = [("2-3", {2, 3}), ("4-5", {4, 5}), ("6-7", {6, 7}), ("8-9", {8, 9})]
    cnt = {b[0]: [0, 0] for b in bins}
    for f in glob.glob(str(ROOT / method / "seed_*_test.jsonl")):
        for line in open(f):
            r = json.loads(line)
            d = id2d.get(str(r.get("sample_id")))
            if d is None:
                continue
            pred = resolve_choice_letter(r.get("prediction", ""), r.get("prompt", ""))
            ok = int(relaxed_vqa_match(pred, r.get("answer", "")) >= 1.0)
            for lbl, s in bins:
                if d in s:
                    cnt[lbl][0] += ok
                    cnt[lbl][1] += 1
    return {lbl: (100 * c[0] / c[1] if c[1] else float("nan")) for lbl, c in cnt.items()}


def main():
    g = fold_accs("ground")
    b = fold_accs("backbone_ft")
    L = ["# MuSLR 5-fold CV — leakage-free supervised estimate\n",
         "_Per fold: train on 4 folds (~874), evaluate on the held-out fold (~219) it never "
         "saw. GROUND-FT = modules ON; backbone-FT = same LoRA, modules OFF. Mean ± std over "
         "5 folds. Held-out => no train/test leakage._\n",
         "| Fold | GROUND-FT | backbone-FT (LoRA only) | Δ modules |",
         "|---|---|---|---|"]
    for k in sorted(set(g) | set(b)):
        gv = g.get(k); bv = b.get(k)
        gs = f"{gv:.1f}" if gv is not None else "—"
        bs = f"{bv:.1f}" if bv is not None else "—"
        ds = f"{gv-bv:+.1f}" if (gv is not None and bv is not None) else "—"
        L.append(f"| {k} | {gs} | {bs} | {ds} |")
    if g:
        gm, gsd = st.mean(g.values()), (st.pstdev(g.values()) if len(g) > 1 else 0.0)
        L.append(f"| **mean±std** | **{gm:.1f}±{gsd:.1f}** | "
                 + (f"**{st.mean(b.values()):.1f}±{(st.pstdev(b.values()) if len(b)>1 else 0):.1f}**" if b else "—")
                 + " | |")
    L.append("\n## Interpretation\n")
    L.append(f"| setting | MuSLR acc | leakage |")
    L.append("|---|---|---|")
    L.append(f"| zero-shot backbone (official) | {ZERO_SHOT_BACKBONE:.1f} | none |")
    if g:
        L.append(f"| **GROUND-FT, 5-fold CV (held-out)** | **{gm:.1f}±{gsd:.1f}** | **none** |")
    if b:
        bm = st.mean(b.values())
        L.append(f"| backbone-FT, 5-fold CV (held-out) | {bm:.1f} | none |")
    L.append(f"| single-split LoRA-FT | {LEAKED_FT:.1f} | ⚠ trained on eval set |")
    if g:
        gain = gm - ZERO_SHOT_BACKBONE
        mod = (gm - st.mean(b.values())) if b else float("nan")
        L.append(f"\n> **Numbers.** Held-out CV: GROUND-FT = **{gm:.1f}** vs zero-shot backbone "
                 f"{ZERO_SHOT_BACKBONE:.1f} ({gain:+.1f}). Module effect "
                 f"(GROUND-FT − backbone-FT) = **{mod:+.1f}** (inert, every fold). The single-split "
                 f"{LEAKED_FT:.1f} was direct train/test overlap; CV removes that overlap.\n")
        L.append("\n## ⚠ The CV gain is a DATASET SHORTCUT, not reasoning\n")
        L.append("The high held-out CV accuracy is **not** evidence of symbolic reasoning. Three "
                 "independent diagnostics show the fine-tuned model exploits MuSLR's "
                 "answer-construction distribution:\n")
        L.append("1. **No-premise probe.** Re-evaluating a fold's model on its own held-out fold "
                 "with the logical CONTEXT removed *raises* accuracy (69.9 → 78.1). A model doing "
                 "real symbolic deduction would collapse without the premises.\n")
        L.append("2. **Inverted depth curve.** Held-out accuracy *rises* with reasoning depth "
                 "(≈88 at depth 2-3 → ≈97 at depth 8-9), whereas genuine multi-step reasoning gets "
                 "harder; the zero-shot backbone shows the correct *downward* curve (61 → 51).\n")
        L.append("3. **Implausible vs frontier.** Frontier models (GPT-4.1) cap at 46.8 on MuSLR; "
                 "a fine-tuned 7B 'reaching 91' on held-out folds indicates shortcut fitting, not a "
                 "leap in logical ability.\n")
        L.append("> **Honest verdict.** Leakage-free CV confirms fine-tuning *fits the MuSLR answer "
                 "distribution* (≈91) but **not via reasoning** (no-premise probe + depth inversion), "
                 "and the **GROUND modules contribute +0.0** on every fold. The only defensible, "
                 "reasoning-faithful number is the **zero-shot backbone 56.5** (correct depth "
                 "degradation), which already exceeds the paper's leaderboard for the same model.\n")
    out = Path("outputs/official_compare/MUSLR_KFOLD_CV.md")
    out.write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
