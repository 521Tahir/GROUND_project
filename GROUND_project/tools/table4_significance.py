#!/usr/bin/env python
"""Table 4 — statistical significance of GROUND vs the BEST baseline, per dataset.

Paired bootstrap over per-sample correctness (pooled across the 3 seeds, paired on
identical (seed, sample_id) keys). Reports: GROUND acc, best-baseline name+acc, the
mean accuracy gap Δ, a 95% percentile CI on Δ, and a properly null-centered two-sided
bootstrap p-value. Significance flag: 95% CI excludes 0.

Offline only (reuses outputs/table2_full/results/<method>/seed_*_test.jsonl) — no GPU.
Usage: python tools/table4_significance.py [--split test] [--n 10000]
"""
import argparse, glob, json, os
import numpy as np
import sys
sys.path.insert(0, "src")
from ground.metrics import relaxed_vqa_match  # type: ignore

RESULTS = "outputs/table2_full/results"
DS = ["aokvqa", "okvqa", "scienceqa_img", "gqa", "mmmu", "pope", "muslr"]
DSN = {"aokvqa": "A-OKVQA", "okvqa": "OK-VQA", "scienceqa_img": "SciQA-I",
       "gqa": "GQA", "mmmu": "MMMU", "pope": "POPE", "muslr": "MuSLR"}
LABEL = {"llava_1_5": "LLaVA-1.5", "llava_next": "LLaVA-NeXT", "kg_onto_rag": "KG/Onto-RAG",
         "spin": "SPIN", "vcd": "VCD", "qwen2_5_vl": "Qwen2.5-VL", "crd_only": "CRD-only"}
BASELINES = ["llava_1_5", "llava_next", "kg_onto_rag", "spin", "vcd", "qwen2_5_vl", "crd_only"]


def load_correct(method, split):
    """Return {dataset: {(seed, position): correctness}} for a method.

    We pair on POSITIONAL index within (dataset, seed): eval is seed-deterministic and
    unshuffled, so row i aligns across methods (verified 600/600 prompt+answer match).
    sample_id is unreliable — scienceqa_img/gqa don't populate a unique id."""
    patt = "seed_*_test.jsonl" if split == "test" else "seed_*.jsonl"
    out = {d: {} for d in DS}
    pos = {}  # (seed, dataset) -> running index
    for f in sorted(glob.glob(os.path.join(RESULTS, method, patt))):
        if split == "val" and f.endswith("_test.jsonl"):
            continue
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                d = r.get("dataset")
                if d not in out:
                    continue
                seed = r.get("seed")
                i = pos.get((seed, d), 0)
                pos[(seed, d)] = i + 1
                out[d][(seed, i)] = float(relaxed_vqa_match(r.get("prediction"), r.get("answer")) >= 1.0)
    return out


def paired_bootstrap_full(a, b, n=10000, seed=13):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    nobs = len(d)
    obs = float(d.mean())
    idx = rng.integers(0, nobs, size=(n, nobs))
    boot = d[idx].mean(axis=1)                      # bootstrap distn of the gap
    ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
    null = boot - obs                               # center at 0 for the null
    p = float((np.abs(null) >= abs(obs)).mean())    # two-sided
    return obs, float(ci_low), float(ci_high), p, nobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--n", type=int, default=10000)
    args = ap.parse_args()

    ground = load_correct("ground", args.split)
    base = {m: load_correct(m, args.split) for m in BASELINES}

    rows = []
    for d in DS:
        g = ground[d]
        if not g:
            continue
        g_acc = np.mean(list(g.values()))
        # best baseline by mean accuracy on the keys it shares with GROUND
        best_m, best_acc, best_pair = None, -1, None
        for m in BASELINES:
            bm = base[m][d]
            common = [k for k in g if k in bm]
            if not common:
                continue
            acc = np.mean([bm[k] for k in common])
            if acc > best_acc:
                best_m, best_acc, best_pair = m, acc, common
        if best_m is None:
            continue
        a = [g[k] for k in best_pair]
        b = [base[best_m][d][k] for k in best_pair]
        delta, lo, hi, p, npair = paired_bootstrap_full(a, b, n=args.n)
        sig = "***" if (lo > 0 or hi < 0) and p < 0.001 else ("**" if (lo > 0 or hi < 0) and p < 0.01 else ("*" if (lo > 0 or hi < 0) and p < 0.05 else "ns"))
        rows.append((d, g_acc, best_m, best_acc, delta, lo, hi, p, sig, npair))

    print(f"\n### Table 4 — GROUND vs best baseline, paired bootstrap ({args.split} split, {args.n} resamples)")
    print("Dataset | GROUND acc | Best baseline | Δ (GROUND−base) | 95% CI | p | sig")
    print("---|---|---|---|---|---|---")
    for d, ga, bm, ba, delta, lo, hi, p, sig, npair in rows:
        print(f"{DSN[d]} | {ga*100:.1f} | {LABEL.get(bm,bm)} ({ba*100:.1f}) | "
              f"{delta*100:+.1f} | [{lo*100:+.1f}, {hi*100:+.1f}] | {p:.4f} | {sig}")
    print("\nsig: *** p<0.001, ** p<0.01, * p<0.05 (and 95% CI excludes 0); ns = not significant.")
    print(f"n pairs per dataset ~ {rows[0][9] if rows else 0} (3 seeds × samples, paired on identical (seed,sample_id)).")


if __name__ == "__main__":
    main()
