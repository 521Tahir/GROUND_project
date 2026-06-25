#!/usr/bin/env python
"""Aggregate Table 6 over 5 seeds: per-row POPE-F1 mean±std, and paired-bootstrap
significance of Full GROUND vs each ablation (and vs backbone). Randomness = the noised
image draw (used by CRD/OMP), so seeds give genuine variance."""
import json, glob, statistics as st
from pathlib import Path
import numpy as np

SEED_DIR = Path("outputs/official_compare/table6_seeds")
FULL = "Full GROUND (OMP+AGCA+CRD)"
ROWS = [FULL, "remove OMP (w/o hidden grounding)", "remove AGCA (vanilla attention)",
        "remove CRD (no decode constraint)", "All three removed (= backbone)"]
SHORT = {FULL: "Full GROUND (OMP+AGCA+CRD)", "remove OMP (w/o hidden grounding)": "remove OMP",
         "remove AGCA (vanilla attention)": "remove AGCA",
         "remove CRD (no decode constraint)": "remove CRD",
         "All three removed (= backbone)": "All removed (= backbone)"}


def f1(preds, golds):
    tp = sum(p == "yes" and g == "yes" for p, g in zip(preds, golds))
    fp = sum(p == "yes" and g == "no" for p, g in zip(preds, golds))
    fn = sum(p == "no" and g == "yes" for p, g in zip(preds, golds))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 200 * pr * rc / (pr + rc) if pr + rc else 0.0


def acc(preds, golds):
    return 100 * sum(p == g for p, g in zip(preds, golds)) / len(golds)


def main():
    files = sorted(glob.glob(str(SEED_DIR / "seed_*.json")))
    seeds = [json.load(open(f)) for f in files]
    seed_ids = [Path(f).stem.split("_")[1] for f in files]
    print(f"seeds: {seed_ids}  ({len(seeds)} files)")

    # per-seed F1 / Acc per row
    perseed = {r: {"f1": [], "acc": []} for r in ROWS}
    for s in seeds:
        for r in ROWS:
            preds = [x["pred"] for x in s[r]]
            golds = [x["gold"] for x in s[r]]
            perseed[r]["f1"].append(f1(preds, golds))
            perseed[r]["acc"].append(acc(preds, golds))

    # pooled paired arrays (seed x sample) for bootstrap: Full vs row
    def pooled(r):
        p = [x["pred"] for s in seeds for x in s[r]]
        g = [x["gold"] for s in seeds for x in s[r]]
        return np.array(p), np.array(g)

    full_p, full_g = pooled(FULL)
    gy = (full_g == "yes")           # gold identical across rows (same samples/order)
    full_py = (full_p == "yes")
    rng = np.random.default_rng(0)
    N = len(full_p)
    B = 3000

    def f1_vec(py, gy, idx):
        """Vectorized F1 over a [B,N] bootstrap index matrix. py,gy boolean [N]."""
        P = py[idx]; G = gy[idx]            # [B,N]
        tp = (P & G).sum(1).astype(float)
        fp = (P & ~G).sum(1).astype(float)
        fn = (~P & G).sum(1).astype(float)
        pr = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rc = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        return np.divide(200 * pr * rc, pr + rc, out=np.zeros_like(tp), where=(pr + rc) > 0)

    idx = rng.integers(0, N, size=(B, N))
    f1_full_bs = f1_vec(full_py, gy, idx)

    def paired_p(r):
        rp, _ = pooled(r)
        rpy = (rp == "yes")
        deltas = f1_full_bs - f1_vec(rpy, gy, idx)
        return float(deltas.mean()), float((deltas <= 0).mean()), \
            (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)))

    L = ["# Table 6 — 5-seed mean±std with paired-bootstrap significance\n",
         f"_POPE 3000 samples, seeds {seed_ids}. Randomness = noised-image draw (CRD/OMP). "
         "Paired bootstrap (3000 resamples) of Full vs each row on pooled (seed×sample) "
         "predictions; p = P(Full not better)._\n",
         "| Ablation row | POPE-F1 (mean±std) | POPE-Acc (mean±std) | ΔF1 (Full−row) | 95% CI | p |",
         "|---|---|---|---|---|---|"]
    for r in ROWS:
        f1m, f1s = st.mean(perseed[r]["f1"]), (st.pstdev(perseed[r]["f1"]) if len(seeds) > 1 else 0)
        am, as_ = st.mean(perseed[r]["acc"]), (st.pstdev(perseed[r]["acc"]) if len(seeds) > 1 else 0)
        if r == FULL:
            L.append(f"| **{SHORT[r]}** | **{f1m:.1f}±{f1s:.1f}** | {am:.1f}±{as_:.1f} | — | — | — |")
        else:
            dm, p, ci = paired_p(r)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            L.append(f"| {SHORT[r]} | {f1m:.1f}±{f1s:.1f} | {am:.1f}±{as_:.1f} | "
                     f"**+{dm:.2f}** | [{ci[0]:.2f}, {ci[1]:.2f}] | {p:.3f} {sig} |")
    L.append("\n_ΔF1 = how much Full GROUND exceeds that ablation (positive ⇒ the removed module "
             "helps). * p<0.05, ** p<0.01, *** p<0.001 (one-sided, Full > row). 'All removed' row "
             "is the backbone floor; its ΔF1 is the full GROUND-vs-backbone gain._\n")
    out = Path("outputs/official_compare/TABLE6_FINAL_5SEED.md")
    out.write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
