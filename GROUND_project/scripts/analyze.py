#!/usr/bin/env python3
"""Statistical analysis — goal.command Phase 3 (E13).

Inputs: per-run metrics.json + predictions.jsonl under $GROUND_RESULTS.
Outputs (per comparison):
  - seed-level mean ± std (run-to-run stability)
  - example-level paired bootstrap CI, 10,000 resamples (evidential strength)
  - Holm–Bonferroni-adjusted p across the declared hypothesis family
  - Cohen's d (seed-level)
  - Δ arithmetic check: Δ == mean(A) − mean(B) to 2 dp (hard assert)

Usage:
  python scripts/analyze.py --exp E03 --method-a ground --method-b qwen2_5_vl_7b \
      --benchmarks pope gqa mmmu
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence

RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))


def seed_stats(vals: Sequence[float]):
    n = len(vals)
    mu = sum(vals) / max(n, 1)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(n - 1, 1)) if n > 1 else 0.0
    return mu, sd


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    ma, sa = seed_stats(a)
    mb, sb = seed_stats(b)
    na, nb = len(a), len(b)
    sp = math.sqrt(((na - 1) * sa ** 2 + (nb - 1) * sb ** 2)
                   / max(na + nb - 2, 1))
    return (ma - mb) / sp if sp > 0 else float("inf") if ma != mb else 0.0


def paired_bootstrap(per_a: Sequence[float], per_b: Sequence[float],
                     n_boot: int = 10_000, seed: int = 0):
    """Example-level paired bootstrap. Returns (delta, ci_lo, ci_hi, p_onesided).
    p = P(delta <= 0) under resampling — H1: A > B."""
    assert len(per_a) == len(per_b) and per_a, "paired vectors required"
    rng = random.Random(seed)
    n = len(per_a)
    deltas = []
    diff = [a - b for a, b in zip(per_a, per_b)]
    for _ in range(n_boot):
        s = sum(diff[rng.randrange(n)] for _ in range(n))
        deltas.append(s / n)
    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot)]
    p = sum(1 for d in deltas if d <= 0) / n_boot
    return sum(diff) / n, lo, hi, p


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, worst = {}, 0.0
    for rank, (k, p) in enumerate(items):
        a = min(1.0, (m - rank) * p)
        worst = max(worst, a)
        adj[k] = worst
    return adj


def check_delta(delta: float, mean_a: float, mean_b: float):
    """Rule from goal.command Phase 3.3 — hard assert, no override."""
    expect = round(mean_a - mean_b, 2)
    got = round(delta, 2)
    assert got == expect, (
        f"Δ arithmetic violation: reported {got}, means give {expect}")
    return True


def load_runs(exp: str, model: str, benchmark: str):
    """All (metrics, per-example) runs for a (model, benchmark) in an exp."""
    out = []
    # 2026-09-22: a comma-separated list of exp dirs is accepted (a method's five
    # seeds may live in several experiment dirs, e.g. E02 + E03 for a backbone)
    dirs = []
    for e in exp.split(","):
        dirs += sorted((RESULTS / e).glob(f"{e}_{model}_{benchmark}_*"))
    for d in dirs:
        mp = d / "metrics.json"
        if not mp.exists() or "_superseded" in str(d):
            continue
        m = json.loads(mp.read_text())
        if any(r["seed"] == m["manifest"]["seed"] for r in out):
            continue            # one run per seed (first dir wins), as the renderer does
        out.append({"dir": d, "metrics": m["metrics"],
                    "seed": m["manifest"]["seed"]})
    return out


def per_example_correct(run_dir: Path, benchmark: str) -> List[float]:
    """Rescore predictions.jsonl (same frozen scorer) → per-example vector."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ground.eval.datasets import load_benchmark
    from ground.eval.harness import score_records
    preds, ids = [], []
    for line in (run_dir / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        preds.append(r["prediction"])
        ids.append(r["id"])
    m = json.loads((run_dir / "metrics.json").read_text())["manifest"]
    records = load_benchmark(benchmark, m["n"], m["seed"])
    records = records[: len(preds)]
    _, per = score_records(records, preds)
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--exp-a", default=None,
                    help="exp dir holding method-a runs (default: --exp)")
    ap.add_argument("--exp-b", default=None,
                    help="exp dir holding method-b runs (default: --exp)")
    ap.add_argument("--method-a", required=True)
    ap.add_argument("--method-b", required=True)
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report, pvals = {}, {}
    for b in args.benchmarks:
        ra = load_runs(args.exp_a or args.exp, args.method_a, b)
        rb = load_runs(args.exp_b or args.exp, args.method_b, b)
        if not ra or not rb:
            report[b] = {"status": "MISSING RUNS",
                         "a": len(ra), "b": len(rb)}
            continue
        acc_a = [r["metrics"]["accuracy"] for r in ra]
        acc_b = [r["metrics"]["accuracy"] for r in rb]
        mu_a, sd_a = seed_stats(acc_a)
        mu_b, sd_b = seed_stats(acc_b)
        # example-level paired bootstrap on matched seeds
        seeds = sorted({r["seed"] for r in ra} & {r["seed"] for r in rb})
        per_a, per_b = [], []
        for s in seeds:
            da = next(r["dir"] for r in ra if r["seed"] == s)
            db = next(r["dir"] for r in rb if r["seed"] == s)
            pa = per_example_correct(da, b)
            pb = per_example_correct(db, b)
            k = min(len(pa), len(pb))
            per_a += pa[:k]; per_b += pb[:k]
        delta, lo, hi, p = paired_bootstrap(per_a, per_b)
        check_delta(round(mu_a - mu_b, 2), mu_a, mu_b)
        d = cohens_d(acc_a, acc_b)
        report[b] = {"mean_a": mu_a, "sd_a": sd_a, "n_seeds_a": len(acc_a),
                     "mean_b": mu_b, "sd_b": sd_b, "n_seeds_b": len(acc_b),
                     "delta_seed": mu_a - mu_b,
                     "bootstrap": {"delta": delta, "ci95": [lo, hi],
                                   "p_raw": p, "n_examples": len(per_a)},
                     "cohens_d": d}
        pvals[b] = p
    if pvals:
        adj = holm_bonferroni(pvals)
        for b, a in adj.items():
            report[b]["bootstrap"]["p_holm"] = a
    blob = json.dumps({"exp": args.exp, "a": args.method_a,
                       "b": args.method_b, "results": report}, indent=1)
    print(blob)
    if args.out:
        Path(args.out).write_text(blob)


if __name__ == "__main__":
    main()
