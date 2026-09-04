#!/usr/bin/env python3
"""evaluate_ece.py — Calibration metrics with FIXED sequence-level confidence (Part 7).

This replaces the buggy gen_groundv2_preds.py confidence (which computed
first-token confidence AFTER resolve_letter, giving invalid ECE=0.5348).

FIX: sequence-level confidence = exp(mean(log p(t_i))) over the RAW generated
     token sequence (before any text post-processing).

Outputs per method:
    ece_{method}.json   →  {ds: {seed: {ece, brier, nll, n, bins}}}

Usage:
    python tools/evaluate_ece.py \\
        --methods ground_v2 ground llava_1_5 \\
        --seeds 13 42 100 \\
        --outdir outputs/table2_extended

For ground_v2, re-computes confidence from preds_ground_v2_s{seed}.jsonl
(reads 'log_probs' field if present, else falls back to 'confidence').
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

import numpy as np

SEEDS_DEFAULT = [13, 42, 100]
OUTDIR_DEFAULT = Path("outputs/table2_extended")

METHOD_TO_DISPLAY = {
    "internvl2_5": "InternVL2.5",
    "mplug_owl3":  "mPLUG-Owl3",
    "llava_1_5":   "LLaVA-1.5",
    "llava_next":  "LLaVA-NeXT",
    "spin":        "SPIN",
    "vcd":         "VCD",
    "kg_onto_rag": "KG/Onto-RAG",
    "qwen2_5_vl":  "Qwen2.5-VL",
    "crd_only":    "CRD-only",
    "ground":      "GROUND",
    "ground_v2":            "GROUND-v2",
    "ground_v2_improved":   "GROUND-v2-Improved",
    "ground_v2_multistage": "GROUND-v2-MS",
}

_LETTER_RE = __import__("re").compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
_CHOICE_RE  = __import__("re").compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", __import__("re").MULTILINE)


def resolve_letter(pred: str, prompt: str) -> str:
    m = _LETTER_RE.match(str(pred))
    if not m:
        return pred
    letter = m.group(1).upper()
    opts = {}
    for om in _CHOICE_RE.finditer(prompt):
        opts[om.group(1).upper()] = om.group(2).strip()
    return opts.get(letter, pred)


def norm(t: str) -> str:
    import re
    t = str(t).lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def is_correct(pred: str, gold: str, prompt: str) -> float:
    pred_r = resolve_letter(pred, prompt)
    p, g = norm(pred_r), norm(gold)
    return float(p == g or (g and g in p) or (g and p in g))


def _find_jsonl(method: str, seed: int) -> Path | None:
    root = Path("outputs/table2_full/results") / method
    for name in [f"seed_{seed}.jsonl", f"seed_{seed}_test.jsonl",
                 f"seed_{seed}_full.jsonl"]:
        p = root / name
        if p.exists():
            return p
    ext = Path("outputs/table2_extended") / f"preds_{method}_s{seed}.jsonl"
    if ext.exists():
        return ext
    return None


def compute_conf_from_log_probs(record: dict) -> float | None:
    """Compute sequence-level confidence from per-token log-probs if available."""
    lp = record.get("log_probs")
    if lp and isinstance(lp, list) and len(lp) > 0:
        # Geometric mean: exp(mean(log_probs))
        mean_lp = float(np.mean(np.clip(lp, -20, 0)))
        return float(np.exp(mean_lp))
    # Fallback: single confidence score
    conf = record.get("confidence")
    return float(conf) if conf is not None else None


def evaluate_method(method: str, seeds: list, outdir: Path) -> dict:
    """Returns {ds: {seed: {ece, brier, nll, n, bins}}}."""
    from ground.calibration import compute_all_calibration, bootstrap_ece

    results: dict = {}
    for seed in seeds:
        path = _find_jsonl(method, seed)
        if path is None:
            continue

        by_ds: dict = {}
        for line in open(path):
            r = json.loads(line)
            ds = r.get("dataset", "unknown")
            conf = compute_conf_from_log_probs(r)
            if conf is None:
                continue
            pred  = r.get("prediction", "")
            gold  = r.get("answer", "")
            prompt = r.get("prompt", "")
            correct = is_correct(pred, gold, prompt)
            by_ds.setdefault(ds, []).append((float(conf), float(correct)))

        for ds, pairs in by_ds.items():
            confs = np.array([p[0] for p in pairs])
            corrs = np.array([p[1] for p in pairs])
            if len(confs) < 10:
                continue
            metrics = compute_all_calibration(confs, corrs, n_bins=10)
            ece_mean, ece_std, ece_lo, ece_hi = bootstrap_ece(
                confs, corrs, n_boot=10_000, seed=42
            )
            metrics["ece_std"] = ece_std
            metrics["ece_ci_lo"] = ece_lo
            metrics["ece_ci_hi"] = ece_hi
            results.setdefault(ds, {})[seed] = metrics

    return results


def save_results(method: str, results: dict, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"ece_{method}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=list(METHOD_TO_DISPLAY.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--outdir", default=str(OUTDIR_DEFAULT))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    print(f"[ECE] Evaluating {len(args.methods)} methods × {args.seeds} seeds")
    print(f"[ECE] Using FIXED sequence-level confidence (exp(mean(log_probs)))")

    for method in args.methods:
        results = evaluate_method(method, args.seeds, outdir)
        if not results:
            print(f"  {method:<16}: ECE=—  (no confidence data)")
            # Write empty to signal unavailability
            save_results(method, {}, outdir)
            continue

        path = save_results(method, results, outdir)

        # Overall ECE across all datasets + seeds
        all_ece = [m["ece"] for ds_data in results.values()
                   for m in ds_data.values() if "ece" in m]
        mean_ece = float(np.mean(all_ece)) if all_ece else float("nan")
        print(f"  {method:<16}: ECE={mean_ece:.4f}  -> {path.name}")

    print("[ECE] Done.")


if __name__ == "__main__":
    main()
