#!/usr/bin/env python3
"""evaluate_calibration.py — Expected Calibration Error (ECE).

Procedure:
  1. Collect (confidence, correctness) pairs from predictions JSONL.
  2. Bin predictions into 10 equal-width bins on [0, 1].
  3. ECE = Σ_bins |accuracy_in_bin - avg_confidence_in_bin| × (n_bin / n_total)

correctness: prediction matches gold answer (using relaxed_match from eval logic).
confidence:  from the 'confidence' field in predictions JSONL.

Methods lacking confidence scores (InternVL2.5, VCD=1.0 always) are noted:
  - InternVL2.5: confidence=None → ECE not computable, reported as NaN
  - VCD: confidence always 1.0 → degenerate (ECE = |accuracy - 1.0|)
  - GROUND v2: per-example confidence not available from s3_*.json → NaN

Output: outputs/table2_extended/ece_{method}.json
"""
import sys, json, re, argparse
from pathlib import Path

sys.path.insert(0, "src")
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

import numpy as np

SEEDS_DEFAULT = [13, 42, 100]
N_BINS = 10


# ── answer normalization ──────────────────────────────────────────────────────
_LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
_CHOICE_RE  = re.compile(
    r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)


def normalize(text: str) -> str:
    t = str(text or "").lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def resolve_letter(pred: str, prompt: str) -> str:
    m = _LETTER_RE.match(str(pred))
    if not m:
        return pred
    letter = m.group(1).upper()
    opts = {}
    for om in _CHOICE_RE.finditer(prompt):
        opts[om.group(1).upper()] = om.group(2).strip()
    return opts.get(letter, pred)


def is_correct(pred: str, gold: str, prompt: str = "") -> bool:
    pred = resolve_letter(pred, prompt)
    p, g = normalize(pred), normalize(gold)
    if p == g:
        return True
    if g and p.startswith(g):
        return True
    if g and g in p:
        return True
    return False


# ── ECE computation ───────────────────────────────────────────────────────────
def compute_ece(confidences: list, corrects: list, n_bins: int = N_BINS) -> float:
    """Compute Expected Calibration Error."""
    n = len(confidences)
    if n == 0:
        return float("nan")
    conf = np.array(confidences, dtype=float)
    corr = np.array(corrects, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi)
        if lo == bins[-2]:      # include right edge in last bin
            mask = (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc_b  = corr[mask].mean()
        conf_b = conf[mask].mean()
        ece   += mask.sum() / n * abs(acc_b - conf_b)
    return float(ece)


# ── loader ────────────────────────────────────────────────────────────────────
def _find_jsonl(method: str, seed: int, base="outputs/table2_full/results") -> Path | None:
    root = Path(base) / method
    for name in [f"seed_{seed}.jsonl", f"seed_{seed}_test.jsonl",
                 f"seed_{seed}_full.jsonl"]:
        p = root / name
        if p.exists():
            return p
    ext = Path("outputs/table2_extended") / f"preds_{method}_s{seed}.jsonl"
    if ext.exists():
        return ext
    return None


def load_predictions(method: str, seed: int, base="outputs/table2_full/results") -> list:
    """Return list of {confidence, correct, dataset} dicts."""
    path = _find_jsonl(method, seed, base)
    if path is None:
        return []
    records = []
    for line in open(path):
        r = json.loads(line)
        conf = r.get("confidence")
        if conf is None:
            continue
        correct = is_correct(r.get("prediction", ""), r.get("answer", ""),
                              r.get("prompt", ""))
        records.append({
            "dataset":    r.get("dataset", "unknown"),
            "confidence": float(conf),
            "correct":    int(correct),
        })
    return records


def evaluate_method(method: str, seeds: list) -> dict:
    """Returns {ds: {seed: {ece, n, acc, avg_conf}}} ."""
    output: dict = {}
    for seed in seeds:
        records = load_predictions(method, seed)
        if not records:
            if method == "ground_v2":
                print(f"  [ECE] ground_v2 seed={seed}: "
                      "per-example JSONL not yet generated — run gen_groundv2_preds.py first")
            continue
        # Group by dataset
        by_ds: dict = {}
        for r in records:
            by_ds.setdefault(r["dataset"], []).append(r)
        for ds, recs in by_ds.items():
            confs  = [r["confidence"] for r in recs]
            corrects = [r["correct"] for r in recs]
            ece    = compute_ece(confs, corrects)
            output.setdefault(ds, {})[seed] = {
                "ece":      ece,
                "n":        len(recs),
                "accuracy": sum(corrects) / len(corrects),
                "avg_conf": sum(confs) / len(confs),
            }
    return output


def save_results(method: str, results: dict, outdir="outputs/table2_extended"):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    path = Path(outdir) / f"ece_{method}.json"
    json.dump(results, open(path, "w"), indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["internvl2_5", "mplug_owl3", "spin", "vcd",
                             "kg_onto_rag", "qwen2_5_vl", "crd_only",
                             "ground", "ground_v2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--outdir", default="outputs/table2_extended")
    args = ap.parse_args()

    print(f"[ECE] Evaluating {len(args.methods)} methods × {args.seeds} seeds")
    for method in args.methods:
        results = evaluate_method(method, args.seeds)
        if not results:
            note = "(per-example confidence unavailable)" if method == "ground_v2" else "(no data)"
            print(f"  {method:<16}: ECE=—  {note}")
            # Save empty marker
            Path(args.outdir).mkdir(parents=True, exist_ok=True)
            json.dump({}, open(Path(args.outdir) / f"ece_{method}.json", "w"))
            continue
        path = save_results(method, results, args.outdir)
        all_ece = [r["ece"] for ds_data in results.values()
                   for r in ds_data.values() if not np.isnan(r["ece"])]
        mean_ece = sum(all_ece) / len(all_ece) if all_ece else float("nan")
        print(f"  {method:<16}: ECE={mean_ece:.4f}  -> {path.name}")

    print("[ECE] Done.")


if __name__ == "__main__":
    main()
