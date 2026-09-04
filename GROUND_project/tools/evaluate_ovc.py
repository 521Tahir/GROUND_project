#!/usr/bin/env python3
"""evaluate_ovc.py — Ontology Violation Count (OVC) standalone evaluator.

OVC = average number of ontology violation events per response.
Differs from OCR (binary pass/fail) by reporting the raw violation count,
giving finer-grained signal for comparing methods.

Violation types (from ocr_v2.py):
  1. hierarchy     — child concept used in context asserting only parent
  2. disjointness  — two disjoint concepts co-occur in one response
  3. role          — domain/range constraint violated
  4. multi_hop     — indirect axiom chain violated
  5. contradiction — explicit negation of an axiom

Output: ovc_{method}.json  (same schema as ocr_{method}.json but OVC-centric)

Usage:
    python tools/evaluate_ovc.py \\
        --methods ground_v2 ground llava_1_5 \\
        --seeds 13 42 100 \\
        --outdir outputs/table2_extended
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

VIOLATION_TYPES = ["hierarchy", "disjointness", "role", "multi_hop", "contradiction"]
METHOD_KEYS = [
    "internvl2_5", "mplug_owl3", "llava_1_5", "llava_next", "spin",
    "vcd", "kg_onto_rag", "qwen2_5_vl", "crd_only", "ground", "ground_v2",
]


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


def evaluate_method(method: str, seeds: list) -> dict:
    """Returns {ds: {seed: {ovc_mean, ovc_std, per_type, n}}}."""
    try:
        from ground.ocr_v2 import ocr_v2_detail
    except ImportError:
        print("[OVC] Cannot import ocr_v2 — install the ground package")
        return {}

    results: dict = {}
    for seed in seeds:
        path = _find_jsonl(method, seed)
        if path is None:
            continue

        by_ds: dict = {}
        for line in open(path):
            r = json.loads(line)
            ds   = r.get("dataset", "unknown")
            pred = r.get("prediction", "")
            violations = ocr_v2_detail(str(pred))
            total_v = sum(violations.values())
            by_ds.setdefault(ds, []).append((total_v, violations))

        for ds, pairs in by_ds.items():
            counts = [p[0] for p in pairs]
            per_type = {vt: float(np.mean([p[1].get(vt, 0) for p in pairs]))
                        for vt in VIOLATION_TYPES}
            results.setdefault(ds, {})[seed] = {
                "ovc":          float(np.mean(counts)),
                "ovc_std":      float(np.std(counts)),
                "ocr":          float(np.mean([1 if c == 0 else 0 for c in counts])),
                "per_type_ovc": per_type,
                "n":            len(counts),
            }
    return results


def save_results(method: str, results: dict, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"ovc_{method}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHOD_KEYS)
    ap.add_argument("--seeds",   nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--outdir",  default=str(OUTDIR_DEFAULT))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    print(f"[OVC] Evaluating {len(args.methods)} methods × {args.seeds} seeds")

    for method in args.methods:
        results = evaluate_method(method, args.seeds)
        if not results:
            print(f"  {method:<16}: OVC=—  (no data)")
            save_results(method, {}, outdir)
            continue

        path = save_results(method, results, outdir)
        all_ovc = [m["ovc"] for ds_data in results.values()
                   for m in ds_data.values()]
        mean_ovc = float(np.mean(all_ovc)) if all_ovc else float("nan")
        # Per-type breakdown
        all_per_type: dict = {vt: [] for vt in VIOLATION_TYPES}
        for ds_data in results.values():
            for m in ds_data.values():
                for vt in VIOLATION_TYPES:
                    all_per_type[vt].append(m.get("per_type_ovc", {}).get(vt, 0))
        type_str = "  ".join(f"{vt[:4]}={np.mean(v):.3f}" for vt, v in all_per_type.items())
        print(f"  {method:<16}: OVC={mean_ovc:.4f}  [{type_str}]  -> {path.name}")

    print("[OVC] Done.")


if __name__ == "__main__":
    main()
