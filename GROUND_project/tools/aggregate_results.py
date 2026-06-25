#!/usr/bin/env python
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ground.metrics import aggregate_predictions
from ground.ontology import OntologyStore
from ground.utils import read_json, read_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--ontology", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"],
                        help="val aggregates seed_N.jsonl; test aggregates seed_N_test.jsonl")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    store = OntologyStore.load(args.ontology) if args.ontology else None
    summary: Dict[str, Any] = {"methods": {}}
    for method_dir in sorted([p for p in results_dir.iterdir() if p.is_dir()] if results_dir.exists() else []):
        method = method_dir.name
        per_seed: List[Dict[str, Any]] = []
        if args.split == "test":
            pred_files = sorted(method_dir.glob("seed_*_test.jsonl"))
        else:
            pred_files = sorted(f for f in method_dir.glob("seed_*.jsonl") if not f.name.endswith("_test.jsonl"))
        for pred_file in pred_files:
            metrics = aggregate_predictions(read_jsonl(pred_file), store=store)
            per_seed.append(metrics)
        if not per_seed:
            continue
        keys = set().union(*(m.keys() for m in per_seed))
        method_summary: Dict[str, Any] = {"seeds": per_seed}
        for key in keys:
            if key == "datasets":
                continue
            vals = [m.get(key) for m in per_seed if isinstance(m.get(key), (int, float))]
            if vals:
                method_summary[f"{key}_mean"] = float(np.mean(vals))
                method_summary[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        # Dataset-level means.
        dataset_names = set()
        for m in per_seed:
            dataset_names.update(m.get("datasets", {}).keys())
        method_summary["datasets_mean"] = {}
        for ds in dataset_names:
            metric_names = set()
            for m in per_seed:
                metric_names.update(m.get("datasets", {}).get(ds, {}).keys())
            method_summary["datasets_mean"][ds] = {}
            for mn in metric_names:
                vals = [m.get("datasets", {}).get(ds, {}).get(mn) for m in per_seed]
                vals = [v for v in vals if isinstance(v, (int, float))]
                if vals:
                    method_summary["datasets_mean"][ds][f"{mn}_mean"] = float(np.mean(vals))
                    method_summary["datasets_mean"][ds][f"{mn}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary["methods"][method] = method_summary
    write_json(summary, args.out)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
