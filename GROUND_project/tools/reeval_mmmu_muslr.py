#!/usr/bin/env python
"""Re-evaluate GROUND on ONLY mmmu + muslr for the 3 seeds, then merge the new
predictions back into the existing per-seed JSONL and re-aggregate metrics.

Designed to NOT disturb other datasets or running baselines: it filters the
config to the two target datasets, writes to a temp JSONL, and surgically
replaces only the mmmu/muslr rows in outputs/table2/results/ground/seed_*.jsonl.
"""
from __future__ import annotations

import copy
from pathlib import Path

from ground.baseline import run_local_generation
from ground.config import ensure_dirs, load_yaml
from ground.metrics import aggregate_predictions
from ground.ontology import OntologyStore
from ground.utils import read_jsonl, write_json

import os
TARGETS = set(os.environ.get("REEVAL_TARGETS", "mmmu,muslr").split(","))
SEEDS = [13, 42, 100]
CONFIG = "configs/table2.yaml"


def main() -> None:
    config = load_yaml(CONFIG)
    ensure_dirs(config)
    ontology = OntologyStore.load(config["ontology_path"])

    # Config restricted to the two target datasets.
    sub = copy.deepcopy(config)
    sub["data"]["datasets"] = [
        d for d in config["data"]["datasets"] if d["name"] in TARGETS
    ]

    out_dir = Path(config["output_dir"]) / "results" / "ground"
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        tmp_path = out_dir / f"seed_{seed}_mmmu_muslr.jsonl"
        print(f"\n=== GROUND seed={seed}: re-eval {sorted(TARGETS)} ===", flush=True)
        run_local_generation(sub, ontology, method="ground", seed=seed, output_path=tmp_path)

        main_path = out_dir / f"seed_{seed}.jsonl"
        if main_path.exists():
            kept = [r for r in read_jsonl(main_path) if r.get("dataset") not in TARGETS]
        else:
            kept = []
        fresh = list(read_jsonl(tmp_path))
        merged = kept + fresh
        # Rewrite the merged JSONL.
        import json
        with main_path.open("w", encoding="utf-8") as fh:
            for r in merged:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        metrics = aggregate_predictions(read_jsonl(main_path), store=ontology)
        write_json(metrics, out_dir / f"seed_{seed}_metrics.json")

        # Report the two target datasets' fresh accuracy.
        fm = aggregate_predictions(fresh, store=ontology)
        for ds in sorted(TARGETS):
            acc = fm["datasets"].get(ds, {}).get("accuracy", 0.0)
            n = fm["datasets"].get(ds, {}).get("n", 0)
            print(f"  [seed={seed}] {ds}: acc={acc:.3f} (n={n:.0f})", flush=True)
        tmp_path.unlink(missing_ok=True)

    print("\nDONE re-eval mmmu+muslr.", flush=True)


if __name__ == "__main__":
    main()
