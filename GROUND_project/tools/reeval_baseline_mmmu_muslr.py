#!/usr/bin/env python
"""Re-eval a backbone baseline on ONLY mmmu+muslr with the fixed data pipeline,
then merge into its existing per-seed JSONL and re-write metrics. Used to bring
already-completed baselines onto the same (parsed-option) gold as GROUND.

Usage: python tools/reeval_baseline_mmmu_muslr.py NAME MODEL_NAME MODEL_TYPE
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

from ground.baseline import run_local_generation
from ground.config import ensure_dirs, load_yaml
from ground.metrics import aggregate_predictions
from ground.ontology import OntologyStore
from ground.utils import read_jsonl, write_json

TARGETS = {"mmmu", "muslr"}
SEEDS = [13, 42, 100]
CONFIG = "configs/table2.yaml"


def main() -> None:
    name, model_name, model_type = sys.argv[1], sys.argv[2], sys.argv[3]
    config = load_yaml(CONFIG)
    ensure_dirs(config)
    ontology = OntologyStore.load(config["ontology_path"])

    sub = copy.deepcopy(config)
    sub["data"]["datasets"] = [d for d in config["data"]["datasets"] if d["name"] in TARGETS]
    out_dir = Path(config["output_dir"]) / "results" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    override = {"backbone_name": model_name, "backbone_type": model_type}

    for seed in SEEDS:
        tmp = out_dir / f"seed_{seed}_mmmu_muslr.jsonl"
        print(f"\n=== {name} seed={seed}: re-eval {sorted(TARGETS)} ===", flush=True)
        run_local_generation(sub, ontology, method="backbone", seed=seed,
                             output_path=tmp, model_override=override)
        main_path = out_dir / f"seed_{seed}.jsonl"
        kept = [r for r in read_jsonl(main_path) if r.get("dataset") not in TARGETS] if main_path.exists() else []
        fresh = list(read_jsonl(tmp))
        with main_path.open("w", encoding="utf-8") as fh:
            for r in kept + fresh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_json(aggregate_predictions(read_jsonl(main_path), store=ontology),
                   out_dir / f"seed_{seed}_metrics.json")
        fm = aggregate_predictions(fresh, store=ontology)
        for ds in sorted(TARGETS):
            d = fm["datasets"].get(ds, {})
            print(f"  [{name} seed={seed}] {ds}: acc={d.get('accuracy',0):.3f} (n={d.get('n',0):.0f})", flush=True)
        tmp.unlink(missing_ok=True)
    print(f"\nDONE re-eval {name}.", flush=True)


if __name__ == "__main__":
    main()
