#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from ground.baseline import run_local_generation
from ground.config import ensure_dirs, load_yaml, override_config
from ground.metrics import aggregate_predictions
from ground.ontology import OntologyStore
from ground.utils import read_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", default="ground", choices=["ground", "backbone", "ontology_rag", "crd_only"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--override", nargs="*", default=None)
    args = parser.parse_args()
    config = override_config(load_yaml(args.config), args.override)
    ensure_dirs(config)
    ontology = OntologyStore.load(config["ontology_path"])
    out_dir = Path(config["output_dir"]) / "results" / args.method
    out_path = out_dir / f"seed_{args.seed}.jsonl"
    run_local_generation(config, ontology, method=args.method, seed=args.seed, output_path=out_path)
    metrics = aggregate_predictions(read_jsonl(out_path), store=ontology)
    write_json(metrics, out_dir / f"seed_{args.seed}_metrics.json")


if __name__ == "__main__":
    main()
