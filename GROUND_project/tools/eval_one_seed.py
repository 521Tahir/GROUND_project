#!/usr/bin/env python
"""Run one baseline method on one seed. Called in parallel by run_baselines.py."""
from __future__ import annotations

import argparse
import gc
import traceback

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

import torch

from ground.baseline import run_local_generation
from ground.config import ensure_dirs, load_yaml
from ground.metrics import aggregate_predictions
from ground.ontology import OntologyStore
from ground.utils import read_jsonl, write_json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      required=True)
    parser.add_argument("--method",      required=True)
    parser.add_argument("--seed",        type=int, required=True)
    parser.add_argument("--out_dir",     required=True)
    parser.add_argument("--model_name",  default=None)
    parser.add_argument("--model_type",  default="auto")
    parser.add_argument("--split",       default="eval", choices=["eval", "val", "test"])
    args = parser.parse_args()

    from ground.utils import set_proc_title
    print("[proctitle]", set_proc_title(f"eval-{args.method}-s{args.seed}"), flush=True)
    config = load_yaml(args.config)
    ensure_dirs(config)
    ontology  = OntologyStore.load(config["ontology_path"])
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # test phase writes seed_<n>_test.jsonl; val/eval keep seed_<n>.jsonl
    suffix = "_test" if args.split == "test" else ""
    out_path  = out_dir / f"seed_{args.seed}{suffix}.jsonl"
    met_path  = out_dir / f"seed_{args.seed}{suffix}_metrics.json"

    if met_path.exists():
        print(f"[SKIP] {args.method} seed={args.seed} split={args.split} already done", flush=True)
        return

    model_override = None
    if args.model_name:
        model_override = {"backbone_name": args.model_name,
                          "backbone_type": args.model_type}

    try:
        run_local_generation(config, ontology, method=args.method,
                             seed=args.seed, output_path=out_path,
                             model_override=model_override, split_kind=args.split)
        metrics = aggregate_predictions(read_jsonl(out_path), store=ontology)
        write_json(metrics, met_path)
        print(f"[OK] {args.method} seed={args.seed}  "
              f"acc={metrics.get('overall_accuracy', 0):.3f}", flush=True)
    except Exception as exc:
        print(f"[FAIL] {args.method} seed={args.seed}: {exc}", flush=True)
        traceback.print_exc()
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
