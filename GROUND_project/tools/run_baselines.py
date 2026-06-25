#!/usr/bin/env python
"""Run all baselines, executing all 5 seeds in parallel (one seed per GPU)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

from ground.baseline import run_external_baseline
from ground.config import ensure_dirs, load_yaml, override_config
from ground.ontology import OntologyStore

# Map each seed to a physical GPU.
SEED_GPU = {13: 0, 21: 1, 42: 2, 87: 0, 100: 1}  # use free GPUs 0,1,2


def run_seeds_parallel(
    baseline: dict,
    seeds: list,
    method: str,
    config_path: str,
    out_root: Path,
    model_name: str | None,
    model_type: str,
) -> None:
    """Launch one subprocess per seed, each pinned to its own GPU."""
    name = baseline["name"]
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    procs: list[tuple[int, subprocess.Popen]] = []
    for seed in seeds:
        met_path = out_dir / f"seed_{seed}_metrics.json"
        if met_path.exists():
            print(f"[SKIP] {name} seed={seed} already done", flush=True)
            continue

        gpu = SEED_GPU.get(seed, 5)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
               "TOKENIZERS_PARALLELISM": "false"}

        cmd = [sys.executable, "tools/eval_one_seed.py",
               "--config",   config_path,
               "--method",   method,
               "--seed",     str(seed),
               "--out_dir",  str(out_dir),
               "--model_type", model_type]
        if model_name:
            cmd += ["--model_name", model_name]

        print(f"[LAUNCH] {name} seed={seed} → GPU {gpu}", flush=True)
        p = subprocess.Popen(cmd, env=env,
                             stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             text=True)
        procs.append((seed, p))

    # Wait for all seeds to finish and stream their output.
    for seed, p in procs:
        out, _ = p.communicate()
        for line in (out or "").splitlines():
            print(f"  [seed={seed}] {line}", flush=True)
        if p.returncode != 0:
            print(f"[WARN] {name} seed={seed} exited with code {p.returncode}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    required=True)
    parser.add_argument("--baselines", required=True)
    parser.add_argument("--seeds",     nargs="+", type=int,
                        default=[13, 21, 42, 87, 100])
    parser.add_argument("--override",  nargs="*", default=None)
    args = parser.parse_args()

    config = override_config(load_yaml(args.config), args.override)
    ensure_dirs(config)
    base_cfg  = load_yaml(args.baselines)
    ontology  = OntologyStore.load(config["ontology_path"])
    out_root  = Path(config["output_dir"]) / "results"
    config_path = args.config  # pass the file path to sub-processes

    for baseline in base_cfg.get("baselines", []):
        name  = baseline["name"]
        btype = baseline.get("type")
        print(f"\n{'='*60}", flush=True)
        print(f"[BASELINE] {name}  type={btype}", flush=True)

        if btype in {"backbone", "ontology_rag", "crd_only"}:
            method      = "backbone" if btype == "backbone" else btype
            model_name  = baseline.get("model_name")
            model_type  = baseline.get("model_type", "auto")
            try:
                run_seeds_parallel(baseline, args.seeds, method,
                                   config_path, out_root,
                                   model_name, model_type)
            except Exception as exc:
                print(f"[FAILED] {name}: {exc}", flush=True)
                traceback.print_exc()

        elif btype == "external":
            for seed in args.seeds:
                status_path = out_root / name / f"seed_{seed}_external_status.txt"
                status_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    status = run_external_baseline(
                        baseline,
                        dataset_name=config.get("run_mode", "full"),
                        output_path=status_path,
                        model_name=config["model"].get("backbone_name", ""),
                    )
                    print(status, flush=True)
                except Exception as exc:
                    print(f"[FAILED] external {name} seed={seed}: {exc}", flush=True)
        else:
            print(f"[WARN] Unknown type for {name}: {btype}", flush=True)


if __name__ == "__main__":
    main()
