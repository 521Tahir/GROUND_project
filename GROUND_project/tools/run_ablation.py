#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from ground.config import deep_set, ensure_dirs, load_yaml, save_yaml


ABLATIONS: List[Dict[str, Any]] = [
    {"name": "w_o_omp", "overrides": {"ground.enabled": True, "ground.loss_weights.ground": 0.0, "ground.eta_omp": 0.0}},
    {"name": "w_o_agca", "overrides": {"ground.lambda_agca": 0.0, "ground.enable_agca_patcher": False}},
    {"name": "w_o_crd", "overrides": {"ground.beta_crd": 0.0}},
    {"name": "backbone_lora", "overrides": {"ground.loss_weights.ground": 0.0, "ground.loss_weights.consistency": 0.0, "ground.beta_crd": 0.0, "ground.eta_omp": 0.0}},
    {"name": "euclidean_only", "overrides": {"ground.loss_weights.cone": 0.0, "ground.d_h": 1}},
    {"name": "hyperbolic_only", "overrides": {"ground.loss_weights.subsumption": 0.0, "ground.loss_weights.disjointness": 0.0, "ground.d_e": 1}},
    {"name": "product_full", "overrides": {}},
    {"name": "topk_1", "overrides": {"ground.top_k": 1}},
    {"name": "topk_16", "overrides": {"ground.top_k": 16}},
    {"name": "wordnet_only", "overrides": {"ontology_variant": "wordnet_only"}},
]


def apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    out = config
    for key, value in overrides.items():
        out = deep_set(out, key, value)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[13])
    parser.add_argument("--train", action="store_true", help="Actually run training/eval for each ablation. Default only writes configs and commands.")
    args = parser.parse_args()
    base = load_yaml(args.config)
    ensure_dirs(base)
    root = Path(base["output_dir"]) / "ablations"
    root.mkdir(parents=True, exist_ok=True)
    for ab in ABLATIONS:
        cfg = apply_overrides(base, ab["overrides"])
        cfg["output_dir"] = str(root / ab["name"])
        cfg_path = root / f"{ab['name']}.yaml"
        save_yaml(cfg, cfg_path)
        for seed in args.seeds:
            train_cmd = [sys.executable, "tools/train_ground.py", "--config", str(cfg_path), "--seed", str(seed)]
            eval_cmd = [sys.executable, "tools/evaluate.py", "--config", str(cfg_path), "--method", "ground", "--seed", str(seed)]
            print(" ".join(train_cmd), flush=True)
            print(" ".join(eval_cmd), flush=True)
            if args.train:
                subprocess.run(train_cmd, check=True)
                subprocess.run(eval_cmd, check=True)


if __name__ == "__main__":
    main()
