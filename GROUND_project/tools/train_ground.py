#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from ground.config import ensure_dirs, load_yaml, override_config
from ground.trainer import train_ground
from ground.utils import set_proc_title


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--override", nargs="*", default=None)
    args = parser.parse_args()
    print("[proctitle]", set_proc_title(f"train-{Path(args.config).stem}-s{args.seed}"), flush=True)
    config = override_config(load_yaml(args.config), args.override)
    ensure_dirs(config)
    train_ground(config, seed=args.seed)


if __name__ == "__main__":
    main()
