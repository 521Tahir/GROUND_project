#!/usr/bin/env python
from __future__ import annotations

import argparse

from ground.config import ensure_dirs, load_yaml, override_config
from ground.ontology import OntologyStore
from ground.trainer import train_geometry_prior


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--override", nargs="*", default=None)
    args = parser.parse_args()
    config = override_config(load_yaml(args.config), args.override)
    ensure_dirs(config)
    ontology = OntologyStore.load(config["ontology_path"])
    train_geometry_prior(config, ontology, seed=args.seed)


if __name__ == "__main__":
    main()
