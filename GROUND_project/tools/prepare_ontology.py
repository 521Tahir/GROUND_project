#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, List

from ground.config import ensure_dirs, load_yaml, override_config
from ground.data import HFDatasetWrapper, standardize_record
from ground.ontology import add_conceptnet_axioms, add_visual_genome_schema, add_wordnet_axioms, build_minimal_ontology
from ground.utils import rank0_print, safe_str


def collect_texts(config: dict, mode: str) -> List[str]:
    data_cfg = config.get("data", {})
    max_samples = data_cfg.get("max_train_samples_per_dataset") if mode == "small" else None
    if mode == "full" and max_samples is None:
        # Ontology construction does not need to scan every image row to be useful.
        max_samples = 5000
    texts: List[str] = []
    for recipe in data_cfg.get("datasets", []):
        split = recipe.get("split_train") or recipe.get("split_eval")
        if not split:
            continue
        try:
            ds = HFDatasetWrapper(recipe, split=split, max_samples=max_samples, cache_dir=config.get("cache_dir"), streaming=bool(data_cfg.get("streaming", False)))
        except Exception as exc:
            rank0_print(f"[WARN] ontology text collection skipped {recipe.get('name')}: {exc}")
            continue
        for i in range(len(ds)):
            try:
                sample = ds[i]
                texts.append(" ".join([sample.prompt, sample.answer, safe_str(sample.choices)]))
            except Exception:
                continue
    return texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["small", "full"], default="small")
    parser.add_argument("--max_concepts", type=int, default=None)
    parser.add_argument("--conceptnet_assertions", default=None, help="Optional local ConceptNet assertions TSV/TSV.GZ path")
    parser.add_argument("--visual_genome_schema", default=None, help="Optional local VG schema JSON path")
    parser.add_argument("--override", nargs="*", default=None)
    args = parser.parse_args()
    config = override_config(load_yaml(args.config), args.override)
    ensure_dirs(config)
    texts = collect_texts(config, args.mode)
    max_concepts = args.max_concepts or (2000 if args.mode == "small" else 10000)
    store = build_minimal_ontology(texts, max_concepts=max_concepts)
    store = add_wordnet_axioms(store)
    store = add_conceptnet_axioms(store, args.conceptnet_assertions)
    store = add_visual_genome_schema(store, args.visual_genome_schema)
    path = Path(config["ontology_path"])
    store.save(path)
    rank0_print(f"Saved ontology: {path}")
    rank0_print(f"Concepts={len(store.concepts)} roles={len(store.roles)} axioms={len(store.axioms)}")


if __name__ == "__main__":
    main()
