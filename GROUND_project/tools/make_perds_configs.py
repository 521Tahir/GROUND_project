#!/usr/bin/env python
"""Generate per-dataset GROUND configs from configs/table2_full.yaml.

Each output config trains/evaluates ONE dataset only, with its own output_dir (so
checkpoints don't collide), the enriched ontology, and the shared enriched geometry.
This realizes the per-dataset LoRA protocol that eliminates cross-task forgetting.
"""
import copy, os, yaml

BASE = "configs/table2_full.yaml"
OUTDIR = "configs/perds"
ONT = "data/ontology/ground_ontology_enriched.json"
GEO = "outputs/table2_perds/geometry/geometry.pt"
ROOT = "outputs/table2_perds"

# small held-out pools -> more epochs; large pools -> fewer (avoid overfit)
EPOCHS = {"aokvqa": 3, "okvqa": 3, "scienceqa_img": 3, "gqa": 3,
          "mmmu": 6, "pope": 2, "muslr": 6}


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    base = yaml.safe_load(open(BASE))
    names = [d["name"] for d in base["data"]["datasets"]]
    for name in names:
        cfg = copy.deepcopy(base)
        cfg["ontology_path"] = ONT
        cfg["geometry_checkpoint"] = GEO
        cfg["output_dir"] = f"{ROOT}/{name}"
        cfg["data"]["datasets"] = [d for d in base["data"]["datasets"] if d["name"] == name]
        cfg["training"]["epochs"] = EPOCHS.get(name, 3)
        path = os.path.join(OUTDIR, f"{name}.yaml")
        yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
        print(f"wrote {path}  (epochs={cfg['training']['epochs']})")
    print(f"\nontology={ONT}\ngeometry={GEO}\nroot={ROOT}")


if __name__ == "__main__":
    main()
