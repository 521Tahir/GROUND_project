#!/usr/bin/env python
"""Generate one config per dataset for per-dataset experiments."""
import yaml, copy, argparse
from pathlib import Path

DATASETS = {
    "aokvqa": {
        "hf_id": "HuggingFaceM4/A-OKVQA", "task_type": "vqa",
        "split_train": "train", "split_eval": "validation",
        "image_fields": ["image"], "question_fields": ["question"],
        "answer_fields": ["direct_answers","answer","correct_choice_idx"],
        "choices_fields": ["choices"], "trust_remote_code": False,
    },
    "okvqa": {
        "hf_id": "Multimodal-Fatima/OK-VQA_train", "task_type": "vqa",
        "split_train": "train", "split_eval": "train",
        "image_fields": ["image"], "question_fields": ["question"],
        "answer_fields": ["answers","answer"], "choices_fields": [],
        "trust_remote_code": False,
    },
    "scienceqa_img": {
        "hf_id": "lmms-lab/ScienceQA-IMG", "task_type": "multiple_choice",
        "split_train": "train", "split_eval": "test",
        "image_fields": ["image"], "question_fields": ["question"],
        "answer_fields": ["answer"], "choices_fields": ["choices"],
        "trust_remote_code": False,
    },
    "gqa": {
        "hf_id": "vikhyatk/gqa", "task_type": "vqa",
        "split_train": "train_balanced", "split_eval": "val_balanced",
        "image_fields": ["image"], "question_fields": ["question"],
        "answer_fields": ["answer","fullAnswer"], "choices_fields": [],
        "trust_remote_code": False,
    },
    "mmmu": {
        "hf_id": "lmms-lab/MMMU", "task_type": "multiple_choice",
        "split_train": "validation", "split_eval": "validation",
        "image_fields": ["image","image_1","images"], "question_fields": ["question","Question"],
        "answer_fields": ["answer","answer_text","correct_answer"],
        "choices_fields": ["options","choices"], "trust_remote_code": False,
    },
    "pope": {
        "hf_id": "lmms-lab/POPE", "task_type": "yes_no",
        "split_train": "test", "split_eval": "test",
        "image_fields": ["image"], "question_fields": ["question"],
        "answer_fields": ["answer","label"], "choices_fields": [],
        "trust_remote_code": False,
    },
    "muslr": {
        "hf_id": "Aiden0526/MuSLR", "task_type": "symbolic",
        "split_train": "train", "split_eval": "test",
        "image_fields": ["image","images"], "question_fields": ["question","query","text"],
        "answer_fields": ["answer","label"], "choices_fields": ["choices","options"],
        "trust_remote_code": False,
    },
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", default="configs/small.yaml")
    parser.add_argument("--out_dir",     default="configs/per_dataset")
    parser.add_argument("--train_samples", type=int, default=512)
    parser.add_argument("--eval_samples",  type=int, default=128)
    parser.add_argument("--epochs",        type=int, default=2)
    args = parser.parse_args()

    with open(args.base_config) as f:
        base = yaml.safe_load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name, ds_cfg in DATASETS.items():
        cfg = copy.deepcopy(base)
        cfg["run_mode"]        = f"perdataset_{ds_name}"
        cfg["output_dir"]      = f"outputs/perdataset/{ds_name}"
        cfg["ontology_path"]   = "data/ontology/ground_ontology_small.json"
        cfg["geometry_checkpoint"] = f"outputs/perdataset/{ds_name}/geometry/geometry.pt"

        cfg["data"]["max_train_samples_per_dataset"] = args.train_samples
        cfg["data"]["max_eval_samples_per_dataset"]  = args.eval_samples
        cfg["data"]["datasets"] = [{**ds_cfg, "name": ds_name}]

        cfg["training"]["epochs"]  = args.epochs
        cfg["training"]["seeds"]   = [13, 42, 100]

        out_path = out_dir / f"{ds_name}.yaml"
        with open(out_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"  Written: {out_path}")

if __name__ == "__main__":
    main()
