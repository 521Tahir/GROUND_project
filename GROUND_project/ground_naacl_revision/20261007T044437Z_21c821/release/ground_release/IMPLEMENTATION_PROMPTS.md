# Prompts and commands for the two-stage GROUND experiment

## Small-data development prompt

Use this prompt when you want a coding agent or teammate to run the fast validation experiment exactly before full training:

> Implement and run GROUND exactly as specified: ontology compilation into Euclidean boxes plus Poincare cones, OMP, AGCA module, CRD logits processor, LoRA on the selected MLLM backbone, and evaluation on all proposal datasets. Use `configs/small.yaml`, limit each train dataset to 256 examples and each eval dataset to 128 examples, run five seeds `{13,21,42,87,100}`, use only GPUs `5,6,7,8,9` via `CUDA_VISIBLE_DEVICES=5,6,7,8,9`, use DeepSpeed ZeRO-2 through `configs/accelerate_deepspeed_zero2.yaml`, and save all predictions/metrics under `outputs/small`. Do not modify the methodology; only fix environment-specific dataset field names or model checkpoint names if the upstream repository changed. After training, run GROUND, backbone, ontology-RAG, CRD-only, and all external baselines whose official repositories exist under `external/`. Aggregate mean/std and OCR.

Commands:

```bash
bash scripts/01_prepare_ontology_small.sh
bash scripts/02_train_ground_small.sh
bash scripts/03_eval_ground_small.sh
bash scripts/04_run_baselines_small.sh
python tools/aggregate_results.py --results_dir outputs/small/results --ontology data/ontology/ground_ontology_small.json --out outputs/small/summary.json
```

## Full-data experiment prompt

Use this prompt after the small-data results show that GROUND is stable and better than the backbone/best local baseline:

> Run the full GROUND experimental protocol with all public datasets and all configured baselines. Use `configs/full.yaml`, do not subsample the datasets except for ontology text scanning, run five seeds `{13,21,42,87,100}`, use the Qwen2.5-VL 7B backbone by default with frozen backbone + LoRA rank 16, train OMP/AGCA/CRD geometry modules, use DeepSpeed ZeRO-2 on GPUs `5,6,7,8,9`, and save all checkpoints under `outputs/full/checkpoints`. Evaluate A-OKVQA, OK-VQA, ScienceQA-IMG, GQA, MMMU, POPE, MMHal-Bench, and MuSLR. Run local baselines and exact external baselines if their official repos are present. Run all ablation configs listed in `tools/run_ablation.py`. Aggregate mean, standard deviation, OCR, POPE F1, and dataset-level accuracy.

Commands:

```bash
bash scripts/01_prepare_ontology_full.sh
bash scripts/02_train_ground_full.sh
bash scripts/03_eval_ground_full.sh
bash scripts/04_run_baselines_full.sh
bash scripts/05_run_ablation_full.sh
python tools/aggregate_results.py --results_dir outputs/full/results --ontology data/ontology/ground_ontology_full.json --out outputs/full/summary.json
```

## GPU launch pattern

```bash
CUDA_VISIBLE_DEVICES=5,6,7,8,9 accelerate launch \
  --config_file configs/accelerate_deepspeed_zero2.yaml \
  tools/train_ground.py --config configs/full.yaml --seed 13
```

Inside the process, CUDA devices are remapped to local ranks `0..4`; the physical devices are still GPUs `5..9`.
