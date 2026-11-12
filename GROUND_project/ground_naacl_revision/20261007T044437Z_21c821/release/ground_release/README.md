# GROUND: Geometric Region-constrained Ontological Understanding for MLLMs

This repository is a runnable research codebase for the proposal **GROUND — Geometric Region-constrained Ontological Understanding for multimodal Neural Decoding**. It implements the project layout requested in the proposal: ontology compilation, GROUND modules (OMP, AGCA, CRD), VQA-style public dataset loading, baseline runners, five-seed experiments, small-data smoke runs, full-data runs, and multi-GPU launch scripts pinned to GPUs `5,6,7,8,9`.

## Important reproducibility note

No software can force continuous 95–100% GPU use under all server conditions. Utilization depends on model size, GPU type, batch size, storage speed, image decoding, dataloader workers, network/cache misses, and other jobs. The provided scripts are configured to maximize utilization with DeepSpeed ZeRO-2, bf16, gradient accumulation, pinned-memory dataloaders, persistent workers, prefetching, gradient checkpointing, and explicit `CUDA_VISIBLE_DEVICES=5,6,7,8,9`.

## Project structure

```text
configs/              small/full/deepspeed/baseline configs
scripts/              one-command launch scripts for small/full/all baselines
src/ground/           core implementation
tools/                CLI entry points
external/             optional official baseline repository adapters
tests/                light syntax/unit tests
```

## Install

```bash
cd GROUND_project
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
# Qwen2.5-VL often needs the latest Transformers build on new servers:
pip install -U 'git+https://github.com/huggingface/transformers' accelerate
```

Set cache directories on fast local storage if available:

```bash
export HF_HOME=/fastssd/hf_cache
export HF_DATASETS_CACHE=/fastssd/hf_datasets
export TORCH_HOME=/fastssd/torch_cache
```

## Small-data run first

The small run uses limited examples per dataset and one epoch. It is meant to validate code, GPU launch, memory, data fields, and whether GROUND beats the backbone on the development subset before spending full compute.

```bash
bash scripts/01_prepare_ontology_small.sh
bash scripts/02_train_ground_small.sh
bash scripts/03_eval_ground_small.sh
bash scripts/04_run_baselines_small.sh
python tools/aggregate_results.py --results_dir outputs/small/results --out outputs/small/summary.json
```

## Full-data run on GPUs 5,6,7,8,9

```bash
bash scripts/01_prepare_ontology_full.sh
bash scripts/02_train_ground_full.sh
bash scripts/03_eval_ground_full.sh
bash scripts/04_run_baselines_full.sh
bash scripts/05_run_ablation_full.sh
python tools/aggregate_results.py --results_dir outputs/full/results --out outputs/full/summary.json
```

## Single command examples

Small training for one seed:

```bash
CUDA_VISIBLE_DEVICES=5,6,7,8,9 accelerate launch \
  --config_file configs/accelerate_deepspeed_zero2.yaml \
  tools/train_ground.py --config configs/small.yaml --seed 13
```

Full training for one seed:

```bash
CUDA_VISIBLE_DEVICES=5,6,7,8,9 accelerate launch \
  --config_file configs/accelerate_deepspeed_zero2.yaml \
  tools/train_ground.py --config configs/full.yaml --seed 13
```

Monitor GPU use:

```bash
bash scripts/monitor_gpu.sh
```

## Dataset coverage

The config includes these proposal datasets:

- A-OKVQA: `HuggingFaceM4/A-OKVQA`
- OK-VQA: `HuggingFaceM4/OK-VQA`
- ScienceQA image split: `lmms-lab/ScienceQA-IMG`
- GQA: `vikhyatk/gqa` by default, with `lmms-lab/GQA` available but large
- MMMU validation: `lmms-lab/MMMU`
- POPE: `lmms-lab/POPE`
- MMHal-Bench: `Shengcao1006/MMHal-Bench`
- MuSLR: `Aiden0526/MuSLR`

Some Hugging Face datasets change field names or require `trust_remote_code=True`. The loader is defensive and lets you override fields in YAML.

## Baseline coverage

Local executable baselines:

- Backbone-only: LLaVA/Qwen/InternVL/mPLUG checkpoints supported through Hugging Face when available.
- KG/Ontology-RAG prompt baseline.
- CRD-only, OMP-only, AGCA/ontology-loss ablation variants.
- VCD/OPERA/SPIN-compatible decoding wrappers and hooks where the local model exposes the required attentions.

External exact baselines:

- SPIN official repo can be cloned into `external/spin`.
- LogiCAM/MuSLR official repo can be cloned into `external/MuSLR`.
- MR-MKG can be cloned into `external/Code-MR-MKG`.
- Concept-RuleNet code is not always distributed as an installable package; this repo provides a command adapter slot.

Run:

```bash
bash scripts/clone_external_baselines.sh
```

If an external repo is not present, `tools/run_baselines.py` reports the baseline as `skipped_external_missing` rather than silently faking exact results.

## Notes on exact architecture

The GROUND modules implement the proposal equations in a model-agnostic way:

- OMP: top-k concept routing, product-manifold projection, proximal gradient correction, residual injection.
- AGCA: ontology-gated attention module with overlap/disjointness/cone compatibility.
- CRD: Hugging Face `LogitsProcessor` that exponentially penalizes ontology-violating next-token concepts.

For Hugging Face decoder-only VLMs that interleave visual tokens inside self-attention rather than exposing a clean cross-attention module, AGCA is implemented as a reusable attention layer plus an optional patcher. The default training path uses OMP + geometry/consistency losses + CRD. Use `ground.enable_agca_patcher: true` only after confirming the exact attention module names for your checkpoint.

## Smoke tests

```bash
python -m compileall src tools tests
python tools/smoke_test.py
pytest -q tests || true
```
