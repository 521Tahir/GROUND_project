#!/bin/bash
# run_baseline_seeds.sh — run one GPU's queue of baseline seed-reruns.
# Usage: bash tools/run_baseline_seeds.sh <gpu> "method:model:type:seed" ...
# method ∈ {backbone, ontology_rag, crd_only, spin, vcd}; out dir derived
# from the display name passed as 5th field.
cd "$(dirname "$0")/.."
GPU=$1; shift
LOGDIR=/ceph_data/tahirahmad/GROUND/logs
OUTROOT=outputs/table2_seeds/results
for spec in "$@"; do
  IFS='|' read -r name method model mtype seed <<< "$spec"
  out="$OUTROOT/$name"
  mkdir -p "$out"
  log="$LOGDIR/t2seed_${name}_s${seed}.log"
  echo "[gpu$GPU] $name seed=$seed → $log"
  CUDA_VISIBLE_DEVICES=$GPU GROUND_EVAL_SUBSET_SEED=$seed \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    python tools/eval_one_seed.py \
      --config configs/table2_full.yaml \
      --method "$method" --seed "$seed" \
      --out_dir "$out" \
      --model_name "$model" --model_type "$mtype" \
      --split test \
      > "$log" 2>&1
  echo "[gpu$GPU] $name seed=$seed exit=$?"
done
echo "[gpu$GPU] QUEUE DONE"
