#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate ground
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=6
export PYTORCH_ALLOC_CONF=expandable_segments:True
for seed in 13 42 100; do
  if [ -f outputs/table2/results/crd_only/seed_${seed}_metrics.json ]; then
    echo "[SKIP] crd_only seed=$seed"; continue; fi
  echo "[RUN] crd_only seed=$seed on GPU6"
  python tools/eval_one_seed.py --config configs/table2.yaml --method crd_only \
    --seed $seed --out_dir outputs/table2/results/crd_only \
    --model_name Qwen/Qwen2.5-VL-7B-Instruct --model_type qwen2_5_vl
done
echo "DONE crd_only gpu6"
