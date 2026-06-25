#!/bin/bash
# Run GROUND v2 across all datasets and 3 seeds on available GPUs 5-9.
# Loads model ONCE per GPU to minimize memory pressure.

set -e
cd /home/tahirahmad/GROUND_project

GPU=${1:-5}   # default GPU 5 (most free)
echo "[launch] Using GPU $GPU"

mkdir -p outputs/ground_v2

for seed in 13 42 100; do
  for ds in pope aokvqa okvqa gqa scienceqa mmmu muslr; do
    out="outputs/ground_v2/${ds}_s${seed}.json"
    if [ -f "$out" ]; then
      echo "[SKIP] $ds seed=$seed already done"
      continue
    fi
    echo "[run] $ds seed=$seed → $out"
    CUDA_VISIBLE_DEVICES=$GPU \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    python tools/eval_ground_v2.py \
        --dataset $ds --seed $seed \
        --max-samples 600 --alpha 1.0 \
        --max-new-tokens 24 \
        --out "$out" \
        2>&1 | tee -a "outputs/ground_v2/log_${ds}_s${seed}.txt"
    echo "[done] $ds seed=$seed"
  done
done

echo "=== All done ==="
