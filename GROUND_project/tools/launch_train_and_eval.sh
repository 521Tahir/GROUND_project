#!/bin/bash
# Launch DDP training across GPUs 5-9, then evaluate each trained checkpoint.
# Run from GROUND_project root.
set -e
cd /home/tahirahmad/GROUND_project

mkdir -p outputs/ground_v2_trained

export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=5,6,7,8,9
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200

for seed in 13 42 100; do
  out="outputs/ground_v2_trained/seed_${seed}"
  final_ckpt="${out}/final"
  log="outputs/ground_v2_trained/log_train_s${seed}.txt"

  if [ -d "$final_ckpt" ]; then
    echo "[SKIP] Training seed=$seed — checkpoint exists at $final_ckpt"
  else
    echo "[TRAIN] seed=$seed → $out"
    accelerate launch \
        --num_processes=5 \
        --main_process_port=29500 \
        tools/train_ground_v2_ddp.py \
        --seed $seed \
        --out "$out" \
        --max-per-ds 2000 \
        --lr 2e-4 \
        --grad-accum 8 \
        --log-every 10 \
        >> "$log" 2>&1
    echo "[DONE] Training seed=$seed"
  fi

  # --- Evaluate trained checkpoint on all 7 datasets ---
  for ds in pope aokvqa okvqa gqa scienceqa mmmu muslr; do
    out_json="outputs/ground_v2_trained/${ds}_s${seed}.json"
    if [ -f "$out_json" ]; then
      echo "[SKIP] Eval $ds seed=$seed"
      continue
    fi
    echo "[EVAL] $ds seed=$seed with trained checkpoint"
    CUDA_VISIBLE_DEVICES=5 \
    python tools/eval_ground_v2.py \
        --dataset $ds --seed $seed \
        --checkpoint "$final_ckpt" \
        --max-samples 600 \
        --max-new-tokens 32 \
        --out "$out_json" \
        >> "outputs/ground_v2_trained/log_eval_${ds}_s${seed}.txt" 2>&1
    echo "[DONE] $ds seed=$seed"
  done
done

echo "=== All training and evaluation complete ==="
