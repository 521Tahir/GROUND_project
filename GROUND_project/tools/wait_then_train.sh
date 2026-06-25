#!/bin/bash
# Wait for MuSLR evals to finish then launch DDP training.
# Run: nohup bash tools/wait_then_train.sh >> outputs/ground_v2_trained/wait_then_train.log 2>&1 &
cd /home/tahirahmad/GROUND_project
mkdir -p outputs/ground_v2_trained

echo "[$(date)] Waiting for MuSLR evals to finish..."

# Wait until all expected MuSLR json files exist
required=(
  "outputs/ground_v2/muslr_s13.json"
  "outputs/ground_v2/muslr_s42.json"
  "outputs/ground_v2/muslr_s100.json"
)

while true; do
  all_done=true
  for f in "${required[@]}"; do
    if [ ! -f "$f" ]; then
      all_done=false
      break
    fi
  done
  if $all_done; then
    echo "[$(date)] All MuSLR evals done."
    break
  fi
  sleep 60
done

# Wait for eval Python processes to fully exit and release GPU memory
echo "[$(date)] Waiting 60s for GPU memory to free..."
sleep 60

# Check GPU memory
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader | grep -E "^ *[5-9],"

echo "[$(date)] Launching DDP training seed=13..."

export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=5,6,7,8,9
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
export NCCL_TIMEOUT=7200

mkdir -p outputs/ground_v2_trained

# Seed 13
accelerate launch \
    --num_processes=5 \
    --main_process_port=29500 \
    tools/train_ground_v2_ddp.py \
    --seed 13 \
    --out outputs/ground_v2_trained/seed_13 \
    --max-per-ds 2000 \
    --lr 2e-4 \
    --grad-accum 8 \
    --log-every 10 \
    >> outputs/ground_v2_trained/log_train_s13.txt 2>&1

echo "[$(date)] Training seed=13 done."

# Seed 42
accelerate launch \
    --num_processes=5 \
    --main_process_port=29500 \
    tools/train_ground_v2_ddp.py \
    --seed 42 \
    --out outputs/ground_v2_trained/seed_42 \
    --max-per-ds 2000 \
    --lr 2e-4 \
    --grad-accum 8 \
    --log-every 10 \
    >> outputs/ground_v2_trained/log_train_s42.txt 2>&1

echo "[$(date)] Training seed=42 done."

# Seed 100
accelerate launch \
    --num_processes=5 \
    --main_process_port=29500 \
    tools/train_ground_v2_ddp.py \
    --seed 100 \
    --out outputs/ground_v2_trained/seed_100 \
    --max-per-ds 2000 \
    --lr 2e-4 \
    --grad-accum 8 \
    --log-every 10 \
    >> outputs/ground_v2_trained/log_train_s100.txt 2>&1

echo "[$(date)] All training complete. Now evaluating trained models..."

# Eval all 3 trained seeds on all 7 datasets (GPU 5 only to avoid conflicts)
for seed in 13 42 100; do
  final_ckpt="outputs/ground_v2_trained/seed_${seed}/final"
  if [ ! -d "$final_ckpt" ]; then
    echo "[$(date)] WARNING: No checkpoint at $final_ckpt"
    continue
  fi
  for ds in pope aokvqa okvqa gqa scienceqa mmmu muslr; do
    out_json="outputs/ground_v2_trained/${ds}_s${seed}.json"
    if [ -f "$out_json" ]; then
      echo "[SKIP] $ds s$seed already evaluated"
      continue
    fi
    echo "[$(date)] Evaluating $ds seed=$seed with trained checkpoint..."
    CUDA_VISIBLE_DEVICES=5 PYTORCH_ALLOC_CONF=expandable_segments:True \
    python tools/eval_ground_v2.py \
        --dataset $ds --seed $seed \
        --checkpoint "$final_ckpt" \
        --max-samples 600 \
        --max-new-tokens 32 \
        --out "$out_json" \
        >> "outputs/ground_v2_trained/log_eval_${ds}_s${seed}.txt" 2>&1
    echo "[$(date)] Done: $ds seed=$seed"
  done
done

echo "[$(date)] ALL DONE."
