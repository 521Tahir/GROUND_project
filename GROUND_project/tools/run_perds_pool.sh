#!/bin/bash
# Per-dataset GROUND via a fixed WORKER POOL: one worker per GPU (5-9), each owns its
# GPU exclusively and processes its assigned (dataset,seed) jobs STRICTLY SEQUENTIALLY
# (train -> eval val -> eval test). Only one python runs on a GPU at any time => zero
# co-tenancy (fixes the train->eval gap OOM). Reuses existing checkpoints (skips train).
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
LOG=outputs/table2_perds/logs
mkdir -p $LOG

GPUS=(5 6 7 8 9)
DATASETS=(aokvqa okvqa scienceqa_img gqa mmmu pope muslr)
SEEDS=(13 42 100)

# Build job list (seed-major), then round-robin across workers.
jobs=()
for s in "${SEEDS[@]}"; do for d in "${DATASETS[@]}"; do jobs+=("$d:$s"); done; done
N=${#jobs[@]}

process_one() {
  local ds=$1 seed=$2 gpu=$3
  local cfg=configs/perds/${ds}.yaml
  local odir=outputs/table2_perds/${ds}/results/ground
  local ckpt=outputs/table2_perds/${ds}/checkpoints/seed_${seed}/peft_or_base/adapter_model.safetensors
  echo "[$ds s$seed] GPU $gpu START $(date)"
  if [ ! -f "$ckpt" ]; then
    CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $cfg --seed $seed \
      --override model.gradient_checkpointing=true && echo "[$ds s$seed] TRAIN done $(date)"
  else
    echo "[$ds s$seed] TRAIN skip (ckpt exists)"
  fi
  CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $cfg \
    --method ground --seed $seed --out_dir $odir --split val  && echo "[$ds s$seed] VAL done $(date)"
  CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $cfg \
    --method ground --seed $seed --out_dir $odir --split test && echo "[$ds s$seed] TEST done $(date)"
}

worker() {
  local gpu=$1 widx=$2
  {
    echo "=== worker GPU $gpu START $(date) ==="
    for (( k=widx; k<N; k+=5 )); do
      local j=${jobs[$k]}; local ds=${j%:*}; local seed=${j#*:}
      if [ -f outputs/table2_perds/${ds}/results/ground/seed_${seed}_test_metrics.json ]; then
        echo "[$ds s$seed] skip (test done)"; continue
      fi
      process_one "$ds" "$seed" "$gpu"
    done
    echo "=== worker GPU $gpu DONE $(date) ==="
  } > $LOG/worker_gpu${gpu}.log 2>&1
}

echo "### PER-DATASET POOL ($N jobs, 5 workers) $(date) ###"
for i in 0 1 2 3 4; do
  worker "${GPUS[$i]}" "$i" &
  sleep 5
done
wait
echo "### all workers done; merging + aggregating $(date) ###"
python tools/merge_perds.py
echo "PERDS_POOL_COMPLETE $(date)"
