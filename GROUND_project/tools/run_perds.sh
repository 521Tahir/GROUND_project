#!/bin/bash
# Per-dataset GROUND: train a separate LoRA per (dataset, seed) on its own train split
# (offset past the eval/test window -> no leakage), then eval val+test. One job per
# stably-idle GPU (train+eval sequential on the same pinned GPU -> zero co-tenancy).
# Usage: bash tools/run_perds.sh "aokvqa okvqa scienceqa_img gqa mmmu pope muslr" "13 42 100"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
DATASETS="${1:-aokvqa okvqa scienceqa_img gqa mmmu pope muslr}"
SEEDS="${2:-13 42 100}"
GPUS="5 6 7 8 9"
LOG=outputs/table2_perds/logs
mkdir -p $LOG

job() {
  local ds=$1 seed=$2 gpu=$3
  local cfg=configs/perds/${ds}.yaml
  local odir=outputs/table2_perds/${ds}/results/ground
  {
    echo "[$ds s$seed] GPU $gpu START $(date)"
    # skip train if checkpoint already present
    if [ ! -f outputs/table2_perds/${ds}/checkpoints/seed_${seed}/peft_or_base/adapter_model.safetensors ]; then
      CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $cfg --seed $seed \
        --override model.gradient_checkpointing=true
      echo "[$ds s$seed] TRAIN done $(date)"
    else
      echo "[$ds s$seed] TRAIN skip (ckpt exists) $(date)"
    fi
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $cfg \
      --method ground --seed $seed --out_dir $odir --split val
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $cfg \
      --method ground --seed $seed --out_dir $odir --split test
    echo "[$ds s$seed] DONE $(date)"
  } > $LOG/perds_${ds}_s${seed}.log 2>&1
}

echo "### PER-DATASET GROUND $(date) ###"
for seed in $SEEDS; do
  for ds in $DATASETS; do
    [ -f outputs/table2_perds/${ds}/results/ground/seed_${seed}_test_metrics.json ] && { echo "skip $ds s$seed (done)"; continue; }
    gpu=$(bash tools/gpu_wait_stable.sh "$GPUS" 45000 4)
    echo "launch $ds seed=$seed -> GPU $gpu $(date)"
    job "$ds" "$seed" "$gpu" &
    sleep 90   # let train allocate before next stable-idle probe
  done
done
wait
echo "### per-dataset done; merging + aggregating $(date) ###"
python tools/merge_perds.py
echo "PERDS_COMPLETE $(date)"
