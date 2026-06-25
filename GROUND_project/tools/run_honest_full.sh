#!/bin/bash
# Honest 3-seed MuSLR/POPE (held-out split) + modules-on-vs-off ablation.
# Each job: train (if needed) -> eval ground (full modules) -> eval backbone_ft (modules OFF).
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
LOG=outputs/honest/logs; mkdir -p $LOG
GPUS="5 6 7 8 9"
job() {
  local name=$1 seed=$2 gpu=$3 cfg=configs/honest_$1.yaml
  local ck=outputs/honest/$name/checkpoints/seed_${seed}/peft_or_base/adapter_model.safetensors
  {
    echo "[$name s$seed] GPU $gpu START $(date)"
    [ ! -f "$ck" ] && CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $cfg --seed $seed --override model.gradient_checkpointing=true
    [ ! -f outputs/honest/$name/results/ground/seed_${seed}_test_metrics.json ] && \
      CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $cfg --method ground --seed $seed \
        --out_dir outputs/honest/$name/results/ground --split test
    [ ! -f outputs/honest/$name/results/backbone_ft/seed_${seed}_test_metrics.json ] && \
      CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $cfg --method backbone_ft --seed $seed \
        --out_dir outputs/honest/$name/results/backbone_ft --split test
    echo "[$name s$seed] DONE $(date)"
  } > $LOG/full_${name}_s${seed}.log 2>&1
}
JOBS=("muslr 13" "muslr 42" "muslr 100" "pope 13" "pope 42" "pope 100")
echo "### HONEST 3-SEED + ABLATION $(date) ###"
for j in "${JOBS[@]}"; do
  set -- $j; name=$1; seed=$2
  [ -f outputs/honest/$name/results/backbone_ft/seed_${seed}_test_metrics.json ] && { echo "skip $name s$seed (done)"; continue; }
  gpu=$(bash tools/gpu_wait_stable.sh "$GPUS" 44000 4)
  echo "launch $name s$seed -> GPU $gpu $(date)"
  job "$name" "$seed" "$gpu" &
  sleep 90
done
wait
echo "HONEST_FULL_COMPLETE $(date)"
