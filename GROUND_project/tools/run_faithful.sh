#!/bin/bash
# Faithful GROUND: per-layer OMP + ℒcons + clean ontology. Worker-pool: seed->GPU,
# each owns its GPU (train all 7 datasets, then eval val+test). No co-tenancy.
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
CFG=configs/table2_faithful.yaml; LOG=outputs/table2_faithful/logs; mkdir -p $LOG
declare -A GPU=( [13]=8 [42]=9 [100]=8 )   # seed100 queues behind seed13 on GPU8
worker_seed() {
  local seed=$1 gpu=${GPU[$1]}
  {
    echo "[faithful s$seed] GPU $gpu START $(date)"
    [ ! -f outputs/table2_faithful/checkpoints/seed_${seed}/peft_or_base/adapter_model.safetensors ] && \
      CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $CFG --seed $seed --override model.gradient_checkpointing=true
    echo "[faithful s$seed] TRAIN done $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG --method ground --seed $seed \
      --out_dir outputs/table2_faithful/results/ground --split val
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG --method ground --seed $seed \
      --out_dir outputs/table2_faithful/results/ground --split test
    echo "[faithful s$seed] DONE $(date)"
  } > $LOG/faithful_s${seed}.log 2>&1
}
echo "### FAITHFUL GROUND $(date) ###"
worker_seed 13 &
worker_seed 42 &
wait    # then seed 100 on GPU8
worker_seed 100 &
wait
echo "FAITHFUL_COMPLETE $(date)"
