#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
CFG=configs/table2_best.yaml; LOG=outputs/table2_best/logs; mkdir -p $LOG
declare -A GPU=( [13]=5 [42]=6 [100]=7 )
work() {
  local seed=$1 gpu=${GPU[$1]}
  {
    echo "[best s$seed] GPU $gpu START $(date)"
    [ ! -f outputs/table2_best/checkpoints/seed_${seed}/peft_or_base/adapter_model.safetensors ] && \
      CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $CFG --seed $seed --override model.gradient_checkpointing=true
    echo "[best s$seed] TRAIN done $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG --method ground --seed $seed \
      --out_dir outputs/table2_best/results/ground --split val
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG --method ground --seed $seed \
      --out_dir outputs/table2_best/results/ground --split test
    echo "[best s$seed] DONE $(date)"
  } > $LOG/best_s${seed}.log 2>&1
}
echo "### BEST GROUND (KL+OMP+cons) $(date) ###"
for s in 13 42 100; do work $s & sleep 8; done
wait
echo "BEST_COMPLETE $(date)"
