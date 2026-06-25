#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
CFG=configs/table2_light.yaml; GPU=8; SEED=13
LOG=outputs/table2_light/logs; mkdir -p $LOG
{
  echo "[light s$SEED] GPU $GPU START $(date)"
  CUDA_VISIBLE_DEVICES=$GPU python tools/train_ground.py --config $CFG --seed $SEED --override model.gradient_checkpointing=true
  echo "[light s$SEED] TRAIN done $(date)"
  CUDA_VISIBLE_DEVICES=$GPU python tools/eval_one_seed.py --config $CFG --method ground --seed $SEED \
    --out_dir outputs/table2_light/results/ground --split test
  echo "[light s$SEED] TEST done $(date)"
} > $LOG/light_s${SEED}.log 2>&1
