#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate ground
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=$1
SEED=$2
echo "[RETRAIN] seed=$SEED on GPU $1 starting $(date)"
python tools/train_ground.py --config configs/table2.yaml --seed $SEED
echo "[RETRAIN] DONE seed=$SEED on GPU $1 $(date)"
