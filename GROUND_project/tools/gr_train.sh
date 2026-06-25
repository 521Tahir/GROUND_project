#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate ground
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=$1
echo "[GRTRAIN] seed=$2 GPU$1 start $(date)"
python tools/train_ground.py --config configs/table2.yaml --seed $2 \
  --override data.max_train_samples_per_dataset=128 training.epochs=1 model.gradient_checkpointing=false
echo "[GRTRAIN] DONE seed=$2 GPU$1 $(date)"
