#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate ground
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=$1
SEED=$2
rm -f outputs/table2/results/ground/seed_${SEED}_metrics.json
python tools/eval_one_seed.py --config configs/table2.yaml --method ground \
  --seed $SEED --out_dir outputs/table2/results/ground
echo "DONE ground seed=$SEED on GPU $1"
