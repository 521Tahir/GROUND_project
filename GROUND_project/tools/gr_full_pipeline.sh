#!/bin/bash
# Full-dataset GROUND training + eval.  Usage: bash tools/gr_full_pipeline.sh <gpu_id> <seed>
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=$1
GPU=$1; SEED=$2

echo "======================================================"
echo " GROUND full-data training | seed=$SEED | GPU=$GPU"
echo " start: $(date)"
echo "======================================================"

python tools/train_ground.py --config configs/table2.yaml --seed $SEED \
  --override \
    data.max_train_samples_per_dataset=2000 \
    training.epochs=3 \
    training.learning_rate=1e-5 \
    model.gradient_checkpointing=false

echo "[$(date)] TRAIN done seed=$SEED"

rm -f outputs/table2/results/ground/seed_${SEED}_metrics.json
python tools/eval_one_seed.py \
  --config configs/table2.yaml \
  --method ground --seed $SEED \
  --out_dir outputs/table2/results/ground

echo "[$(date)] EVAL done seed=$SEED"
echo "PIPELINE_DONE seed=$SEED"
