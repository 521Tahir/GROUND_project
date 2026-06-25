#!/usr/bin/env bash
# 5-fold CV on MuSLR: per fold, train GROUND (LoRA + modules) on 4 folds, then eval on
# the held-out fold with modules ON (ground) and OFF (backbone_ft). Folds run in parallel
# across GPUs. The held-out fold is NEVER seen in training -> leakage-free supervised est.
set -uo pipefail
cd /home/tahirahmad/GROUND_project
CFG=configs/muslr_kfold.yaml
export GROUND_KFOLD_N=5 GROUND_KFOLD_SEED=1234
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p outputs/muslr_kfold/results/ground outputs/muslr_kfold/results/backbone_ft

run_fold() {
  local k=$1 gpu=$2
  export CUDA_VISIBLE_DEVICES=$gpu GROUND_KFOLD_IDX=$k
  echo "[fold $k @gpu$gpu] TRAIN start $(date +%H:%M)"
  python tools/train_ground.py --config $CFG --seed $k \
      > outputs/muslr_kfold/log_train_f$k.txt 2>&1
  echo "[fold $k @gpu$gpu] EVAL ground"
  python tools/eval_one_seed.py --config $CFG --method ground --seed $k \
      --out_dir outputs/muslr_kfold/results/ground --split test \
      > outputs/muslr_kfold/log_eval_ground_f$k.txt 2>&1
  echo "[fold $k @gpu$gpu] EVAL backbone_ft"
  python tools/eval_one_seed.py --config $CFG --method backbone_ft --seed $k \
      --out_dir outputs/muslr_kfold/results/backbone_ft --split test \
      > outputs/muslr_kfold/log_eval_bb_f$k.txt 2>&1
  echo "[fold $k @gpu$gpu] DONE $(date +%H:%M)"
}

GPUS=(4 5 6 7)
# wave 1: folds 0-3 on the 4 GPUs
for k in 0 1 2 3; do
  ( run_fold $k ${GPUS[$k]} ) &
done
wait
# wave 2: fold 4 on gpu 4
( run_fold 4 4 ) &
wait
echo "ALL FOLDS DONE"
