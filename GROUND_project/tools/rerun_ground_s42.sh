#!/bin/bash
# Rerun ONLY ground seed 42 (val+test) on a fully-free GPU (avoids co-tenancy OOM).
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
CFG=configs/table2_full.yaml
LOG=outputs/table2_full/logs
gpu=$(bash tools/gpu_wait.sh "5 6 7 8 9" 44000)   # require near-empty GPU
{
  echo "[ground s42 RERUN] GPU $gpu START $(date)"
  CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
    --method ground --seed 42 --out_dir outputs/table2_full/results/ground --split val
  CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
    --method ground --seed 42 --out_dir outputs/table2_full/results/ground --split test
  echo "[ground s42 RERUN] DONE $(date)"
} > $LOG/rerun_ground_s42.log 2>&1
