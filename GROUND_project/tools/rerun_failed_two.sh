#!/bin/bash
# Rerun the two co-tenancy-OOM failures (ground s42, llava_next s100) SEQUENTIALLY on a
# single stably-idle pinned GPU. Sequential + pinned + stable-idle => zero co-tenancy.
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
CFG=configs/table2_full.yaml
LOG=outputs/table2_full/logs
QWEN_NEXT="llava-hf/llava-v1.6-mistral-7b-hf"

echo "### RERUN FAILED TWO (sequential, pinned) $(date) ###" > $LOG/rerun_two.log

# ---- 1) ground s42 (val+test) ----
gpu=$(bash tools/gpu_wait_stable.sh "5 6 7 8 9" 45000 4)
echo "[ground s42] pinned GPU $gpu START $(date)" >> $LOG/rerun_two.log
{
  CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
    --method ground --seed 42 --out_dir outputs/table2_full/results/ground --split val
  CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
    --method ground --seed 42 --out_dir outputs/table2_full/results/ground --split test
} > $LOG/rr_ground_s42.log 2>&1
echo "[ground s42] DONE $(date)" >> $LOG/rerun_two.log

# ---- 2) llava_next s100 (val+test) ----
gpu=$(bash tools/gpu_wait_stable.sh "5 6 7 8 9" 45000 4)
echo "[llava_next s100] pinned GPU $gpu START $(date)" >> $LOG/rerun_two.log
{
  CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
    --method backbone --seed 100 --out_dir outputs/table2_full/results/llava_next \
    --model_name $QWEN_NEXT --model_type llava_next --split val
  CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
    --method backbone --seed 100 --out_dir outputs/table2_full/results/llava_next \
    --model_name $QWEN_NEXT --model_type llava_next --split test
} > $LOG/rr_llava_next_s100.log 2>&1
echo "[llava_next s100] DONE $(date)" >> $LOG/rerun_two.log
echo "RERUN_TWO_COMPLETE $(date)" >> $LOG/rerun_two.log
