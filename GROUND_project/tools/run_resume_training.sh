#!/usr/bin/env bash
set -euo pipefail
LOG_BASE="/ceph_data/tahirahmad/GROUND/logs"
mkdir -p "$LOG_BASE"

cd /home/tahirahmad/GROUND_project

# Seed 13: stages 3-6 on GPUs 5,6
CUDA_VISIBLE_DEVICES=5,6 torchrun \
    --nproc_per_node=2 --master_port=29812 \
    tools/train_ground_multistage.py \
    --config configs/ground_v2_improved.yaml \
    --seed 13 \
    --stage 3,4,5,6 \
    > "$LOG_BASE/resume_s13.log" 2>&1 &
PID13=$!
echo "Seed 13 PID=$PID13  GPUs=5,6  stages=3-6"

# Seed 42: stages 3-6 on GPUs 7,8
CUDA_VISIBLE_DEVICES=7,8 torchrun \
    --nproc_per_node=2 --master_port=29813 \
    tools/train_ground_multistage.py \
    --config configs/ground_v2_improved.yaml \
    --seed 42 \
    --stage 3,4,5,6 \
    > "$LOG_BASE/resume_s42.log" 2>&1 &
PID42=$!
echo "Seed 42 PID=$PID42  GPUs=7,8  stages=3-6"

# Seed 100: stages 5-6 on GPU 9 (single)
CUDA_VISIBLE_DEVICES=9 python \
    tools/train_ground_multistage.py \
    --config configs/ground_v2_improved.yaml \
    --seed 100 \
    --stage 5,6 \
    > "$LOG_BASE/resume_s100.log" 2>&1 &
PID100=$!
echo "Seed 100 PID=$PID100  GPU=9  stages=5-6"

echo "All launched. Logs in $LOG_BASE"
echo "PIDs: $PID13 $PID42 $PID100" > "$LOG_BASE/resume_pids.txt"
cat "$LOG_BASE/resume_pids.txt"

wait $PID13 $PID42 $PID100
echo "All training complete."
