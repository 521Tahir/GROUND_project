#!/bin/bash
# launch_rigorous.sh — Launch rigorous training (Steps 2-7) on GPUs 5,6,7.
# GPU 5 → seed 13, GPU 6 → seed 42, GPU 7 → seed 100
# Only use GPUs 5,6,7,8,9 if free. Never GPUs 0-4.
set -e

LOG=/ceph_data/tahirahmad/GROUND/logs
mkdir -p "$LOG"

echo "=== Launching rigorous training ==="
echo "GPU 5 → seed 13"
echo "GPU 6 → seed 42"
echo "GPU 7 → seed 100"

CUDA_VISIBLE_DEVICES=5 python tools/train_rigorous.py \
    --seed 13 --gpu 0 --steps 600 --lr 3e-5 --batch 2 --lambda-crd 0.2 \
    > "$LOG/rigorous_s13.log" 2>&1 &
PID13=$!
echo "seed=13 PID=$PID13"

CUDA_VISIBLE_DEVICES=6 python tools/train_rigorous.py \
    --seed 42 --gpu 0 --steps 600 --lr 3e-5 --batch 2 --lambda-crd 0.2 \
    > "$LOG/rigorous_s42.log" 2>&1 &
PID42=$!
echo "seed=42 PID=$PID42"

CUDA_VISIBLE_DEVICES=7 python tools/train_rigorous.py \
    --seed 100 --gpu 0 --steps 600 --lr 3e-5 --batch 2 --lambda-crd 0.2 \
    > "$LOG/rigorous_s100.log" 2>&1 &
PID100=$!
echo "seed=100 PID=$PID100"

echo ""
echo "Training PIDs: $PID13 $PID42 $PID100"
echo "Logs: $LOG/rigorous_s{13,42,100}.log"
echo ""
echo "Monitor with:"
echo "  tail -f $LOG/rigorous_s13.log"
echo "  tail -f $LOG/rigorous_s42.log"
echo "  tail -f $LOG/rigorous_s100.log"
echo ""
echo "Waiting for all 3 to complete..."
wait $PID13 && echo "seed=13 DONE" || echo "seed=13 FAILED"
wait $PID42 && echo "seed=42 DONE" || echo "seed=42 FAILED"
wait $PID100 && echo "seed=100 DONE" || echo "seed=100 FAILED"
echo ""
echo "=== All training complete. Now running evaluation ==="

CUDA_VISIBLE_DEVICES=5 python tools/run_rigorous_ablation.py \
    --seed 13 --gpu 0 --batch 4 \
    > "$LOG/rigorous_eval_s13.log" 2>&1 &
EPID13=$!

CUDA_VISIBLE_DEVICES=6 python tools/run_rigorous_ablation.py \
    --seed 42 --gpu 0 --batch 4 \
    > "$LOG/rigorous_eval_s42.log" 2>&1 &
EPID42=$!

CUDA_VISIBLE_DEVICES=7 python tools/run_rigorous_ablation.py \
    --seed 100 --gpu 0 --batch 4 \
    > "$LOG/rigorous_eval_s100.log" 2>&1 &
EPID100=$!

wait $EPID13 && echo "eval seed=13 DONE" || echo "eval seed=13 FAILED"
wait $EPID42 && echo "eval seed=42 DONE" || echo "eval seed=42 FAILED"
wait $EPID100 && echo "eval seed=100 DONE" || echo "eval seed=100 FAILED"

echo ""
echo "=== Aggregating results ==="
python tools/run_rigorous_ablation.py --aggregate

echo ""
echo "=== All done. Tables at: /ceph_data/tahirahmad/GROUND/tables/ ==="
