#!/usr/bin/env bash
LOG_BASE="/ceph_data/tahirahmad/GROUND/logs"
CKPT_BASE="/ceph_data/tahirahmad/GROUND/checkpoints"

echo "=== $(date) ==="
echo "--- GPU Memory ---"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | grep -E "^[5-9],"

echo ""
echo "--- Checkpoint dirs ---"
for s in 13 42 100; do
    echo -n "seed $s: "
    ls "$CKPT_BASE/multistage_s$s/" 2>/dev/null | tr '\n' ' '
    echo ""
done

echo ""
echo "--- Seed 13 log (last 5) ---"
tail -5 "$LOG_BASE/resume_s13.log" 2>/dev/null

echo ""
echo "--- Seed 42 log (last 5) ---"
tail -5 "$LOG_BASE/resume_s42.log" 2>/dev/null

echo ""
echo "--- Seed 100 log (last 5) ---"
tail -5 "$LOG_BASE/resume_s100.log" 2>/dev/null
