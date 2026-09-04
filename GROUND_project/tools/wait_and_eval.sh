#!/usr/bin/env bash
# Wait for seeds 13 and 42 to finish Stage 6, then run full eval pipeline
LOG_BASE="/ceph_data/tahirahmad/GROUND/logs"
CKPT_BASE="/ceph_data/tahirahmad/GROUND/checkpoints"
cd /home/tahirahmad/GROUND_project

echo "[wait_and_eval] Started at $(date)"

# Wait for seeds 13 and 42 to finish (check every 2 min)
while true; do
    S13_DONE=0
    S42_DONE=0
    if grep -q "All done" "$LOG_BASE/resume_s13.log" 2>/dev/null; then S13_DONE=1; fi
    if grep -q "All done" "$LOG_BASE/resume_s42.log" 2>/dev/null; then S42_DONE=1; fi
    echo "[$(date +%H:%M:%S)] seed13_done=$S13_DONE  seed42_done=$S42_DONE"
    if [ $S13_DONE -eq 1 ] && [ $S42_DONE -eq 1 ]; then
        echo "[wait_and_eval] Both seeds done!"
        break
    fi
    sleep 120
done

# Generate predictions for seeds 13 and 42 (use GPUs 5 and 7 — freeing 6,8)
echo "[wait_and_eval] Launching gen_preds for seeds 13 and 42 at $(date)"
CUDA_VISIBLE_DEVICES=5 python tools/gen_multistage_preds.py \
    --seed 13 \
    --checkpoint "$CKPT_BASE/multistage_s13/stage_6" \
    > "$LOG_BASE/genpreds_s13.log" 2>&1 &
PID13=$!

CUDA_VISIBLE_DEVICES=7 python tools/gen_multistage_preds.py \
    --seed 42 \
    --checkpoint "$CKPT_BASE/multistage_s42/stage_6" \
    > "$LOG_BASE/genpreds_s42.log" 2>&1 &
PID42=$!

echo "genpreds_s13 PID=$PID13  genpreds_s42 PID=$PID42"

# Also wait for seed 100 genpreds to finish
echo "[wait_and_eval] Waiting for all 3 gen_preds to complete..."
wait $PID13 $PID42
echo "[wait_and_eval] Seeds 13 and 42 gen_preds done at $(date)"

# Wait for seed 100 genpreds too (check)
SEED100_OUT="outputs/table2_extended/preds_ground_v2_multistage_s100.jsonl"
while [ ! -f "$SEED100_OUT" ] || [ "$(wc -l < "$SEED100_OUT")" -lt 100 ]; do
    echo "[wait_and_eval] Waiting for seed 100 preds ($(wc -l < "$SEED100_OUT" 2>/dev/null || echo 0) lines)..."
    sleep 60
done
echo "[wait_and_eval] Seed 100 preds ready. Launching eval pipeline."

# Step 2: OCR/OVC
echo "[wait_and_eval] Running OCR eval..."
python tools/evaluate_ocr.py --methods ground_v2_multistage --seeds 13 42 100
echo "[wait_and_eval] OCR done."

# Step 3: Concept-F1
echo "[wait_and_eval] Running Concept-F1 eval..."
if [ -f tools/evaluate_concepts.py ]; then
    python tools/evaluate_concepts.py --methods ground_v2_multistage --seeds 13 42 100
else
    python tools/evaluate_concept_f1.py --methods ground_v2_multistage --seeds 13 42 100
fi
echo "[wait_and_eval] Concept-F1 done."

# Step 4: ECE
echo "[wait_and_eval] Running ECE eval..."
python tools/evaluate_ece.py --methods ground_v2_multistage --seeds 13 42 100
echo "[wait_and_eval] ECE done."

# Step 5: Rebuild table
echo "[wait_and_eval] Rebuilding Table 2..."
python tools/build_extended_table_final.py
echo "[wait_and_eval] Table 2 rebuilt. Done at $(date)"
