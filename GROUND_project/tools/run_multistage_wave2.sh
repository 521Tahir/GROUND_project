#!/usr/bin/env bash
# run_multistage_wave2.sh
# Wave 1: seed 13 on GPUs 8,9 immediately (runs as soon as launched).
# Wave 2: seeds 42 and 100 start after gen_preds PIDs finish
#         (frees GPUs 5,6,7 for the larger DDP jobs).
# Wave 3: after all 3 multistage seeds finish, run the extended eval pipeline.
#
# Usage: nohup bash tools/run_multistage_wave2.sh &
set -euo pipefail

LOGDIR="/ceph_data/tahirahmad/GROUND/logs"
CKDIR="/ceph_data/tahirahmad/GROUND/checkpoints"
SCRIPT="tools/train_ground_multistage.py"
CONFIG="configs/ground_v2_improved.yaml"
mkdir -p "$LOGDIR"

# PIDs of the currently-running gen_improved_preds processes
GEN_PID13=1488197
GEN_PID42=1488198
GEN_PID100=1488199

echo "======================================================================"
echo " GROUND v2 Multi-Stage Training — Wave Launch"
echo " Wave 1: seed 13  → GPUs 8,9  (starting now)"
echo " Wave 2: seeds 42,100 → GPUs 5-7  (after gen_preds PIDs finish)"
echo " Started: $(date)"
echo "======================================================================"

# ── Wave 1: seed 13 on GPUs 8,9 ───────────────────────────────────────────
echo ""
echo "[Wave 1] Starting seed 13 on GPUs 8,9 ..."
CUDA_VISIBLE_DEVICES=8,9 torchrun \
    --nproc_per_node=2 \
    --master_port=29800 \
    "$SCRIPT" \
    --config "$CONFIG" \
    --seed 13 \
    --stage all \
    > "$LOGDIR/multistage_s13.log" 2>&1 &
PID_S13=$!
echo "  seed 13 PID=$PID_S13  log=$LOGDIR/multistage_s13.log"

# ── Wait for gen_preds to finish ───────────────────────────────────────────
echo ""
echo "[Pre-wave2] Waiting for gen_improved_preds to finish..."
echo "  gen_preds PIDs: $GEN_PID13  $GEN_PID42  $GEN_PID100"
for pid in $GEN_PID13 $GEN_PID42 $GEN_PID100; do
    if kill -0 "$pid" 2>/dev/null; then
        echo "  Waiting on PID $pid..."
        tail --pid="$pid" -f /dev/null 2>/dev/null || true
        echo "  PID $pid finished."
    else
        echo "  PID $pid already done."
    fi
done
echo "  All gen_preds done: $(date)"

# ── Run OCR/Concept/ECE eval for improved model (CPU, uses no GPU) ─────────
echo ""
echo "[Eval Phase 2a] OCR / OVC ..."
python3 tools/evaluate_ocr.py \
    --methods ground_v2_improved \
    --seeds 13 42 100 \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_ocr_improved.log"

echo ""
echo "[Eval Phase 2b] Concept-F1 ..."
python3 tools/evaluate_concepts.py \
    --methods ground_v2_improved \
    --seeds 13 42 100 \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_concepts_improved.log"

echo ""
echo "[Eval Phase 2c] ECE ..."
python3 tools/evaluate_ece.py \
    --methods ground_v2_improved \
    --seeds 13 42 100 \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_ece_improved.log"

echo ""
echo "[Eval Phase 3] Build extended table ..."
python3 tools/build_extended_table_final.py \
    2>&1 | tee "$LOGDIR/build_table_improved.log"

# ── Wave 2: seeds 42 and 100 on GPUs 5,6,7 ────────────────────────────────
echo ""
echo "[Wave 2] Starting seed 42 on GPUs 5,6 and seed 100 on GPU 7 ..."

CUDA_VISIBLE_DEVICES=5,6 torchrun \
    --nproc_per_node=2 \
    --master_port=29801 \
    "$SCRIPT" \
    --config "$CONFIG" \
    --seed 42 \
    --stage all \
    > "$LOGDIR/multistage_s42.log" 2>&1 &
PID_S42=$!
echo "  seed 42 PID=$PID_S42  log=$LOGDIR/multistage_s42.log"

CUDA_VISIBLE_DEVICES=7 python3 "$SCRIPT" \
    --config "$CONFIG" \
    --seed 100 \
    --stage all \
    > "$LOGDIR/multistage_s100.log" 2>&1 &
PID_S100=$!
echo "  seed 100 PID=$PID_S100  log=$LOGDIR/multistage_s100.log"

# ── Wait for all training ──────────────────────────────────────────────────
echo ""
echo "[Wait] Waiting for all 3 multistage seeds to complete..."
wait $PID_S13  && echo "  [DONE] seed 13" || echo "  [FAIL] seed 13 (exit $?)"
wait $PID_S42  && echo "  [DONE] seed 42" || echo "  [FAIL] seed 42 (exit $?)"
wait $PID_S100 && echo "  [DONE] seed 100" || echo "  [FAIL] seed 100 (exit $?)"

echo ""
echo "All multistage training complete: $(date)"
echo "Checkpoints: $CKDIR/multistage_s{13,42,100}/"

echo ""
echo "======================================================================"
echo " Done: $(date)"
echo "======================================================================"
