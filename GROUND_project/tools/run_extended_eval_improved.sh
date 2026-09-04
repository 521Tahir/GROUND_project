#!/usr/bin/env bash
# run_extended_eval_improved.sh
# Complete pipeline: generate predictions → OCR/OVC → ECE → Concept-F1 → update table
#
# Phase 1: Generate per-example predictions with log_probs (3 seeds in parallel, GPUs 5,6,7)
# Phase 2: Compute OCR/OVC, Concept-F1, ECE from those predictions (CPU-only)
# Phase 3: Regenerate the extended table2 CSV/MD/TEX with the new GROUND-v2-Improved row
#
# Usage: bash tools/run_extended_eval_improved.sh
set -euo pipefail

LOGDIR="/ceph_data/tahirahmad/GROUND/logs"
mkdir -p "$LOGDIR"
echo "==================================================================="
echo " GROUND v2 Improved — Extended Metric Evaluation"
echo " OCR | OVC | Concept-F1 | ECE (sequence-level, Part 7 fix)"
echo " Started: $(date)"
echo "==================================================================="

# ── Phase 1: Generate predictions in parallel ────────────────────────────────
echo ""
echo "[Phase 1] Generating predictions with log_probs for 3 seeds..."

CUDA_VISIBLE_DEVICES=5 python3 tools/gen_improved_preds.py --seed 13 \
    > "$LOGDIR/gen_preds_improved_s13.log" 2>&1 &
PID13=$!

CUDA_VISIBLE_DEVICES=6 python3 tools/gen_improved_preds.py --seed 42 \
    > "$LOGDIR/gen_preds_improved_s42.log" 2>&1 &
PID42=$!

CUDA_VISIBLE_DEVICES=7 python3 tools/gen_improved_preds.py --seed 100 \
    > "$LOGDIR/gen_preds_improved_s100.log" 2>&1 &
PID100=$!

echo "  PIDs: s13=$PID13  s42=$PID42  s100=$PID100"
wait $PID13 && echo "  seed 13 preds DONE" || { echo "  seed 13 FAILED"; cat "$LOGDIR/gen_preds_improved_s13.log" | tail -5; }
wait $PID42 && echo "  seed 42 preds DONE" || { echo "  seed 42 FAILED"; cat "$LOGDIR/gen_preds_improved_s42.log" | tail -5; }
wait $PID100 && echo "  seed 100 preds DONE" || { echo "  seed 100 FAILED"; cat "$LOGDIR/gen_preds_improved_s100.log" | tail -5; }

echo ""
ls -lh outputs/table2_extended/preds_ground_v2_improved_s*.jsonl 2>/dev/null || echo "  WARNING: no pred files found"

# ── Phase 2a: OCR / OVC ──────────────────────────────────────────────────────
echo ""
echo "[Phase 2a] Computing OCR / OVC..."
python3 tools/evaluate_ocr.py \
    --methods ground_v2_improved \
    --seeds 13 42 100 \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_ocr_improved.log"

# ── Phase 2b: Concept-F1 ─────────────────────────────────────────────────────
echo ""
echo "[Phase 2b] Computing Concept-F1..."
python3 tools/evaluate_concepts.py \
    --methods ground_v2_improved \
    --seeds 13 42 100 \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_concepts_improved.log"

# ── Phase 2c: ECE (sequence-level, Part 7) ────────────────────────────────────
echo ""
echo "[Phase 2c] Computing ECE (sequence-level, fixed log_probs)..."
python3 tools/evaluate_ece.py \
    --methods ground_v2_improved \
    --seeds 13 42 100 \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_ece_improved.log"

# ── Phase 3: Rebuild extended table ─────────────────────────────────────────
echo ""
echo "[Phase 3] Rebuilding extended Table 2 with GROUND-v2-Improved row..."
python3 tools/build_extended_table_final.py \
    2>&1 | tee "$LOGDIR/build_table_improved.log"

echo ""
echo "==================================================================="
echo " Done: $(date)"
echo " Outputs:"
echo "   outputs/table2_extended/table2_extended_final.csv"
echo "   outputs/table2_extended/table2_extended_final.md"
echo "   outputs/table2_extended/table2_extended_final.tex"
echo "==================================================================="
