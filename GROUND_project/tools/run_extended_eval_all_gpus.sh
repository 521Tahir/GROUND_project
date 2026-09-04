#!/bin/bash
# run_extended_eval_all_gpus.sh
# ─────────────────────────────────────────────────────────────────────────────
# Full extended Table 2 evaluation pipeline using GPUs 5,6,7,8,9.
#
# Phase 1 (parallel, all 5 GPUs): Generate GROUND v2 per-example predictions
#   GPU 5 : seed 13  →  pope, aokvqa, okvqa
#   GPU 6 : seed 13  →  gqa, scienceqa, mmmu, muslr
#   GPU 7 : seed 42  →  pope, aokvqa, okvqa, gqa
#   GPU 8 : seed 42  →  scienceqa, mmmu, muslr
#   GPU 9 : seed 100 →  all 7 datasets
#
# Phase 2 (CPU, after Phase 1): Run OCR, ECE, Calibration, Concept evaluators
#
# Phase 3 (CPU): Aggregate everything → table2_extended.csv + .md
#
# Usage:
#   cd /home/tahirahmad/GROUND_project
#   bash tools/run_extended_eval_all_gpus.sh
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd /home/tahirahmad/GROUND_project

export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

LOGDIR="outputs/table2_extended/logs"
mkdir -p "$LOGDIR"

echo "========================================================================"
echo " Extended Table 2 evaluation — $(date '+%Y-%m-%d %H:%M:%S')"
echo " GPUs: 5 6 7 8 9"
echo "========================================================================"

# ── Phase 1: GROUND v2 per-example prediction generation ─────────────────────
echo ""
echo "[Phase 1] Generating GROUND v2 per-example predictions (5 GPUs in parallel)..."

# GPU 5 — seed 13, first 3 datasets
CUDA_VISIBLE_DEVICES=5 \
python tools/gen_groundv2_preds.py \
    --seed 13 --datasets pope aokvqa okvqa \
    > "$LOGDIR/gen_gv2_s13_a.log" 2>&1 &
PID_G5=$!
echo "  GPU 5 → seed 13 [pope, aokvqa, okvqa]  PID=$PID_G5"

# GPU 6 — seed 13, last 4 datasets
CUDA_VISIBLE_DEVICES=6 \
python tools/gen_groundv2_preds.py \
    --seed 13 --datasets gqa scienceqa mmmu muslr \
    > "$LOGDIR/gen_gv2_s13_b.log" 2>&1 &
PID_G6=$!
echo "  GPU 6 → seed 13 [gqa, scienceqa, mmmu, muslr]  PID=$PID_G6"

# GPU 7 — seed 42, first 4 datasets
CUDA_VISIBLE_DEVICES=7 \
python tools/gen_groundv2_preds.py \
    --seed 42 --datasets pope aokvqa okvqa gqa \
    > "$LOGDIR/gen_gv2_s42_a.log" 2>&1 &
PID_G7=$!
echo "  GPU 7 → seed 42 [pope, aokvqa, okvqa, gqa]  PID=$PID_G7"

# GPU 8 — seed 42, last 3 datasets
CUDA_VISIBLE_DEVICES=8 \
python tools/gen_groundv2_preds.py \
    --seed 42 --datasets scienceqa mmmu muslr \
    > "$LOGDIR/gen_gv2_s42_b.log" 2>&1 &
PID_G8=$!
echo "  GPU 8 → seed 42 [scienceqa, mmmu, muslr]  PID=$PID_G8"

# GPU 9 — seed 100, all 7 datasets
CUDA_VISIBLE_DEVICES=9 \
python tools/gen_groundv2_preds.py \
    --seed 100 --datasets pope aokvqa okvqa gqa scienceqa mmmu muslr \
    > "$LOGDIR/gen_gv2_s100.log" 2>&1 &
PID_G9=$!
echo "  GPU 9 → seed 100 [all 7 datasets]  PID=$PID_G9"

echo ""
echo "Waiting for all Phase 1 jobs to complete..."

wait_pid() {
    local pid=$1; local tag=$2
    if wait "$pid"; then
        echo "  [OK]  $tag (PID=$pid)"
    else
        echo "  [FAIL] $tag (PID=$pid) — see $LOGDIR/"
        cat "$LOGDIR/${tag}.log" 2>/dev/null | tail -20
        return 1
    fi
}

wait_pid $PID_G5 "gen_gv2_s13_a"
wait_pid $PID_G6 "gen_gv2_s13_b"
wait_pid $PID_G7 "gen_gv2_s42_a"
wait_pid $PID_G8 "gen_gv2_s42_b"
wait_pid $PID_G9 "gen_gv2_s100"

# Merge seed-13 split files into one JSONL
echo ""
echo "[Phase 1] Merging seed-13 split prediction files..."
S13_OUT="outputs/table2_extended/preds_ground_v2_s13.jsonl"
# Both GPU5 and GPU6 write to the same file (deduplicated by the script)
# They write to preds_ground_v2_s13.jsonl; just verify it exists
if [ -f "$S13_OUT" ]; then
    N13=$(wc -l < "$S13_OUT")
    echo "  preds_ground_v2_s13.jsonl: $N13 lines"
else
    echo "  [WARN] $S13_OUT not found — check Phase 1 logs"
fi
S42_OUT="outputs/table2_extended/preds_ground_v2_s42.jsonl"
if [ -f "$S42_OUT" ]; then
    N42=$(wc -l < "$S42_OUT")
    echo "  preds_ground_v2_s42.jsonl: $N42 lines"
fi
S100_OUT="outputs/table2_extended/preds_ground_v2_s100.jsonl"
if [ -f "$S100_OUT" ]; then
    N100=$(wc -l < "$S100_OUT")
    echo "  preds_ground_v2_s100.jsonl: $N100 lines"
fi

echo ""
echo "Phase 1 COMPLETE at $(date '+%H:%M:%S')"

# ── Phase 2: CPU evaluators ───────────────────────────────────────────────────
echo ""
echo "[Phase 2] Running all metric evaluators (CPU)..."

ALL_METHODS="internvl2_5 mplug_owl3 llava_1_5 llava_next spin vcd kg_onto_rag qwen2_5_vl crd_only ground ground_v2"
SEEDS="13 42 100"

echo ""
echo "  → OCR + OVC"
python tools/evaluate_ocr.py \
    --methods $ALL_METHODS --seeds $SEEDS \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_ocr.log"

echo ""
echo "  → ECE (calibration)"
python tools/evaluate_calibration.py \
    --methods $ALL_METHODS --seeds $SEEDS \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_ece.log"

echo ""
echo "  → Concept Precision / Recall / F1"
python tools/evaluate_concepts.py \
    --methods $ALL_METHODS --seeds $SEEDS \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_concepts.log"

echo ""
echo "  → MMHal (response stub — GPT-4 API not available)"
python tools/evaluate_mmhal.py \
    --methods $ALL_METHODS \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/eval_mmhal.log"

echo ""
echo "Phase 2 COMPLETE at $(date '+%H:%M:%S')"

# ── Phase 3: aggregate ────────────────────────────────────────────────────────
echo ""
echo "[Phase 3] Aggregating all metrics → table2_extended.csv + .md"

python tools/aggregate_table2.py \
    --skip-eval \
    --seeds $SEEDS \
    --n-bootstrap 10000 \
    --outdir outputs/table2_extended \
    2>&1 | tee "$LOGDIR/aggregate.log"

echo ""
echo "========================================================================"
echo " DONE — $(date '+%Y-%m-%d %H:%M:%S')"
echo " outputs/table2_extended/table2_extended.csv"
echo " outputs/table2_extended/table2_extended.md"
echo " Logs: $LOGDIR/"
echo "========================================================================"
