#!/usr/bin/env bash
# run_multistage_fast.sh
# Restart multistage training with capped dataset (600/dataset) and 3 epochs.
# Estimated time: ~5h per DDP seed, ~9h for seed 100 (single GPU).
#
# GPU allocation:
#   seed 13  → GPUs 5,6 (torchrun, port 29802)
#   seed 42  → GPUs 7,8 (torchrun, port 29803)
#   seed 100 → GPU 9    (single GPU)
#
# After all 3 seeds complete: generates predictions + extended eval + table.
set -euo pipefail

LOGDIR="/ceph_data/tahirahmad/GROUND/logs"
CKDIR="/ceph_data/tahirahmad/GROUND/checkpoints"
SCRIPT="tools/train_ground_multistage.py"
CONFIG="configs/ground_v2_improved.yaml"
mkdir -p "$LOGDIR"

echo "======================================================================"
echo " GROUND v2 Multi-Stage Training (FAST: 600 samples/ds, 3 epochs)"
echo " Config: $CONFIG"
echo " Started: $(date)"
echo "======================================================================"

# ── Verify GPUs 5-9 are free ──────────────────────────────────────────────
python3 -c "
import subprocess, sys
out = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                               '--format=csv,noheader,nounits']).decode()
busy = []
for line in out.strip().splitlines():
    idx, mem, util = [x.strip() for x in line.split(',')]
    if int(idx) >= 5 and (int(mem) > 2000 or int(util) > 5):
        busy.append(f'GPU {idx} ({mem}MiB, {util}%)')
if busy:
    print('ERROR: GPUs busy:', ', '.join(busy)); sys.exit(1)
print('GPUs 5-9 clear')
"

# ── Seed 13: GPUs 5,6 ────────────────────────────────────────────────────
echo ""
echo "[Seed 13] Starting on GPUs 5,6 (torchrun port 29802)..."
CUDA_VISIBLE_DEVICES=5,6 torchrun \
    --nproc_per_node=2 \
    --master_port=29802 \
    "$SCRIPT" --config "$CONFIG" --seed 13 --stage all \
    > "$LOGDIR/multistage_s13.log" 2>&1 &
PID_S13=$!
echo "  PID=$PID_S13  log=$LOGDIR/multistage_s13.log"

# ── Seed 42: GPUs 7,8 ────────────────────────────────────────────────────
echo "[Seed 42] Starting on GPUs 7,8 (torchrun port 29803)..."
CUDA_VISIBLE_DEVICES=7,8 torchrun \
    --nproc_per_node=2 \
    --master_port=29803 \
    "$SCRIPT" --config "$CONFIG" --seed 42 --stage all \
    > "$LOGDIR/multistage_s42.log" 2>&1 &
PID_S42=$!
echo "  PID=$PID_S42  log=$LOGDIR/multistage_s42.log"

# ── Seed 100: GPU 9 ──────────────────────────────────────────────────────
echo "[Seed 100] Starting on GPU 9 (single)..."
CUDA_VISIBLE_DEVICES=9 python3 "$SCRIPT" \
    --config "$CONFIG" --seed 100 --stage all \
    > "$LOGDIR/multistage_s100.log" 2>&1 &
PID_S100=$!
echo "  PID=$PID_S100  log=$LOGDIR/multistage_s100.log"

echo ""
echo "Waiting for all 3 seeds to complete training..."
wait $PID_S13  && echo "  [DONE] seed 13  $(date)" || echo "  [FAIL] seed 13 (exit $?)"
wait $PID_S42  && echo "  [DONE] seed 42  $(date)" || echo "  [FAIL] seed 42 (exit $?)"
wait $PID_S100 && echo "  [DONE] seed 100 $(date)" || echo "  [FAIL] seed 100 (exit $?)"

echo ""
echo "======================================================================"
echo " Training done. Generating predictions + extended eval..."
echo " $(date)"
echo "======================================================================"

# Generate predictions for all 3 multistage-trained seeds
# (Multistage checkpoints are in $CKDIR/multistage_s{13,42,100}/stage_6/)
# We need a separate pred generator for the multistage model.
# Re-use gen_improved_preds.py but pointing to multistage lora.

for SEED in 13 42 100; do
    CKPT="$CKDIR/multistage_s${SEED}/stage_6"
    if [ -d "$CKPT" ]; then
        echo "[Gen preds] seed=$SEED from $CKPT"
        # Identify GPU: 5 for 13, 7 for 42, 9 for 100
        case $SEED in
          13)  GPU=5 ;;
          42)  GPU=7 ;;
          100) GPU=9 ;;
        esac
        CUDA_VISIBLE_DEVICES=$GPU python3 tools/gen_multistage_preds.py \
            --seed $SEED \
            --checkpoint "$CKPT" \
            > "$LOGDIR/gen_preds_multistage_s${SEED}.log" 2>&1 &
    else
        echo "  [WARN] No stage_6 checkpoint for seed $SEED at $CKPT"
    fi
done
wait
echo "  Prediction generation complete."

# Run extended evals
echo "[Eval] OCR / OVC..."
python3 tools/evaluate_ocr.py --methods ground_v2_multistage --seeds 13 42 100 \
    --outdir outputs/table2_extended 2>&1 | tee "$LOGDIR/eval_ocr_multistage.log"

echo "[Eval] Concept-F1..."
python3 tools/evaluate_concepts.py --methods ground_v2_multistage --seeds 13 42 100 \
    --outdir outputs/table2_extended 2>&1 | tee "$LOGDIR/eval_concepts_multistage.log"

echo "[Eval] ECE..."
python3 tools/evaluate_ece.py --methods ground_v2_multistage --seeds 13 42 100 \
    --outdir outputs/table2_extended 2>&1 | tee "$LOGDIR/eval_ece_multistage.log"

echo "[Table] Rebuilding extended Table 2..."
python3 tools/build_extended_table_final.py 2>&1 | tee "$LOGDIR/build_table_final.log"

echo ""
echo "======================================================================"
echo " COMPLETE: $(date)"
echo " Checkpoints: $CKDIR/multistage_s{13,42,100}/"
echo " Table:       outputs/table2_extended/table2_extended_final.{csv,md,tex}"
echo "======================================================================"
