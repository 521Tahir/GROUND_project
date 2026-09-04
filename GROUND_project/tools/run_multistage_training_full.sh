#!/usr/bin/env bash
# run_multistage_training_full.sh
# Launch 6-stage GROUND v2 multi-stage training on GPUs 5-9.
#
# Architecture (train_ground_multistage.py):
#   Stage 1: Geometry prior  (axiom-guided box/cone embedding pretraining)
#   Stage 2: Concept head    (BCELoss on ontology concept labels)
#   Stage 3: OMP adapter     (Ontology Manifold Projection + layer gates)
#   Stage 4: AGCA v2         (multiplicative attention compatibility masking)
#   Stage 5: CRD learnable β (hybrid hard/soft constraint, τ=0.8 gate)
#   Stage 6: Joint E2E       (LoRA + all GROUND modules, low LR)
#
# Parallelism:
#   seed 13  → GPUs 5,6  (torchrun --nproc_per_node=2, port 29700)
#   seed 42  → GPUs 7,8  (torchrun --nproc_per_node=2, port 29701)
#   seed 100 → GPU 9     (single GPU, no DDP)
#
# After training, automatically:
#   - Generates predictions with log_probs
#   - Evaluates OCR/OVC, Concept-F1, ECE
#   - Rebuilds complete extended Table 2
#
# Usage: bash tools/run_multistage_training_full.sh
set -euo pipefail

CONFIG="configs/ground_v2_improved.yaml"
LOGDIR="/ceph_data/tahirahmad/GROUND/logs"
SCRIPT="tools/train_ground_multistage.py"

mkdir -p "$LOGDIR"

echo "======================================================================"
echo " GROUND v2 Multi-Stage Training (6 stages × 3 seeds)"
echo " Config: $CONFIG"
echo " Started: $(date)"
echo "======================================================================"

# ── Verify GPUs 5-9 are free ────────────────────────────────────────────────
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
print('  GPUs 5-9 clear')
"

# ── Seed 13: GPUs 5,6 torchrun ───────────────────────────────────────────────
echo ""
echo "[Seed 13] Starting torchrun on GPUs 5,6..."
CUDA_VISIBLE_DEVICES=5,6 torchrun \
    --nproc_per_node=2 \
    --master_port=29700 \
    "$SCRIPT" \
    --config "$CONFIG" \
    --seed 13 \
    --stage all \
    > "$LOGDIR/multistage_s13.log" 2>&1 &
PID13=$!
echo "  PID=$PID13  log=$LOGDIR/multistage_s13.log"

# ── Seed 42: GPUs 7,8 torchrun ───────────────────────────────────────────────
echo "[Seed 42] Starting torchrun on GPUs 7,8..."
CUDA_VISIBLE_DEVICES=7,8 torchrun \
    --nproc_per_node=2 \
    --master_port=29701 \
    "$SCRIPT" \
    --config "$CONFIG" \
    --seed 42 \
    --stage all \
    > "$LOGDIR/multistage_s42.log" 2>&1 &
PID42=$!
echo "  PID=$PID42  log=$LOGDIR/multistage_s42.log"

# ── Seed 100: GPU 9 single ────────────────────────────────────────────────────
echo "[Seed 100] Starting single-GPU on GPU 9..."
CUDA_VISIBLE_DEVICES=9 python3 "$SCRIPT" \
    --config "$CONFIG" \
    --seed 100 \
    --stage all \
    > "$LOGDIR/multistage_s100.log" 2>&1 &
PID100=$!
echo "  PID=$PID100  log=$LOGDIR/multistage_s100.log"

echo ""
echo "All 3 seeds started. Waiting for completion..."
wait $PID13  && echo "  [DONE] seed 13" || echo "  [FAIL] seed 13 (exit $?)"
wait $PID42  && echo "  [DONE] seed 42" || echo "  [FAIL] seed 42 (exit $?)"
wait $PID100 && echo "  [DONE] seed 100" || echo "  [FAIL] seed 100 (exit $?)"

echo ""
echo "Training complete. $(date)"
echo "Checkpoints in: /ceph_data/tahirahmad/GROUND/checkpoints/multistage_s{13,42,100}/"

# ── Post-training: generate predictions + evaluate extended metrics ────────────
echo ""
echo "======================================================================"
echo " Post-training: generating predictions + extended metric evaluation"
echo "======================================================================"
bash tools/run_extended_eval_improved.sh
