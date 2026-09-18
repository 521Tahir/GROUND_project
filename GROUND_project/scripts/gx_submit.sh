#!/usr/bin/env bash
# E19 — GROUND-X stage-2 training (ADR-005): POES pullback steering, entity-aware
# AGCA after the region layer, LAR router with mention supervision, modules only.
#   usage: scripts/gx_submit.sh <seed> [real|shuffled|random] [region_router.pt] [prio]
# The region router path is recorded in the checkpoint config so evaluation builds
# the image ABox; AGCA layers 25,26 sit after the dev-selected region layer (≤ 24).
source "$(dirname "$0")/env.sh"
cd "$GROUND_ROOT"
SEED=${1:?seed}; MODE=${2:-real}; RR=${3:-$GROUND_CKPT/region_router_s0/region_router.pt}; PRIO=${4:-P0}
TAG=gx; [ "$MODE" != real ] && TAG=gx_${MODE}
OUT=$GROUND_CKPT/${TAG}_s$SEED
python scripts/gpu_queue.py submit --config configs/e03_ground_train_s$SEED.yaml --seeds $SEED \
  --exp GX${MODE:0:2}t$SEED --priority $PRIO \
  --cmd "python -m ground.train.stage2_mllm --anchor-router --align --no-lora --mention-stoplist --mention-member --steer pullback --agca-layers 25,26 --region-router $RR --ontology-mode $MODE --geometry \$GROUND_CKPT/geometry_s$SEED --tbox \$GROUND_CKPT/geometry_s$SEED/tbox_train_pruned.json --out $OUT --seed $SEED --epochs 1" | tail -1
