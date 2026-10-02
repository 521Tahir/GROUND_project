#!/bin/bash
# E51 — geometry dimension sensitivity (advisor §16): d_E = d_H ∈ {64, 256} vs the deployed 128.
# Stage 1 (v23c T-Box, same recipe) → Stage 2 (deployed recipe) → seed-0 evals: certify (CCR, the
# quantity that depends on the geometry), POPE and captions under the frozen configs.
source /home/tahirahmad/GROUND_project/scripts/env.sh; cd $GROUND_ROOT
PY=/home/tahirahmad/miniconda3/bin/python; LOG=$GROUND_LOGS/e51_chain.log; log(){ echo "$(date +%m-%d_%H:%M) $*" >> $LOG; }
sub(){ $PY scripts/gpu_queue.py submit --config configs/e03_ground_train_s0.yaml --seeds 0 --exp "$1" --priority "${3:-P1}" --cmd "$2" >> $LOG 2>&1; }
A=$(cat $GROUND_CKPT/gx23_frozen_config_A.env); B=$(cat $GROUND_CKPT/gx23_frozen_config_B.env)
for d in 64 256; do
  G=$GROUND_CKPT/geometry_v23_d${d}_s0
  [ -f $G/geometry.pt ] || sub S1d$d "python -m ground.train.stage1_geometry --tbox $GROUND_DATA/ontology_v23c/tbox_train.json --out $G --seed 0 --steps 100000 --d $d"
done
for d in 64 256; do
  G=$GROUND_CKPT/geometry_v23_d${d}_s0; C=$GROUND_CKPT/gx23_d${d}_s0
  while [ ! -f $G/stage1_metrics.json ]; do ls $GROUND_QUEUE/failed/S1d${d}_* >/dev/null 2>&1 && { log "STOP stage1 d=$d failed"; exit 1; }; sleep 120; done
  log "stage1 d=$d done: $(cat $G/stage1_metrics.json | tr -d '\n' | cut -c1-120)"
  [ -f $C/ground_modules.pt ] || sub S2d$d "GROUND_GROUNDING_DIR=grounding_v23 python -m ground.train.stage2_mllm --anchor-router --align --no-lora --mention-stoplist --mention-member --steer pullback --agca-layers 25,26 --sig-rank 64 --sig-iters 1500 --geometry $G --tbox $G/tbox_train_pruned.json --seed 0 --epochs 1 --ontology-mode real --out $C"
done
for d in 64 256; do
  C=$GROUND_CKPT/gx23_d${d}_s0
  while [ ! -f $C/ground_modules.pt ] || ! ls $GROUND_QUEUE/done/S2d${d}_* >/dev/null 2>&1; do ls $GROUND_QUEUE/failed/S2d${d}_* >/dev/null 2>&1 && { log "STOP stage2 d=$d failed"; exit 1; }; sleep 300; done
  M="ground:\$GROUND_CKPT/gx23_d${d}_s0"; N=ground_gx23_d$d
  sub D${d}ce "$B python -m ground.eval.certify --model $M --method-name $N --n 200 --seed 0 --exp E51"
  sub D${d}po "$A python -m ground.eval.harness --model $M --method-name $N --benchmark pope --n 1000 --seed 0 --exp E51"
  sub D${d}cp "$B python -m ground.eval.captions --model $M --method-name $N --n 500 --seed 0 --exp E51"
  log "d=$d evals submitted"
done
log "E51 chain complete"
