#!/bin/bash
# E35 — matched-training controls (reviewer §4 rows 1–2), same data / backbone / budget as GROUND-X:
#  (a) LoRA-only: the 12k mixture, 1 epoch, LoRA (rank per stage2 defaults), NO ontology modules;
#  (b) generic learned hidden-state correction: identical to the deployed recipe except
#      --steer writeback (learned gate·W_b write-back instead of the energy pullback).
# Trainings need an otherwise-empty card (queue heavy-job rule); evals are submitted when the
# checkpoints exist. 3 seeds. Never touches other users' jobs.
source /home/tahirahmad/GROUND_project/scripts/env.sh; cd $GROUND_ROOT
PY=/home/tahirahmad/miniconda3/bin/python; LOG=$GROUND_LOGS/e35_chain.log; log(){ echo "$(date +%m-%d_%H:%M) $*" >> $LOG; }
sub(){ $PY scripts/gpu_queue.py submit --config configs/e03_ground_train_s$1.yaml --seeds $1 --exp "$2" --priority "${4:-P1}" --cmd "$3" >> $LOG 2>&1; }
G="--geometry \$GROUND_CKPT/geometry_v23_s0 --tbox \$GROUND_CKPT/geometry_v23_s0/tbox_train_pruned.json --epochs 1"
for s in 0 1 2; do
  [ -f $GROUND_CKPT/e35_lora_only_s$s/ground_modules.pt ] || sub $s E35lo$s "GROUND_GROUNDING_DIR=grounding_v23 python -m ground.train.stage2_mllm $G --seed $s --no-omp --no-agca --no-crd --out \$GROUND_CKPT/e35_lora_only_s$s"
  [ -f $GROUND_CKPT/e35_writeback_s$s/ground_modules.pt ] || sub $s E35wb$s "GROUND_GROUNDING_DIR=grounding_v23 python -m ground.train.stage2_mllm --anchor-router --align --no-lora --mention-stoplist --mention-member --steer writeback --agca-layers 25,26 --sig-rank 64 --sig-iters 1500 $G --seed $s --ontology-mode real --out \$GROUND_CKPT/e35_writeback_s$s"
done
log "E35 trainings submitted"
A="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5"
for s in 0 1 2; do
  for v in lora_only writeback; do
    C=$GROUND_CKPT/e35_${v}_s$s
    while [ ! -f $C/ground_modules.pt ] || ! ls $GROUND_QUEUE/done/E35??${s}_* >/dev/null 2>&1; do
      ls $GROUND_QUEUE/failed/E35*${s}_* >/dev/null 2>&1 && { log "STOP: an E35 training failed (seed $s)"; exit 1; }; sleep 300; done
    if [ $v = lora_only ]; then E=""; EB=""; else E="$A"; EB="$A GROUND_SCRD=0.3,2,1"; fi
    M="ground:\$GROUND_CKPT/e35_${v}_s$s"; N=ground_e35_$v
    sub $s E35${v:0:2}po$s "$E python -m ground.eval.harness --model $M --method-name $N --benchmark pope --n 1000 --seed $s --exp E35" P0
    sub $s E35${v:0:2}gq$s "$E python -m ground.eval.harness --model $M --method-name $N --benchmark gqa --n 1000 --seed $s --exp E35" P0
    sub $s E35${v:0:2}mm$s "$E python -m ground.eval.harness --model $M --method-name $N --benchmark mmmu --n 1000 --seed $s --exp E35" P0
    sub $s E35${v:0:2}cp$s "$EB python -m ground.eval.captions --model $M --method-name $N --n 500 --seed $s --exp E35" P0
    sub $s E35${v:0:2}ad$s "$E python -m ground.eval.amber --model $M --method-name $N --task d --n 3000 --seed $s --exp E35" P1
    log "E35 $v seed $s evals submitted"
  done
done
log "E35 chain complete"
