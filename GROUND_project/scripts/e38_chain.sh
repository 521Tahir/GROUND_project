#!/bin/bash
# E38 — steering baselines under the shared backbone/protocol: ASD/AOD (official code) and VTI (port).
# Directions are built on DEV; cells: block-A benchmarks at 5 seeds (POPE, captions, AMBER-d, MMHal,
# GQA, ScienceQA, MMMU at P1; A-OKVQA, OK-VQA, MuSLR at P2).
source /home/tahirahmad/GROUND_project/scripts/env.sh; cd $GROUND_ROOT
PY=/home/tahirahmad/miniconda3/bin/python; LOG=$GROUND_LOGS/e38_chain.log; log(){ echo "$(date +%m-%d_%H:%M) $*" >> $LOG; }
sub(){ $PY scripts/gpu_queue.py submit --config configs/e03_ground_train_s$1.yaml --seeds $1 --exp "$2" --priority "${4:-P1}" --cmd "$3" >> $LOG 2>&1; }
[ -f $GROUND_CKPT/vti_directions/directions.pt ] || sub 0 VTIdir "python scripts/baselines/build_vti_directions.py --num-demos 70 --out \$GROUND_CKPT/vti_directions"
cells(){ m=$1; tag=$2
  for s in 0 1 2 3 4; do
    sub $s ${tag}po$s "python -m ground.eval.harness --model $m --method-name $m --benchmark pope --n 1000 --seed $s --exp E38"
    sub $s ${tag}cp$s "python -m ground.eval.captions --model $m --method-name $m --n 500 --seed $s --exp E38"
    sub $s ${tag}gq$s "python -m ground.eval.harness --model $m --method-name $m --benchmark gqa --n 1000 --seed $s --exp E38"
    sub $s ${tag}sq$s "python -m ground.eval.harness --model $m --method-name $m --benchmark scienceqa --n 1000 --seed $s --exp E38"
    sub $s ${tag}mm$s "python -m ground.eval.harness --model $m --method-name $m --benchmark mmmu --n 1000 --seed $s --exp E38"
    sub $s ${tag}ad$s "python -m ground.eval.amber --model $m --method-name $m --task d --n 3000 --seed $s --exp E38"
    sub $s ${tag}mh$s "python -m ground.eval.mmhal --model $m --method-name $m --seed $s --exp E38"
    sub $s ${tag}ak$s "python -m ground.eval.harness --model $m --method-name $m --benchmark aokvqa --n 1000 --seed $s --exp E38" P2
    sub $s ${tag}ok$s "python -m ground.eval.harness --model $m --method-name $m --benchmark okvqa --n 1000 --seed $s --exp E38" P2
    sub $s ${tag}mu$s "python -m ground.eval.harness --model $m --method-name $m --benchmark muslr --n 1000 --seed $s --exp E38" P2
  done; log "$m cells submitted"; }
while [ ! -f $GROUND_CKPT/aod_direction_L24/direction.pt ]; do ls $GROUND_QUEUE/failed/AODdir_* >/dev/null 2>&1 && { log "STOP AOD direction failed"; break; }; sleep 120; done
[ -f $GROUND_CKPT/aod_direction_L24/direction.pt ] && cells aod AOD
while [ ! -f $GROUND_CKPT/vti_directions/directions.pt ]; do ls $GROUND_QUEUE/failed/VTIdir_* >/dev/null 2>&1 && { log "STOP VTI directions failed"; exit 1; }; sleep 120; done
cells vti VTI
log "E38 chain complete"
