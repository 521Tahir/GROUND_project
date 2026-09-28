#!/bin/bash
# E25 (2026-09-28): fill the TBD cells of Table VII. Each ablation toggles ONE inference-time
# component on the frozen v2.3 checkpoints (config A for QA, config B for captions), seeds 0-2;
# the random-geometry control at seeds 0-4. The "w/o S-CRD" QA cells are NOT re-run: config A
# already has no S-CRD, so those cells are the full row's own runs (rendered with a note).
source /home/tahirahmad/GROUND_project/scripts/env.sh; cd $GROUND_ROOT
PY=/home/tahirahmad/miniconda3/bin/python
A="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0"
F="GROUND_FUSION=0.535,0.875,0.077"; S="GROUND_SCRD=0.3,2,1"
sub(){ $PY scripts/gpu_queue.py submit --config configs/e03_ground_train_s$1.yaml --seeds $1 --exp "$2" --priority P0 --cmd "$3"; }
cells(){ # $1 seed  $2 tag  $3 method  $4 envQA  $5 envCap  $6 which(space list) $7 exp
  s=$1; M="ground:\$GROUND_CKPT/gx23_s$s"
  for w in $6; do case $w in
    amber)  sub $s "Q${2}ad$s"  "$4 python -m ground.eval.amber --model $M --method-name $3 --task d --n 3000 --seed $s --exp $7";;
    cap)    sub $s "Q${2}cp$s"  "$5 python -m ground.eval.captions --model $M --method-name $3 --n 500 --seed $s --exp $7";;
    gqa)    sub $s "Q${2}gq$s"  "$4 python -m ground.eval.harness --model $M --method-name $3 --benchmark gqa --n 1000 --seed $s --exp $7";;
    mmmu)   sub $s "Q${2}mm$s"  "$4 python -m ground.eval.harness --model $M --method-name $3 --benchmark mmmu --n 1000 --seed $s --exp $7";;
    cert)   sub $s "Q${2}ce$s"  "$4 python -m ground.eval.certify --model $M --method-name $3 --n 200 --seed $s --exp $7";;
  esac; done
}
for s in 0 1 2; do
  cells $s nf ground_gx23_nofusion "$A"                      "$A $S"                      "cap gqa mmmu cert"       E21
  cells $s po ground_gx23_poeson   "$A $F GROUND_POES_ETA=1"  "$A $F $S GROUND_POES_ETA=1"  "cap gqa mmmu cert amber" E21
  cells $s ag ground_gx23_agcaoff  "$A $F GROUND_EVAL_LAMBDA=0" "$A $F $S GROUND_EVAL_LAMBDA=0" "cap gqa mmmu cert amber" E21
done
for s in 0 1 2 3 4; do
  cells $s rg ground_gx23_random "$A $F GROUND_ONTOLOGY_MODE=random" "$A $F $S GROUND_ONTOLOGY_MODE=random" "cap gqa mmmu" E07
done
