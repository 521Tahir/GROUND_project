#!/bin/bash
# E26 (claim-parser v4.2.5 bare-claim rule) — re-run of every GROUND cell whose benchmark contains
# non-bare existence questions (AMBER-d, GQA, SLAKE, VQA-RAD). Launch ONLY after the DEV diff
# (GXDEV ground_gx23_parser425_dev vs ground_gx23_fusion_dev) has been recorded and v4.2.5 adopted
# (METHODOLOGY changelog). Superseded cells must first be relocated by scripts/e26_relocate.sh.
# usage: bash scripts/e26_rerun.sh [amber|gqa|med|all]
source /home/tahirahmad/GROUND_project/scripts/env.sh; cd $GROUND_ROOT
PY=/home/tahirahmad/miniconda3/bin/python
A="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0"
sub(){ $PY scripts/gpu_queue.py submit --config configs/e03_ground_train_s$1.yaml --seeds $1 --exp "$2" --priority "${4:-P0}" --cmd "$3" | tail -1; }
what=${1:-all}
if [ "$what" = all ] || [ "$what" = gqa ]; then
  for s in 0 1 2 3 4; do
    sub $s R26gq$s  "$A python -m ground.eval.harness --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23 --benchmark gqa --n 1000 --seed $s --exp E19"
    sub $s R26shgq$s "$A python -m ground.eval.harness --model ground:\$GROUND_CKPT/gx23_shuffled_s$s --method-name ground_gx23_shuffled --benchmark gqa --n 1000 --seed $s --exp E07"
    sub $s R26rggq$s "$A GROUND_ONTOLOGY_MODE=random python -m ground.eval.harness --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_random --benchmark gqa --n 1000 --seed $s --exp E07"
  done
  for s in 0 1 2; do
    sub $s R26nfgq$s "GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0 python -m ground.eval.harness --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_nofusion --benchmark gqa --n 1000 --seed $s --exp E21"
    sub $s R26pogq$s "$A GROUND_POES_ETA=1 python -m ground.eval.harness --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_poeson --benchmark gqa --n 1000 --seed $s --exp E21"
    sub $s R26aggq$s "$A GROUND_EVAL_LAMBDA=0 python -m ground.eval.harness --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_agcaoff --benchmark gqa --n 1000 --seed $s --exp E21"
  done
fi
if [ "$what" = all ] || [ "$what" = amber ]; then
  for s in 0 1 2 3 4; do
    sub $s R26ad$s   "$A python -m ground.eval.amber --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23 --task d --n 3000 --seed $s --exp E19"
    sub $s R26shad$s "$A python -m ground.eval.amber --model ground:\$GROUND_CKPT/gx23_shuffled_s$s --method-name ground_gx23_shuffled --task d --n 3000 --seed $s --exp E07" P1
    sub $s R26rgad$s "$A GROUND_ONTOLOGY_MODE=random python -m ground.eval.amber --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_random --task d --n 3000 --seed $s --exp E07" P1
  done
  for s in 0 1 2; do
    sub $s R26nfad$s "GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0 python -m ground.eval.amber --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_nofusion --task d --n 3000 --seed $s --exp E21" P1
    sub $s R26poad$s "$A GROUND_POES_ETA=1 python -m ground.eval.amber --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_poeson --task d --n 3000 --seed $s --exp E21" P1
    sub $s R26agad$s "$A GROUND_EVAL_LAMBDA=0 python -m ground.eval.amber --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_agcaoff --task d --n 3000 --seed $s --exp E21" P1
  done
fi
if [ "$what" = all ] || [ "$what" = med ]; then
  M=$(cat $GROUND_CKPT/gxmed_xfit_config_A.env); MV=$(cat $GROUND_CKPT/gxmed_xfit_config_A_vqarad.env)
  ZS="GROUND_GROUNDING_DIR=grounding_med GROUND_ABOX=$GROUND_CKPT/region_router_med_L24/region_router.pt GROUND_FUSION=1.092,0.378,-0.205 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0"
  TH="GROUND_GROUNDING_DIR=grounding_med GROUND_ABOX=$GROUND_CKPT/region_router_med_trained_L24/region_router.pt GROUND_FUSION=0.753,0.260,-0.249 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0"
  for s in 0 1 2 3 4; do
    for b in slake vqa_rad; do
      E="$M"; [ $b = vqa_rad ] && E="$MV"
      sub $s R26mx$b$s  "$E python -m ground.eval.harness --model ground:\$GROUND_CKPT/gxmed_s$s --method-name ground_med_x --benchmark $b --seed $s --exp E23"
      sub $s R26mz$b$s  "$ZS python -m ground.eval.harness --model ground:\$GROUND_CKPT/gxmed_s$s --method-name ground_med --benchmark $b --seed $s --exp E23" P1
      sub $s R26mt$b$s  "$TH python -m ground.eval.harness --model ground:\$GROUND_CKPT/gxmed_s$s --method-name ground_med_th --benchmark $b --seed $s --exp E23" P1
      sub $s R26mg$b$s  "$A python -m ground.eval.harness --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_gx23_generaltbox --benchmark $b --seed $s --exp E23" P1
    done
  done
fi
echo "submitted: $what"
