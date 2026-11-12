#!/usr/bin/env bash
# Table III DEV optimisation of GROUND-X inference knobs on ONE frozen training recipe.
# Stage A: claim shift (presence_dev n=600)   Stage B: S-CRD (captions --split dev n=200)
# Stage C: POES eta multiplier + ABox tau_e + AGCA lambda (both DEV evals)
#   usage: scripts/gx_dev_sweep.sh <ckpt> <router.pt> <stage A|B|C> [seed]
source "$(dirname "$0")/env.sh"; cd "$GROUND_ROOT"
CK=${1:?}; RR=${2:?}; ST=${3:?}; S=${4:-0}; E=GXDEV; M="ground:\$GROUND_CKPT/$CK"
sub(){ python scripts/gpu_queue.py submit --config configs/e03_ground_train_s$S.yaml --seeds $S --exp "$1" --priority P0 --cmd "$2" | tail -1; }
pres(){ sub "$1" "GROUND_ABOX=$RR $2 python -m ground.eval.harness --model $M --method-name ${CK}_$1 --benchmark presence_dev --n 600 --seed $S --exp $E"; }
capd(){ sub "$1" "GROUND_ABOX=$RR $2 python -m ground.eval.captions --model $M --method-name ${CK}_$1 --split dev --n 200 --seed $S --exp $E"; }
case $ST in
 A) pres Dbase0 ""; for a in 1 2 4; do for s0 in 0.4 0.5 0.6; do pres Dcl${a}s${s0//./} "GROUND_CLAIM=$a,1,$s0"; done; done ;;
 B) capd Dcbase ""; for spec in "0.5,1,0.5" "0.5,2,1" "0.6,2,1" "0.5,4,2" "0.4,2,1"; do capd Dsc${spec//[.,]/} "GROUND_SCRD=$spec"; done ;;
 C) for m in 0.5 2 4; do pres Deta${m//./} "GROUND_POES_ETA=$m"; capd Dceta${m//./} "GROUND_POES_ETA=$m"; done
    for t in 0.4 0.6; do pres Dtau${t//./} "GROUND_ABOX_TAU=$t"; done
    for l in 0 1 2; do pres Dlam$l "GROUND_EVAL_LAMBDA=$l"; done ;;
esac
