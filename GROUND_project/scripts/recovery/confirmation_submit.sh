#!/bin/bash
# After the lock. Locked variant (confonly) on: CONF-pool captions 200 x seeds 0-2; val2014 CHAIR n=500 x seeds 0-2 (exposed benchmark, labelled);
# config-A binary identity check (POPE n=1000 seed 0 with CRD reset vs deployed run); LLaVA (fixed port): captions n=500 s0-2 variant + fix-only control s0-2, POPE n=1000 s0-2, AMBER-d n=3000 s0-2.
source /home/tahirahmad/GROUND_project/scripts/env.sh
S=/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/code/GROUND_project/scripts/recovery/submit.sh
V2="GROUND_SCRD_V2=qmin=0.5,absence=gated,prefix=min,both=1,umax=1.0,cmax=2.0,dedupe=1"
B="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0 GROUND_CRD_RESET=1 GROUND_SCRD=0.3,0,8 $V2"
A="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.7005,0.8221,1.1399 GROUND_CLAIM=0,1,0.5 GROUND_CLAIM_MODE=entity_strict GROUND_POES_ETA=0 GROUND_CRD_RESET=1"
for s in 0 1 2; do
  $S R2CFvar$s $s P0 "$B" "python scripts/recovery/r_scrd_trace.py --mode variant --ckpt gx23_s$s --split conf_captions_200 --variant confonly_s$s --exp CONF_captions"
  $S R2VALvar$s $s P0 "$B" "python -m ground.eval.captions --model ground:\$GROUND_CKPT/gx23_s$s --method-name ground_v428_confonly --n 500 --seed $s --exp R2VAL"
done
$S R2POPEchk 0 P0 "$A" "python -m ground.eval.harness --model ground:\$GROUND_CKPT/gx23_s0 --benchmark pope --n 1000 --seed 0 --exp R2VAL --method-name ground_v428_configA"
# LLaVA (fixed first-token index). lens router L28 as in E9.
LB="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23_llava_L28/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0 GROUND_CRD_RESET=1"
LA="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23_llava_L28/region_router.pt GROUND_CLAIM=0,1,0.5 GROUND_CLAIM_MODE=entity_strict GROUND_POES_ETA=0 GROUND_CRD_RESET=1"
for s in 0 1 2; do
  $S R2LLcapv$s $s P0 "$LB GROUND_SCRD=0.3,0,8 $V2" "python -m ground.eval.captions --model ground:\$GROUND_CKPT/llava_gx23_s$s --method-name ground_llava_v428_confonly --n 500 --seed $s --exp R2VAL"
  $S R2LLcapfix$s $s P0 "$LB GROUND_SCRD=0.3,2,8" "python -m ground.eval.captions --model ground:\$GROUND_CKPT/llava_gx23_s$s --method-name ground_llava_fixtok_legacy_scrd --n 500 --seed $s --exp R2VAL"
done
# LLaVA binary rows: E9 DEV-refit fusion coefficients per seed are in $GROUND_RESULTS/E9/E9_fit_llava_v427_s*/claim_fusion.json (reused: same lens; the fix does not touch the claim branch)
for s in 0 1 2; do
  coef=$(python -c "import json;d=json.load(open('$GROUND_RESULTS/E9/E9_fit_llava_v427_s$s/claim_fusion.json'))['summary']['fused_full_fit'];print(f\"{d['w_margin']:.4f},{d['w_evidence']:.4f},{d['b']:.4f}\")")
  $S R2LLpope$s $s P0 "$LA GROUND_FUSION=$coef" "python -m ground.eval.harness --model ground:\$GROUND_CKPT/llava_gx23_s$s --benchmark pope --n 1000 --seed $s --exp R2VAL --method-name ground_llava_v428"
  $S R2LLamber$s $s P1 "$LA GROUND_FUSION=$coef" "python -m ground.eval.amber --model ground:\$GROUND_CKPT/llava_gx23_s$s --method-name ground_llava_v428 --task d --n 3000 --seed $s --exp R2VAL"
done
