#!/bin/bash
# E3 rerun with the two demonstrated fixes (CRD oracle swapped by swap_logic; per-generation CRD state reset). Claims s0/s1 (config A), captions s0 (config B).
source /home/tahirahmad/GROUND_project/scripts/env.sh
S=/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/code/GROUND_project/scripts/recovery/submit.sh
A="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.7005,0.8221,1.1399 GROUND_CLAIM=0,1,0.5 GROUND_CLAIM_MODE=entity_strict GROUND_POES_ETA=0 GROUND_CRD_RESET=1"
B="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0 GROUND_SCRD=0.3,2,8 GROUND_CRD_RESET=1"
$S R2E3cl0 0 P0 "$A" "python scripts/naacl/e3_axiom_intervention.py gx23_s0 --seed 0 --n 40 --exp R2E3 --method-name ground_gx23s_v2fix --claims-only"
$S R2E3cl1 1 P0 "$A" "python scripts/naacl/e3_axiom_intervention.py gx23_s1 --seed 1 --n 40 --exp R2E3 --method-name ground_gx23s_v2fix --claims-only"
$S R2E3cap0 0 P0 "$B" "python scripts/naacl/e3_axiom_intervention.py gx23_s0 --seed 0 --n 40 --exp R2E3 --method-name ground_gx23c8_v2fix --captions-only"
