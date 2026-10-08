#!/bin/bash
# Round 1 pilots (development_protocol.json: <=8 configs). Common pilot = 120 DEV captions (pilot_captions_120), gx23_s0, config B env.
# Each candidate targets a failure mode measured in diagnosis/suppression_summary.json (see progress.log entry at submission time).
source /home/tahirahmad/GROUND_project/scripts/env.sh
S=/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/code/GROUND_project/scripts/recovery/submit.sh
B="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0 GROUND_SCRD=0.3,2,8 GROUND_CRD_RESET=1 GROUND_SCRD_TRACE=1"
declare -A V
V[orig_reset1]=""                                                   # original penalties + state reset only (isolates the reset)
V[A1]="GROUND_SCRD_V2=qmin=0.5,absence=gated,prefix=min,both=1"
V[A2]="GROUND_SCRD_V2=qmin=0.7,absence=gated,prefix=min,both=1"
V[B1]="GROUND_SCRD_V2=umax=1.0,cmax=2.0,dedupe=1"
V[B2]="GROUND_SCRD_V2=umax=0.5,cmax=1.0,dedupe=1"
V[AB1]="GROUND_SCRD_V2=qmin=0.5,absence=gated,prefix=min,both=1,umax=1.0,cmax=2.0,dedupe=1"
V[AB2]="GROUND_SCRD_V2=qmin=0.7,absence=gated,prefix=min,both=1,umax=0.5,cmax=1.0,dedupe=1"
V[confonly]="GROUND_SCRD_V2=qmin=0.5,absence=gated,prefix=min,both=1,umax=1.0,cmax=2.0,dedupe=1 GROUND_SCRD=0.3,0,8"   # gamma_v=0: no visual-absence penalty at all (conflict-only control)
for k in "${!V[@]}"; do
  $S R2R1$k 0 P0 "$B ${V[$k]}" "python scripts/recovery/r_scrd_trace.py --mode variant --variant R1_${k}_s0 --exp R1_pilot"
done
