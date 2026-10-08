#!/bin/bash
# usage: fulldev_submit.sh <tag> "<GROUND_SCRD_V2 spec or empty>" "<seeds e.g. 0,1,2>" [split=dev_captions_200] [exp=R1_fulldev] [extra env]
source /home/tahirahmad/GROUND_project/scripts/env.sh
S=/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/code/GROUND_project/scripts/recovery/submit.sh
tag=$1; spec=$2; seeds=$3; split=${4:-dev_captions_200}; exp=${5:-R1_fulldev}; extra=${6:-}
B="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_FUSION=0.535,0.875,0.077 GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0 GROUND_SCRD=0.3,2,8 GROUND_CRD_RESET=1"
IFS=, read -ra SD <<< "$seeds"
for s in "${SD[@]}"; do
  v=""; [ -n "$spec" ] && v="GROUND_SCRD_V2=$spec"
  $S R2FD${tag}s${s}$(echo $split | tr -d '_' | cut -c1-8) $s P0 "$B $v $extra" "python scripts/recovery/r_scrd_trace.py --mode variant --ckpt gx23_s$s --split $split --variant ${tag}_s${s} --exp $exp"
done
