#!/bin/bash
# GROUND V5 confirmatory job chain on GPUs 8,9 (queue_vn89). Waits for the pre-registration LOCKED marker, then submits, in order:
#   V5J3ev_mllm  Qwen2.5-VL-7B leaf margins on the V5 images          V5J3ev_det   OWLv2 (+tiles) and Grounding-DINO on the V5 images
#   V5J4pm       PartialMix-V5 in-context B1-c-open (7B)               V5J5bool     Bool-V5 B0/B1/B1-c margins (7B)
#   V5J6comp     Bool-V5 B2-32B-CoT translator (4-bit, 2,400 tokens)    V5J7direct   Bool-V5 direct CoT 7B (800-question TEST subset)
# Submits through submit89.sh only; never touches other processes. A failed job is logged; the chain continues. Log: logs/v5/chain.log
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; cd $C
W=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z; OV=$W/ontocontrol/v5
Q=/ceph_data/tahirahmad/GROUND_v2/queue_vn89; LOG=/ceph_data/tahirahmad/GROUND_v2/logs/v5/chain.log; H=b83203f4b5_s0
CEPH="export HF_HUB_CACHE=/ceph_data/tahirahmad/GROUND_v2/data/hf/hub PYTHONUNBUFFERED=1"
log() { echo "[$(date -u +%FT%TZ)] $*" >> $LOG; }
wait_job() { while [ ! -f $Q/done/$1_$H.json ] && [ ! -f $Q/failed/$1_$H.json ]; do sleep 60; done
             if [ -f $Q/done/$1_$H.json ]; then log "DONE $1"; else log "FAILED $1"; fi; }
isdone() { [ -f $Q/done/$1_$H.json ]; }
sub() { if isdone "$1"; then log "SKIP (already done) $1"; return; fi
        bash scripts/vnext/submit89.sh "$1" 0 P0 "$2" "$3" >> $LOG 2>&1; log "SUBMIT $1"; }
while [ ! -f $OV/LOCKED ]; do sleep 60; done; log "chain start (lock: $(cat $OV/LOCKED))"
sub V5J3ev_mllm "$CEPH OC_V5_SET=v5 OC_V5_MODE=mllm;" "python scripts/vnext/oc_v5_evidence.py"
sub V5J3ev_det  "$CEPH OC_V5_SET=v5 OC_V5_MODE=det;"  "python scripts/vnext/oc_v5_evidence.py"
wait_job V5J3ev_mllm; wait_job V5J3ev_det
sub V5J4pm   "$CEPH OC_PM_SET=v5;" "python scripts/vnext/oc_v3_partial.py"
sub V5J5bool "$CEPH OC_ODIR=$OV OC_BOOL_SFX=boolv3 OC_BOOL_MODE=baselines;" "python scripts/vnext/oc_bool_gpu.py"
wait_job V5J4pm; wait_job V5J5bool
sub V5J6comp   "$CEPH OC_ODIR=$OV OC_BOOL_SFX=boolv3 OC_BOOL_MODE=compile OC_COMPILER=Qwen/Qwen2.5-32B-Instruct OC_COT=1 OC_MAXTOK=2400;" "python scripts/vnext/oc_bool_gpu.py"
sub V5J7direct "$CEPH OC_ODIR=$OV OC_BOOL_SFX=boolv3 OC_BOOL_MODE=direct OC_MAXTOK=1024;" "python scripts/vnext/oc_bool_gpu.py"
wait_job V5J6comp; wait_job V5J7direct
log "chain end"
