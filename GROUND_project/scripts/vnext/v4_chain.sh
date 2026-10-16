#!/bin/bash
# GROUND-V4 job chain on GPUs 8,9 (queue_vn89). Submits jobs through submit89.sh only; never touches other processes.
# Two-GPU vLLM jobs are submitted only when the queue is empty AND GPUs 8 and 9 both use < 1 GB (prevents the start-up OOM seen in J1).
# A failed job is logged and the chain continues; failures are fixed and re-submitted by hand. Log: logs/v4/chain.log
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; cd $C
Q=/ceph_data/tahirahmad/GROUND_v2/queue_vn89; LOG=/ceph_data/tahirahmad/GROUND_v2/logs/v4/chain.log; H=b83203f4b5_s0
PYV=/ceph_data/tahirahmad/GROUND_v2/envs/vllm12/bin/python
CEPH="export HF_HUB_CACHE=/ceph_data/tahirahmad/GROUND_v2/data/hf/hub PYTHONUNBUFFERED=1"
VENV="$CEPH CUDA_VISIBLE_DEVICES=8,9 OC_TP=2 VLLM_CACHE_ROOT=/ceph_data/tahirahmad/GROUND_v2/cache/vllm PYTHONPATH=$C/scripts/vnext/v4site:$C"
log() { echo "[$(date -u +%FT%TZ)] $*" >> $LOG; }
wait_job() { while [ ! -f $Q/done/$1_$H.json ] && [ ! -f $Q/failed/$1_$H.json ]; do sleep 60; done
             if [ -f $Q/done/$1_$H.json ]; then log "DONE $1"; else log "FAILED $1"; fi; }
gpus_free() { while true; do
    busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '($1==8||$1==9) && $2>1000' | wc -l)
    [ -z "$(ls $Q/running $Q/pending 2>/dev/null | grep json)" ] && [ "$busy" = 0 ] && return; sleep 60; done; }
isdone() { [ -f $Q/done/$1_$H.json ]; }
sub() { if isdone "$1"; then log "SKIP (already done) $1"; return; fi
        bash scripts/vnext/submit89.sh "$1" 0 P0 "$2" "$3" >> $LOG 2>&1; log "SUBMIT $1"; }
two() { if isdone "$1"; then log "SKIP (already done) $1"; return; fi; gpus_free; sub "$1" "$VENV $2;" "$PYV scripts/vnext/$3"; wait_job "$1"; }
log "chain start"
two V4J1hypo_r4 "" oc_v4_hyponyms.py
# hyponym probes (resumable evidence: only m7_hypo / owl_hypo are missing)
isdone V4J2ev_mllm_hypo && isdone V4J2ev_det_hypo || gpus_free
sub V4J2ev_mllm_hypo "$CEPH OC_V4_MODE=mllm;" "python scripts/vnext/oc_v4_evidence.py"
sub V4J2ev_det_hypo "$CEPH OC_V4_MODE=det;" "python scripts/vnext/oc_v4_evidence.py"
wait_job V4J2ev_mllm_hypo; wait_job V4J2ev_det_hypo
# in-context 7B / 8B (one GPU each), then the Qwen3-VL-8B ablation evidence
sub V4J6ic_qwen7b "$CEPH OC_MODEL=qwen7b;" "python scripts/vnext/oc_v4_incontext_hf.py"
sub V4J7ic_qwen3vl8b "$CEPH OC_MODEL=qwen3vl8b;" "python scripts/vnext/oc_v4_incontext_hf.py"
wait_job V4J6ic_qwen7b
sub V4J4ev_q3 "$CEPH OC_V4_MODE=q3;" "python scripts/vnext/oc_v4_evidence.py"
wait_job V4J7ic_qwen3vl8b; wait_job V4J4ev_q3
# two-GPU vLLM jobs, one at a time
two V4J12tr_qwen25 "OC_MODEL=qwen25_32b" oc_v4_translate_vllm.py
two V4J12tr_qwen3 "OC_MODEL=qwen3_32b" oc_v4_translate_vllm.py
for m in qwen3_32b r1_32b qwen25_32b; do two V4J9rs_$m "OC_MODEL=$m OC_PROMPT=corrected OC_SC=5" oc_v4_reason_vllm.py; done
for m in qwen3_32b r1_32b qwen25_32b; do two V4J10ro_$m "OC_MODEL=$m OC_PROMPT=original OC_SC=1" oc_v4_reason_vllm.py; done
for m in qwen3_32b r1_32b qwen25_32b; do two V4J11or_$m "OC_MODEL=$m OC_PROMPT=corrected OC_SC=1 OC_EVID=oracle" oc_v4_reason_vllm.py; done
two V4J8vl32b "OC_VARIANTS=B1,B1f,cot" oc_v4_incontext_vllm.py
two V4J13panel_qwen32 "OC_PANEL=qwen32" oc_v4_panel.py
# panel: InternVL2.5-8B (vLLM, one GPU) and Llama-3.2-11B-Vision (HF main env, one GPU); both models live in the home HF cache
gpus_free
sub V4J13panel_internvl8 "export PYTHONUNBUFFERED=1 VLLM_CACHE_ROOT=/ceph_data/tahirahmad/GROUND_v2/cache/vllm PYTHONPATH=$C/scripts/vnext/v4site:$C OC_PANEL=internvl8;" "$PYV scripts/vnext/oc_v4_panel.py"
sub V4J13panel_llama11 "export PYTHONUNBUFFERED=1 OC_PANEL=llama11;" "python scripts/vnext/oc_v4_panel.py"
wait_job V4J13panel_internvl8; wait_job V4J13panel_llama11
log "chain end"
