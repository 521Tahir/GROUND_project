#!/bin/bash
# Exploratory row (added 2026-10-16): Qwen2.5-32B-Instruct reasoning-only with the corrected prompt plus an explicit step-by-step
# instruction (OC_PROMPT=corrected_cot), SC x5. Submitted only when the queue is empty and GPUs 8/9 are idle. Never touches processes.
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; cd $C
Q=/ceph_data/tahirahmad/GROUND_v2/queue_vn89; LOG=/ceph_data/tahirahmad/GROUND_v2/logs/v4/chain.log; H=b83203f4b5_s0
PYV=/ceph_data/tahirahmad/GROUND_v2/envs/vllm12/bin/python
VENV="export HF_HUB_CACHE=/ceph_data/tahirahmad/GROUND_v2/data/hf/hub PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=8,9 OC_TP=2 VLLM_CACHE_ROOT=/ceph_data/tahirahmad/GROUND_v2/cache/vllm PYTHONPATH=$C/scripts/vnext/v4site:$C"
idle() { while true; do busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '($1==8||$1==9) && $2>1000' | wc -l)
    [ -z "$(ls $Q/running $Q/pending 2>/dev/null | grep json)" ] && [ "$busy" = 0 ] && return; sleep 30; done; }
J=V4J9rs_qwen25_32b_cot; [ -f $Q/done/${J}_$H.json ] && exit 0
idle; sleep 20; idle
bash scripts/vnext/submit89.sh $J 0 P0 "$VENV OC_MODEL=qwen25_32b OC_PROMPT=corrected_cot OC_SC=5;" "$PYV scripts/vnext/oc_v4_reason_vllm.py" >> $LOG 2>&1
echo "[$(date -u +%FT%TZ)] SUBMIT $J (exploratory)" >> $LOG
