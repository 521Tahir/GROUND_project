#!/bin/bash
# Re-runs the two translator jobs (first attempt failed: python-sat missing from envs/vllm12, fixed 2026-10-16) one at a time, each only when
# the queue is empty and GPUs 8/9 are idle (the chain's gpus_free waits on the same condition, so jobs never overlap). Never touches processes.
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; cd $C
Q=/ceph_data/tahirahmad/GROUND_v2/queue_vn89; LOG=/ceph_data/tahirahmad/GROUND_v2/logs/v4/chain.log; H=b83203f4b5_s0
PYV=/ceph_data/tahirahmad/GROUND_v2/envs/vllm12/bin/python
VENV="export HF_HUB_CACHE=/ceph_data/tahirahmad/GROUND_v2/data/hf/hub PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=8,9 OC_TP=2 VLLM_CACHE_ROOT=/ceph_data/tahirahmad/GROUND_v2/cache/vllm PYTHONPATH=$C/scripts/vnext/v4site:$C"
idle() { while true; do busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '($1==8||$1==9) && $2>1000' | wc -l)
    [ -z "$(ls $Q/running $Q/pending 2>/dev/null | grep json)" ] && [ "$busy" = 0 ] && return; sleep 30; done; }
for m in qwen25 qwen3; do
  J=V4J12tr_${m}_$([ $m = qwen3 ] && echo r3 || echo r2); [ -f $Q/done/${J}_$H.json ] && continue   # qwen3 r2 hit the context limit (fixed 2026-10-17)
  M=$([ $m = qwen25 ] && echo qwen25_32b || echo qwen3_32b)
  idle; bash scripts/vnext/submit89.sh $J 0 P0 "$VENV OC_MODEL=$M;" "$PYV scripts/vnext/oc_v4_translate_vllm.py" >> $LOG 2>&1; echo "[$(date -u +%FT%TZ)] SUBMIT $J (rerun)" >> $LOG
  while [ ! -f $Q/done/${J}_$H.json ] && [ ! -f $Q/failed/${J}_$H.json ]; do sleep 60; done
done
