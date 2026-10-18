#!/bin/bash
# Submits job 14 (cost, exclusive) once the V4 chain has ended and the queue + GPUs 8/9 are idle. Never touches other processes.
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; cd $C
Q=/ceph_data/tahirahmad/GROUND_v2/queue_vn89; LOG=/ceph_data/tahirahmad/GROUND_v2/logs/v4/chain.log
[ -f $Q/done/V4J14cost_b83203f4b5_s0.json ] && exit 0
until grep -q "chain end" $LOG; do sleep 300; done
# exclusive timing: also wait for the name-link reruns and the Qwen-32B panel rerun (2026-10-18)
until grep -q "namelink rerun end" $LOG && [ -f $Q/done/V4J13panel_qwen32_r2_b83203f4b5_s0.json -o -f $Q/failed/V4J13panel_qwen32_r2_b83203f4b5_s0.json ]; do sleep 300; done
while true; do busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '($1==8||$1==9) && $2>1000' | wc -l)
  [ -z "$(ls $Q/running $Q/pending 2>/dev/null | grep json)" ] && [ "$busy" = 0 ] && break; sleep 120; done
bash scripts/vnext/submit89.sh V4J14cost 0 P0 "export HF_HUB_CACHE=/ceph_data/tahirahmad/GROUND_v2/data/hf/hub PYTHONUNBUFFERED=1;" "python scripts/vnext/oc_v4_cost.py" >> $LOG 2>&1
echo "[$(date -u +%FT%TZ)] SUBMIT V4J14cost" >> $LOG
