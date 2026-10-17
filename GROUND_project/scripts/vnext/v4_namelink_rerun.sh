#!/bin/bash
# Harness fix 2026-10-17 (v4_prompts.definitions name link): after the step-by-step job finishes, seed its file too, then re-submit every
# affected completed job with its ORIGINAL command (+ OC_BENCHES/OC_VARIANTS restricted to the affected files) under a new run id; each job
# resumes and generates only the rows removed by v4_namelink_patch.py. One job at a time, only when the queue is empty and GPUs 8/9 idle.
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; cd $C
Q=/ceph_data/tahirahmad/GROUND_v2/queue_vn89; LOG=/ceph_data/tahirahmad/GROUND_v2/logs/v4/chain.log; H=b83203f4b5_s0
O=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v4/outputs
idle() { while true; do busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '($1==8||$1==9) && $2>1000' | wc -l)
    [ -z "$(ls $Q/running $Q/pending 2>/dev/null | grep json)" ] && [ "$busy" = 0 ] && return; sleep 30; done; }
COT=V4J9rs_qwen25_32b_cot
while [ ! -f $Q/done/${COT}_$H.json ] && [ ! -f $Q/failed/${COT}_$H.json ]; do sleep 60; done
[ -f $O/superseded_namelink_20261017/reason_sc_qwen25_32b_corrected_cot__partialmix_h.jsonl ] || \
  python3 scripts/vnext/v4_namelink_patch.py --apply $O/reason_sc_qwen25_32b_corrected_cot__partialmix_h.jsonl >> $LOG 2>&1
for J in V4J9rs_qwen3_32b V4J9rs_r1_32b V4J9rs_qwen25_32b $COT V4J10ro_qwen3_32b V4J10ro_r1_32b V4J6ic_qwen7b V4J7ic_qwen3vl8b_r2; do
  N=${J}_nl; [ -f $Q/done/${N}_$H.json ] && continue
  CMD=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['cmd'])" $Q/done/${J}_$H.json)
  case $J in V4J6ic*|V4J7ic*) X="OC_BENCHES=partialmix_h OC_VARIANTS=B1,B1f";; *) X="OC_BENCHES=partialmix_h";; esac
  CMD=$(python3 -c "import sys;c=sys.argv[1];i=c.rindex('; ');print(c[:i]+' '+sys.argv[2]+c[i:])" "$CMD" "$X")
  idle; sleep 20; idle
  (source scripts/env.sh && GROUND_QUEUE=$Q GROUND_GPUS=8,9 python scripts/gpu_queue.py submit --config configs/e03_ground_train_s0.yaml --exp $N --seeds 0 --priority P0 --cmd "$CMD") >> $LOG 2>&1
  echo "[$(date -u +%FT%TZ)] SUBMIT $N (name-link fix)" >> $LOG
  while [ ! -f $Q/done/${N}_$H.json ] && [ ! -f $Q/failed/${N}_$H.json ]; do sleep 60; done
done
echo "[$(date -u +%FT%TZ)] namelink rerun end" >> $LOG
