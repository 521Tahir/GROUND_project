#!/bin/bash
# Idempotent GROUND-V4 resume (GPUs 8,9; queue_vn89): after a reboot, archive stale running/ entries of queue_vn89 whose process is
# gone (the evidence/baseline scripts are resumable, the chain resubmits them), restart the queue_vn89 daemon and the V4 chain.
export PATH="/home/tahirahmad/miniconda3/bin:$PATH"
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; Q=/ceph_data/tahirahmad/GROUND_v2/queue_vn89
L=/ceph_data/tahirahmad/GROUND_v2/logs/v4/chain.log; mkdir -p $Q/stale
if ! tmux has-session -t vn89_daemon 2>/dev/null; then
  for f in $Q/running/*.json; do [ -e "$f" ] || continue
    # stale = launched before the last boot (pids are reused after a reboot, so a /proc check is not reliable)
    stale=$(python3 -c "import json,sys,time;b=time.time()-float(open('/proc/uptime').read().split()[0]);print(int((json.load(open(sys.argv[1])).get('_launched_at') or 0) < b))" "$f")
    if [ "$stale" = 1 ]; then mv "$f" $Q/stale/; echo "[$(date -u +%FT%TZ)] resume: archived stale $(basename $f)" >> $L; fi
  done
  tmux new-session -d -s vn89_daemon "cd /home/tahirahmad/GROUND_project && source scripts/env.sh && export GROUND_QUEUE=$Q GROUND_GPUS=8,9 PYTHONUNBUFFERED=1 && python scripts/gpu_queue.py run --daemon >> /ceph_data/tahirahmad/GROUND_v2/logs/queue_vn89_daemon.log 2>&1"
  echo "[$(date -u +%FT%TZ)] resume: vn89 daemon started" >> $L
fi
if ! tmux has-session -t v4chain 2>/dev/null && ! grep -q "chain end" $L; then
  cd $C && tmux new-session -d -s v4chain "bash scripts/vnext/v4_chain.sh"
fi
if ! tmux has-session -t v4cost 2>/dev/null; then
  cd $C && tmux new-session -d -s v4cost "bash scripts/vnext/v4_cost_after_chain.sh"
fi
if ! tmux has-session -t v4tr 2>/dev/null; then
  cd $C && tmux new-session -d -s v4tr "bash scripts/vnext/v4_rerun_translators.sh"
fi
if ! tmux has-session -t v4cot 2>/dev/null; then
  cd $C && tmux new-session -d -s v4cot "bash scripts/vnext/v4_extra_cot.sh"
fi
if ! tmux has-session -t v4nl 2>/dev/null && ! grep -q "namelink rerun end" $L; then
  cd $C && tmux new-session -d -s v4nl "bash scripts/vnext/v4_namelink_rerun.sh"
fi
if ! tmux has-session -t v4pan 2>/dev/null && ! grep -q "SUBMIT V4J13panel_qwen32_r3" $L; then
  cd $C && tmux new-session -d -s v4pan "PANEL_JOB=V4J13panel_qwen32_r3 bash scripts/vnext/v4_panel_r2.sh"
fi
