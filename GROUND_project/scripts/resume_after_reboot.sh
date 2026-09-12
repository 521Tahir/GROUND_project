#!/bin/bash
# cron has a minimal PATH — make conda python visible for every child
export PATH="/home/tahirahmad/miniconda3/bin:$PATH"
# Resume the GROUND experiment campaign after a reboot / power loss.
# The queue is file-based ($GROUND_CEPH/queue/{pending,running,done,failed}),
# so no work is lost: this script re-arms the daemon and re-queues any job
# that was mid-flight when power died (its running/ entry has a dead PID).
#
#   bash scripts/resume_after_reboot.sh
# Idempotent — safe to run when everything is already up.
set -u
source "$(dirname "$0")/env.sh"
cd "$GROUND_ROOT"

# 1. re-queue orphans of the crash: running/ entries whose PID is gone and
#    whose log has no completion marker go back to pending (same run_id)
python3 - <<'EOF'
import json, os, glob, datetime
Q = os.environ["GROUND_CEPH"] + "/queue"
requeued = done = alive = 0
for f in glob.glob(Q + "/running/*.json"):
    j = json.load(open(f))
    pid = j.get("pid")
    if pid and os.path.exists(f"/proc/{pid}"):
        alive += 1
        continue
    rid = j["run_id"]
    log = os.environ["GROUND_LOGS"] + f"/{rid}.log"
    tail = open(log).read()[-2000:] if os.path.exists(log) else ""
    j["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if "→ /ceph_data" in tail or "TRAINING COMPLETE" in tail:
        j["note"] = "reaped at reboot-resume: completed before shutdown"
        open(Q + f"/done/{rid}.json", "w").write(json.dumps(j, indent=2))
        done += 1
    else:
        j["note"] = "re-queued at reboot-resume: interrupted by shutdown"
        j["attempts"] = 0
        open(Q + f"/pending/{rid}.json", "w").write(json.dumps(j, indent=2))
        requeued += 1
    os.unlink(f)
print(f"resume: reaped {done} finished, re-queued {requeued} interrupted, "
      f"{alive} still alive")
EOF

# 2. restart the queue daemon if not running
if ! ls /proc/[0-9]*/fd 2>/dev/null | xargs -I{} true; then :; fi
if ! pgrep -f "gpu_queue.py run --daemon" >/dev/null 2>&1; then
  daemon_up=0
  for p in /proc/[0-9]*; do
    exe=$(readlink "$p/exe" 2>/dev/null)
    [[ "$exe" == *python* ]] || continue
    if ls -l "$p/fd" 2>/dev/null | grep -q queue_daemon3; then daemon_up=1; break; fi
  done
  if [ "$daemon_up" = 0 ]; then
    setsid bash -c "source $GROUND_ROOT/scripts/env.sh; cd $GROUND_ROOT; exec /home/tahirahmad/miniconda3/bin/python -u scripts/gpu_queue.py run --daemon" \
      >> "$GROUND_LOGS/queue_daemon3.log" 2>&1 < /dev/null &
    echo "resume: queue daemon restarted"
  fi
fi

# 3. restart the periodic backup loop if not running
if ! ls /proc/[0-9]*/cmdline 2>/dev/null | xargs grep -ls ground_backup_loop 2>/dev/null | head -1 >/dev/null; then
  setsid bash "$GROUND_ROOT/scripts/backup_loop.sh" \
    >> "$GROUND_LOGS/backup_loop.log" 2>&1 < /dev/null &
  echo "resume: backup loop restarted"
fi
# 4. restart the consolidated eval-handoff watcher if not running
if ! ls /proc/[0-9]*/cmdline 2>/dev/null | xargs grep -ls ground_eval_handoffs 2>/dev/null | head -1 >/dev/null; then
  setsid bash "$GROUND_ROOT/scripts/eval_handoffs.sh" \
    >> "$GROUND_LOGS/eval_handoffs.log" 2>&1 < /dev/null &
  echo "resume: eval-handoff watcher restarted"
fi
echo "resume: done"
