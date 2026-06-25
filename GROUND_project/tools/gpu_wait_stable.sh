#!/bin/bash
# Print index of first GPU (from list) that stays >= REQ_MB free across NEED consecutive
# polls (defeats the transient val->test free gap that causes co-tenancy). Never gives up.
# Usage: gpu=$(bash tools/gpu_wait_stable.sh "5 6 7 8 9" 44000 4)
CANDIDATES="${1:-5 6 7 8 9}"; REQ_MB="${2:-44000}"; NEED="${3:-4}"
declare -A streak
while true; do
  for g in $CANDIDATES; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" 2>/dev/null)
    if [ -n "$free" ] && [ "$free" -ge "$REQ_MB" ]; then
      streak[$g]=$(( ${streak[$g]:-0} + 1 ))
      if [ "${streak[$g]}" -ge "$NEED" ]; then echo "$g"; exit 0; fi
    else
      streak[$g]=0
    fi
  done
  sleep 8
done
