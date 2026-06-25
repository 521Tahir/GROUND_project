#!/bin/bash
# Print the index of the first GPU (from a candidate list) with >= REQ_MB free.
# Blocks/polls until one is available — never gives up (OOM-resilient).
# Usage: gpu=$(bash tools/gpu_wait.sh "0 1 2 3" 20000)
CANDIDATES="${1:-0 1 2 3 4 5 6 7 8 9}"
REQ_MB="${2:-20000}"
while true; do
  for g in $CANDIDATES; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g" 2>/dev/null)
    if [ -n "$free" ] && [ "$free" -ge "$REQ_MB" ]; then
      echo "$g"
      exit 0
    fi
  done
  sleep 20
done
