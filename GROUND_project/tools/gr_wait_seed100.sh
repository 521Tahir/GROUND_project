#!/bin/bash
cd /home/tahirahmad/GROUND_project
for i in $(seq 1 120); do
  for g in 5 7 4 8 9 6 0 1 2 3; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g 2>/dev/null)
    if [ -n "$used" ] && [ "$used" -lt 2000 ]; then
      echo "[WAIT] launching seed100 on free GPU $g"
      exec bash tools/gr_train.sh $g 100
    fi
  done
  sleep 30
done
