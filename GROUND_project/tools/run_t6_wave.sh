#!/bin/bash
# run_t6_wave.sh — launch a wave of Table-6 ablation trainings.
# Usage: bash tools/run_t6_wave.sh "full:13:5" "full:42:6" "full:100:7" ...
# Each arg is variant:seed:gpu. One run per GPU (never co-tenant).
cd "$(dirname "$0")/.."
LOGDIR=/ceph_data/tahirahmad/GROUND/logs
mkdir -p "$LOGDIR"
for spec in "$@"; do
  IFS=: read -r variant seed gpu <<< "$spec"
  log="$LOGDIR/t6_${variant}_s${seed}.log"
  # refuse to launch on a busy GPU
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu")
  if [ "$used" -gt 2000 ]; then
    echo "SKIP $spec — GPU $gpu busy (${used} MiB used)"
    continue
  fi
  CUDA_VISIBLE_DEVICES=$gpu PYTORCH_ALLOC_CONF=expandable_segments:True \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    nohup python tools/train_table6_ablation.py \
      --variant "$variant" --seed "$seed" \
      > "$log" 2>&1 &
  echo "LAUNCHED $variant s$seed on GPU $gpu (pid $!) → $log"
  sleep 5
done
