#!/bin/bash
# run_t6_eval_queue.sh — run held-out evals sequentially on one pinned GPU.
# Usage: bash tools/run_t6_eval_queue.sh <gpu> "ckpt:variant:seed" ...
#   e.g. bash tools/run_t6_eval_queue.sh 7 "t6:full:13" "improved:-:13" "backbone:-:42"
cd "$(dirname "$0")/.."
GPU=$1; shift
LOGDIR=/ceph_data/tahirahmad/GROUND/logs
for spec in "$@"; do
  IFS=: read -r ckpt variant seed <<< "$spec"
  vargs=""
  [ "$variant" != "-" ] && vargs="--variant $variant"
  tag="${ckpt}$( [ "$variant" != "-" ] && echo "_${variant}" )"
  log="$LOGDIR/t6_heldout_${tag}_s${seed}.log"
  echo "[queue gpu$GPU] $spec → $log"
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_ALLOC_CONF=expandable_segments:True \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python tools/eval_t6_heldout.py --ckpt "$ckpt" $vargs --seed "$seed" \
    > "$log" 2>&1
  echo "[queue gpu$GPU] $spec exit=$?"
done
echo "[queue gpu$GPU] ALL EVALS DONE"
