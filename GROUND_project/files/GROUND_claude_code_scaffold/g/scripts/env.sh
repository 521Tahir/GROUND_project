#!/usr/bin/env bash
# Source this from every script and every interactive session.
export GROUND_ROOT=/home/tahirahmad/GROUND_project

# Ceph path contains a space: "/ceph_data/tahir ahmad".
# Create the symlink once, then use it everywhere:
#   ln -sfn "/ceph_data/tahir ahmad" /ceph_data/tahir_ahmad
export GROUND_CEPH=/ceph_data/tahir_ahmad
if [ ! -e "$GROUND_CEPH" ]; then
  echo "WARN: $GROUND_CEPH missing. Create it with:"
  echo "  ln -sfn \"/ceph_data/tahir ahmad\" /ceph_data/tahir_ahmad"
  export GROUND_CEPH="/ceph_data/tahir ahmad"   # fallback; quote every use
fi

export GROUND_DATA="$GROUND_CEPH/data"
export GROUND_CKPT="$GROUND_CEPH/checkpoints"
export GROUND_LOGS="$GROUND_CEPH/logs"
export GROUND_RESULTS="$GROUND_CEPH/results"
export GROUND_QUEUE="$GROUND_CEPH/queue"

export HF_HOME="$GROUND_DATA/hf"
export TORCH_HOME="$GROUND_DATA/torch"
export TRITON_CACHE_DIR="$GROUND_DATA/triton"
export WANDB_MODE=offline
export WANDB_DIR="$GROUND_LOGS/wandb"

export GROUND_GPUS="5,6,7,8,9"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

mkdir -p "$GROUND_DATA" "$GROUND_CKPT" "$GROUND_LOGS" "$GROUND_RESULTS" \
         "$GROUND_QUEUE/pending" "$GROUND_QUEUE/running" "$GROUND_QUEUE/done" "$GROUND_QUEUE/failed"
