#!/usr/bin/env bash
# Source this from every script and every interactive session.
export GROUND_ROOT=/home/tahirahmad/GROUND_project

# NOTE (deviation from scaffold, recorded in docs/DECISIONS.md): on this box the
# Ceph path is /ceph_data/tahirahmad — no space, no symlink needed. The v2 run
# tree lives under GROUND_v2 to keep v1 artifacts (GROUND/) untouched.
export GROUND_CEPH=/ceph_data/tahirahmad/GROUND_v2
export GROUND_DATA="$GROUND_CEPH/data"
export GROUND_CKPT="$GROUND_CEPH/checkpoints"
export GROUND_LOGS="$GROUND_CEPH/logs"
export GROUND_RESULTS="$GROUND_CEPH/results"
export GROUND_QUEUE="$GROUND_CEPH/queue"

# DECISION: keep the already-populated HF cache in ~/.cache/huggingface.
# All benchmark datasets + backbone checkpoints are cached there (MuSLR alone
# took hours through IP rate limits). Pin it EXPLICITLY — a stale scaffold
# export of HF_HOME=/ceph_data/tahir_ahmad/... may linger in session envs.
export HF_HOME="$HOME/.cache/huggingface"
unset HF_DATASETS_CACHE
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

# cron/reboot contexts lack conda in PATH — ensure jobs can find python
export PATH="/home/tahirahmad/miniconda3/bin:$PATH"
