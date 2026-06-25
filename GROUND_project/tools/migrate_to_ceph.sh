#!/bin/bash
# ============================================================================
# Migrate HF cache + datasets to /ceph_data and symlink back, freeing local disk.
# PRECONDITIONS (script verifies):
#   1. /ceph_data/tahirahmad is writable by this login (run the chown first).
#   2. No GROUND train/eval jobs are running (don't move an open cache).
# Safe: rsync -> verify -> swap symlink -> only then delete local copy.
# ============================================================================
set -euo pipefail
CEPH=/ceph_data/tahirahmad
HF_LOCAL=$HOME/.cache/huggingface
HF_CEPH=$CEPH/hf_cache

echo "### MIGRATE TO CEPH $(date) ###"

# --- 1. write access ---
if ! touch "$CEPH/.wt" 2>/dev/null; then
  echo "ABORT: $CEPH not writable. Run:  sudo chown -R $(id -u):$(id -g) $CEPH"; exit 1
fi
rm -f "$CEPH/.wt"

# --- 2. no running jobs ---
if pgrep -f "train_ground.py|eval_one_seed.py" >/dev/null; then
  echo "ABORT: training/eval jobs still running. Wait for them to finish."; exit 1
fi

# --- 3. already a symlink? ---
if [ -L "$HF_LOCAL" ]; then
  echo "Already migrated: $HF_LOCAL -> $(readlink -f "$HF_LOCAL")"; exit 0
fi

mkdir -p "$HF_CEPH"
echo "[1/4] rsync $HF_LOCAL -> $HF_CEPH (this moves ~193G, be patient)..."
rsync -a --info=progress2 "$HF_LOCAL/" "$HF_CEPH/"

echo "[2/4] verify sizes match..."
src=$(du -s "$HF_LOCAL" | cut -f1); dst=$(du -s "$HF_CEPH" | cut -f1)
echo "   local=$src  ceph=$dst (1K-blocks)"
# allow small slack for fs differences
if [ "$dst" -lt $(( src * 95 / 100 )) ]; then
  echo "ABORT: ceph copy smaller than expected; keeping local copy."; exit 1
fi

echo "[3/4] swap: backup local, symlink to ceph..."
mv "$HF_LOCAL" "${HF_LOCAL}.old"
ln -s "$HF_CEPH" "$HF_LOCAL"

echo "[4/4] free local space (delete backup)..."
rm -rf "${HF_LOCAL}.old"

# persist HF_HOME for good measure
if ! grep -q "HF_HOME=$HF_CEPH" "$HOME/.bashrc" 2>/dev/null; then
  echo "export HF_HOME=$HF_CEPH" >> "$HOME/.bashrc"
fi
echo "DONE. $HF_LOCAL -> $(readlink -f "$HF_LOCAL")"
df -h / | tail -1
