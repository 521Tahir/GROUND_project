#!/bin/bash
# ground_backup_loop — periodic backup of checkpoints, logs, results, queue
# state, and the git repo to $GROUND_CEPH/backup/ (rsync, incremental).
# Runs forever; started by resume_after_reboot.sh or by hand:
#   setsid bash scripts/backup_loop.sh >> $GROUND_LOGS/backup_loop.log 2>&1 &
set -u
source "$(dirname "$0")/env.sh"
DEST="$GROUND_CEPH/backup"
mkdir -p "$DEST"
while true; do
  ts=$(date -u +%FT%H:%M)
  rsync -a --delete-excluded "$GROUND_CKPT/"    "$DEST/checkpoints/"  2>/dev/null
  rsync -a "$GROUND_RESULTS/" "$DEST/results/"  2>/dev/null
  rsync -a "$GROUND_LOGS/"    "$DEST/logs/"     2>/dev/null
  rsync -a "$GROUND_CEPH/queue/" "$DEST/queue/" 2>/dev/null
  rsync -a --exclude outputs --exclude data --exclude logs \
        "$GROUND_ROOT/" "$DEST/repo/"           2>/dev/null
  echo "[$ts] backup pass complete"
  sleep 21600   # every 6 h
done
