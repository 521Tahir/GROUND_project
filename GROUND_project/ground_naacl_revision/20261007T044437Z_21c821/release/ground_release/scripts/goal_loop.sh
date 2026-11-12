#!/usr/bin/env bash
# Re-invoke /goal until the completion criteria are met.
#
# A slash command is one turn; persistence comes from state on disk. This wrapper
# re-invokes it so work continues across context limits. Run inside tmux:
#   tmux new -s ground
#   bash scripts/goal_loop.sh 2>&1 | tee -a "$GROUND_LOGS/goal_loop.log"
#
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$GROUND_ROOT"

MAX_ITERS="${MAX_ITERS:-200}"
SLEEP_BETWEEN="${SLEEP_BETWEEN:-60}"

for i in $(seq 1 "$MAX_ITERS"); do
  echo "=============================================================="
  echo "  /goal iteration $i/$MAX_ITERS   $(date -Is)"
  echo "=============================================================="

  claude --dangerously-skip-permissions -p "/goal" --output-format text || {
    echo "claude exited non-zero; sleeping 5m before retry"; sleep 300; continue; }

  # Stop when the register has no P0 work left AND every number verifies.
  if ! grep -qE '\|\s*P0\s*\|\s*(TODO|RUNNING|FAILED)\s*\|' docs/EXPERIMENT_REGISTER.md; then
    if python scripts/verify_results.py --strict; then
      echo "COMPLETE: all P0 done and results verified at $(date -Is)"
      break
    fi
    echo "P0 register clear but verification failed — continuing."
  fi

  sleep "$SLEEP_BETWEEN"
done
