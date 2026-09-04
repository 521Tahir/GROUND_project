#!/usr/bin/env bash
# run_multistage_all_gpus.sh
# GROUND v2 Improved Training — launches 3 seeds in parallel.
#
# GPU allocation (ONLY GPUs 5-9 used):
#   seed 13  → GPUs 5,6  (torchrun 2-GPU DDP)
#   seed 42  → GPUs 7,8  (torchrun 2-GPU DDP)
#   seed 100 → GPU  9    (single GPU)
#
# Usage:  bash tools/run_multistage_all_gpus.sh [--epochs N] [--max-train N]
#
# Logs saved under:
#   logs/improved_train_s{seed}.log  (local)
#   /ceph_data/tahirahmad/GROUND/logs/improved_train_s{seed}.log  (ceph, if writable)

set -euo pipefail
cd "$(dirname "$0")/.."

# ── Defaults ──────────────────────────────────────────────
EPOCHS=3
MAX_TRAIN=3000
MAX_EVAL=600

while [[ $# -gt 0 ]]; do
  case "$1" in
    --epochs)   EPOCHS="$2"; shift 2 ;;
    --max-train) MAX_TRAIN="$2"; shift 2 ;;
    --max-eval) MAX_EVAL="$2"; shift 2 ;;
    *) echo "[WARN] unknown arg: $1"; shift ;;
  esac
done

echo "======================================================="
echo "GROUND v2 Improved Training"
echo "  epochs=${EPOCHS}  max_train=${MAX_TRAIN}  max_eval=${MAX_EVAL}"
echo "======================================================="

# ── Log dir ───────────────────────────────────────────────
LOG_LOCAL="logs"
LOG_CEPH="/ceph_data/tahirahmad/GROUND/logs"
mkdir -p "${LOG_LOCAL}"
if mkdir -p "${LOG_CEPH}" 2>/dev/null; then
  LOG_DIR="${LOG_CEPH}"
else
  LOG_DIR="${LOG_LOCAL}"
fi
echo "Log directory: ${LOG_DIR}"

# ── GPU availability check ────────────────────────────────
check_gpu() {
  local idx=$1
  local free_mb
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
               --id="$idx" 2>/dev/null | tr -d ' ')
  if [[ -z "${free_mb}" ]]; then
    echo "[WARN] GPU ${idx} not visible"; return 1
  fi
  if [[ "${free_mb}" -lt 20000 ]]; then
    echo "[WARN] GPU ${idx} has only ${free_mb} MiB free — may OOM"; return 0
  fi
  echo "[OK]   GPU ${idx}: ${free_mb} MiB free"
}

echo ""
echo "GPU status:"
for g in 5 6 7 8 9; do check_gpu $g; done
echo ""

# ── Common Python args ────────────────────────────────────
PYARGS="--epochs ${EPOCHS} --max-train ${MAX_TRAIN} --max-eval ${MAX_EVAL}"
SCRIPT="tools/train_ground_improved.py"

# ── Seed 13 — GPUs 5,6 — torchrun 2-GPU DDP ─────────────
LOG_13="${LOG_DIR}/improved_train_s13.log"
echo "Launching seed=13 on GPUs 5,6 → ${LOG_13}"
CUDA_VISIBLE_DEVICES=5,6 \
  torchrun --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint=localhost:29600 \
  "${SCRIPT}" --seed 13 ${PYARGS} \
  > "${LOG_13}" 2>&1 &
PID_13=$!
echo "  PID=${PID_13}"

# ── Seed 42 — GPUs 7,8 — torchrun 2-GPU DDP ─────────────
LOG_42="${LOG_DIR}/improved_train_s42.log"
echo "Launching seed=42 on GPUs 7,8 → ${LOG_42}"
CUDA_VISIBLE_DEVICES=7,8 \
  torchrun --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint=localhost:29601 \
  "${SCRIPT}" --seed 42 ${PYARGS} \
  > "${LOG_42}" 2>&1 &
PID_42=$!
echo "  PID=${PID_42}"

# ── Seed 100 — GPU 9 — single GPU ────────────────────────
LOG_100="${LOG_DIR}/improved_train_s100.log"
echo "Launching seed=100 on GPU 9 → ${LOG_100}"
CUDA_VISIBLE_DEVICES=9 \
  python3 "${SCRIPT}" --seed 100 ${PYARGS} \
  > "${LOG_100}" 2>&1 &
PID_100=$!
echo "  PID=${PID_100}"

echo ""
echo "All 3 seeds launched. Waiting for completion..."
echo ""

# ── Wait + status ─────────────────────────────────────────
wait_with_status() {
  local pid=$1 seed=$2 logfile=$3
  if wait "${pid}"; then
    echo "[DONE] seed=${seed}  (pid=${pid}) — SUCCESS"
  else
    local code=$?
    echo "[FAIL] seed=${seed}  (pid=${pid}) — exit code ${code}"
    echo "       Last 20 lines of ${logfile}:"
    tail -20 "${logfile}" | sed 's/^/    /'
    return 1
  fi
}

ALL_OK=true
wait_with_status ${PID_13}  13  "${LOG_13}"  || ALL_OK=false
wait_with_status ${PID_42}  42  "${LOG_42}"  || ALL_OK=false
wait_with_status ${PID_100} 100 "${LOG_100}" || ALL_OK=false

# ── Aggregate and print Table 2 ───────────────────────────
echo ""
echo "======================================================="
echo "FINAL TABLE 2 — GROUND-v2-improved  (all seeds)"
echo "======================================================="

SUMDIR_CEPH="/ceph_data/tahirahmad/GROUND/outputs"
SUMDIR_LOCAL="outputs"

python3 - <<'PYEOF'
import json, sys
from pathlib import Path

seeds = [13, 42, 100]
ds_order = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
ds_label  = ["POPE F1", "A-OKVQA", "OK-VQA", "GQA", "ScienceQA", "MMMU", "MuSLR"]

search_dirs = [
    Path("/ceph_data/tahirahmad/GROUND/outputs"),
    Path("outputs/ground_v2_improved/outputs"),
    Path("outputs"),
]

all_results = {}
for seed in seeds:
    for d in search_dirs:
        p = d / f"improved_s{seed}_summary.json"
        if p.exists():
            data = json.loads(p.read_text())
            all_results[seed] = data.get("results", {})
            break

if not all_results:
    print("[WARN] No summary JSON found. Check log files for per-seed results.")
    sys.exit(0)

# Aggregate across seeds
print(f"{'Dataset':<14}", end="")
for seed in seeds:
    print(f"  seed{seed:>4}", end="")
print(f"  {'Mean':>8}")
print("-" * (14 + len(seeds)*10 + 10))

col_means = {ds: [] for ds in ds_order}
for ds, label in zip(ds_order, ds_label):
    print(f"  {label:<12}", end="")
    for seed in seeds:
        v = all_results.get(seed, {}).get(ds, None)
        if v is not None:
            print(f"  {v:>8.1f}", end="")
            col_means[ds].append(v)
        else:
            print(f"  {'—':>8}", end="")
    avg = sum(col_means[ds])/max(len(col_means[ds]),1) if col_means[ds] else None
    print(f"  {avg:>8.1f}" if avg is not None else f"  {'—':>8}")

print("-" * (14 + len(seeds)*10 + 10))
all_vals = [v for vs in col_means.values() for v in vs]
overall = sum(all_vals)/max(len(all_vals),1) if all_vals else 0
print(f"  {'Overall Mean':<12}  {'':>8}  {'':>8}  {'':>8}  {overall:>8.1f}")
PYEOF

if $ALL_OK; then
  echo ""
  echo "[OK] All seeds completed successfully."
else
  echo ""
  echo "[PARTIAL] Some seeds failed. See logs above."
  exit 1
fi
