#!/usr/bin/env bash
# Evaluate all 3 improved checkpoints in parallel on GPUs 5, 6, 7
# Reads trained LoRA + GROUND adapter, runs fixed eval (GQA/SciQA/MMMU/MuSLR bugs fixed)
set -euo pipefail
setproctitle "Tahir_ground-Eval" 2>/dev/null || true

LOGDIR="/ceph_data/tahirahmad/GROUND/logs"
CKPT_BASE="/ceph_data/tahirahmad/GROUND/checkpoints"
SCRIPT="tools/train_ground_improved.py"

mkdir -p "$LOGDIR"

echo "=== GROUND v2 Improved — Eval-Only (fixed parsers) ==="
echo "Seeds: 13 (GPU5), 42 (GPU6), 100 (GPU7)"
echo "Started: $(date)"

CUDA_VISIBLE_DEVICES=5 python3 "$SCRIPT" \
    --seed 13 --eval-only \
    --checkpoint "$CKPT_BASE/improved_s13" \
    > "$LOGDIR/eval_improved_s13.log" 2>&1 &
PID13=$!

CUDA_VISIBLE_DEVICES=6 python3 "$SCRIPT" \
    --seed 42 --eval-only \
    --checkpoint "$CKPT_BASE/improved_s42" \
    > "$LOGDIR/eval_improved_s42.log" 2>&1 &
PID42=$!

CUDA_VISIBLE_DEVICES=7 python3 "$SCRIPT" \
    --seed 100 --eval-only \
    --checkpoint "$CKPT_BASE/improved_s100" \
    > "$LOGDIR/eval_improved_s100.log" 2>&1 &
PID100=$!

echo "PIDs: s13=$PID13  s42=$PID42  s100=$PID100"
echo "Logs: $LOGDIR/eval_improved_s{13,42,100}.log"
echo "Waiting for all seeds to finish..."

wait $PID13 && echo "seed 13 done" || echo "seed 13 FAILED (exit $?)"
wait $PID42 && echo "seed 42 done" || echo "seed 42 FAILED (exit $?)"
wait $PID100 && echo "seed 100 done" || echo "seed 100 FAILED (exit $?)"

echo ""
echo "=== Aggregating Results ==="

python3 - "$LOGDIR" << 'PYEOF'
import sys, re, json, math
from pathlib import Path

logdir = Path(sys.argv[1])

DATASETS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
BASELINE = {
    "pope":      [93.7, 92.5, 92.7],
    "aokvqa":    [87.2, 86.5, 85.5],
    "okvqa":     [71.3, 72.2, 73.8],
    "gqa":       [72.5, 77.3, 74.5],
    "scienceqa": [93.5, 94.0, 93.0],
    "mmmu":      [57.2, 55.7, 52.5],
    "muslr":     [95.5, 95.3, 94.8],
}

def parse_log(path):
    acc = {}
    pat = re.compile(r"^\s*(\w+)\s*:\s*([\d.]+)%\s*\((\d+)/(\d+)\)")
    for line in path.read_text().splitlines():
        m = pat.match(line)
        if m:
            ds = m.group(1).lower()
            if ds in DATASETS:
                acc[ds] = float(m.group(2))
    return acc

results = {}
for seed in [13, 42, 100]:
    p = logdir / f"eval_improved_s{seed}.log"
    if p.exists():
        results[seed] = parse_log(p)
    else:
        results[seed] = {}

def fmt(v):
    return f"{v:6.1f}" if v is not None else "  n/a "

def mean(lst):
    v = [x for x in lst if x is not None]
    return sum(v)/len(v) if v else None

def std(lst):
    v = [x for x in lst if x is not None]
    if len(v) < 2: return 0.0
    m = sum(v)/len(v)
    return math.sqrt(sum((x-m)**2 for x in v)/(len(v)-1))

print("\n" + "="*90)
print(f"{'Dataset':<12} | {'s13':>6} {'s42':>6} {'s100':>6} | {'Mean':>6} {'±std':>5} | {'Base':>6} {'Δ':>6}")
print("-"*90)
for ds in DATASETS:
    vals = [results[s].get(ds) for s in [13, 42, 100]]
    m = mean(vals)
    s = std(vals)
    bm = mean(BASELINE[ds])
    delta = (m - bm) if (m is not None and bm is not None) else None
    d_str = f"{delta:+.1f}" if delta is not None else "  n/a"
    print(f"{ds:<12} | {fmt(vals[0])} {fmt(vals[1])} {fmt(vals[2])} | "
          f"{fmt(m)} {s:5.1f} | {fmt(bm)} {d_str:>6}")
print("="*90)
print("\nBaseline = stage_3 ground truth (3-seed mean)")
print("Improved = GROUND v2 after multi-stage improved training")
PYEOF

echo ""
echo "Done: $(date)"
