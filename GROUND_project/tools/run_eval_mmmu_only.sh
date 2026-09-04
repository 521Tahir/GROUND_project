#!/usr/bin/env bash
# Re-evaluate MMMU only on all 3 seeds using fixed ast.literal_eval options parser
set -euo pipefail

LOGDIR="/ceph_data/tahirahmad/GROUND/logs"
CKPT_BASE="/ceph_data/tahirahmad/GROUND/checkpoints"
SCRIPT="tools/eval_mmmu_only.py"

echo "=== MMMU Re-eval (ast.literal_eval fix) ==="
echo "Seeds: 13 (GPU5), 42 (GPU6), 100 (GPU7)"
echo "Started: $(date)"

CUDA_VISIBLE_DEVICES=5 python3 "$SCRIPT" --seed 13 \
    --checkpoint "$CKPT_BASE/improved_s13" \
    > "$LOGDIR/eval_mmmu_s13.log" 2>&1 &
PID13=$!

CUDA_VISIBLE_DEVICES=6 python3 "$SCRIPT" --seed 42 \
    --checkpoint "$CKPT_BASE/improved_s42" \
    > "$LOGDIR/eval_mmmu_s42.log" 2>&1 &
PID42=$!

CUDA_VISIBLE_DEVICES=7 python3 "$SCRIPT" --seed 100 \
    --checkpoint "$CKPT_BASE/improved_s100" \
    > "$LOGDIR/eval_mmmu_s100.log" 2>&1 &
PID100=$!

echo "PIDs: s13=$PID13  s42=$PID42  s100=$PID100"
wait $PID13 && echo "seed 13 done" || echo "seed 13 FAILED"
wait $PID42 && echo "seed 42 done" || echo "seed 42 FAILED"
wait $PID100 && echo "seed 100 done" || echo "seed 100 FAILED"

echo ""
echo "=== MMMU Results ==="
python3 - "$LOGDIR" << 'PYEOF'
import sys, re, math
from pathlib import Path

logdir = Path(sys.argv[1])
BASELINE = [57.2, 55.7, 52.5]

vals = []
for seed in [13, 42, 100]:
    p = logdir / f"eval_mmmu_s{seed}.log"
    acc = None
    if p.exists():
        for line in p.read_text().splitlines():
            m = re.search(r"mmmu\s*:\s*([\d.]+)%", line)
            if m:
                acc = float(m.group(1))
    vals.append(acc)
    bval = BASELINE[[13,42,100].index(seed)]
    delta = f"{acc-bval:+.1f}" if acc is not None else "n/a"
    print(f"  seed {seed:3d}: mmmu={acc if acc is not None else 'n/a':5}%  baseline={bval}  Δ={delta}")

valid = [v for v in vals if v is not None]
if len(valid) >= 2:
    m = sum(valid)/len(valid)
    s = math.sqrt(sum((v-m)**2 for v in valid)/(len(valid)-1))
    bm = sum(BASELINE)/3
    print(f"\n  Mean: {m:.1f} ± {s:.1f}  (baseline {bm:.1f}, Δ{m-bm:+.1f})")
PYEOF
echo "Done: $(date)"
