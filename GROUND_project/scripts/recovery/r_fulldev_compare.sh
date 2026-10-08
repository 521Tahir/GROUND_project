#!/bin/bash
# Multi-seed paired comparison of finalists vs references on the same DEV-200 images (r_baseline_deltas.py; image-clustered bootstrap, F1 within resamples).
source /home/tahirahmad/GROUND_project/scripts/env.sh
OUT=/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z; R=$OUT/results/R1_fulldev; EXP=${1:-R1_fulldev}; R=$OUT/results/$EXP
rm -f $OUT/results/$EXP/FULLDEV_DELTAS.csv
for tag in confonly confgo16 orig_reset1 noscrd; do
  T=$(ls $R/${tag}_s*/trace.jsonl 2>/dev/null | sort | python -c "import sys,json; print(json.dumps([l.strip() for l in sys.stdin]))"); [ "$T" = "[]" ] && continue
  python - "$tag" "$T" "$R" "$OUT/results/$EXP" <<'PY'
import json,sys,glob
tag,T,R,O=sys.argv[1],json.loads(sys.argv[2]),sys.argv[3],sys.argv[4]
bl=[]
for ref in ("orig_reset1","noscrd"):
    if ref==tag: continue
    runs=sorted(glob.glob(f"{R}/{ref}_s*/trace.jsonl"))
    if runs: bl.append({"label":ref,"runs":runs,"matching":"same checkpoints (seed-paired), same images, same harness"})
bb=glob.glob(f"{R}/backbone_qwen/trace.jsonl")
if bb: bl.append({"label":"backbone_qwen","runs":bb,"matching":"frozen backbone, same images/harness (single deterministic run paired with every seed)"})
spec={"metric_family":"captions","target":{"label":tag,"runs":T},"baselines":bl,"append":True}
json.dump(spec,open(f"{O}/spec_{tag}.json","w"))
PY
  python scripts/recovery/r_baseline_deltas.py --spec $OUT/results/$EXP/spec_${tag}.json --out $OUT/results/$EXP/FULLDEV_DELTAS.csv --B 1000 | grep -E "chair|recall|f1|precision"
done
