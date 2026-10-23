#!/bin/bash
# GROUND V5 equal-caching cost run on ONE idle A6000, outside the (stopped) queue daemon. Same environment as scripts/vnext/submit89.sh.
# Reads the DEPLOYED PartialMix-V5 operating point from the confirmatory result (refuses if it does not exist yet).
# Usage: bash GROUND_V5/code/run_cost_v5.sh <physical gpu id> [smoke]      -> ontocontrol/v5/COST_V5.json (COST_V5_smoke.json for smoke)
set -e
GPU=${1:?physical gpu id}; MODE=$2
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; W=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z
RES=/home/tahirahmad/GROUND_project/GROUND_V5/results/v5_confirmatory.json; L=/ceph_data/tahirahmad/GROUND_v2/logs/v5
[ -f $RES ] || { echo "REFUSED: $RES missing (the cost run uses the deployed operating point)"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU); [ "$USED" -lt 500 ] || { echo "REFUSED: GPU $GPU has $USED MiB in use"; exit 1; }
OP=$(python3 - <<'PY'
import json; d = json.load(open("/home/tahirahmad/GROUND_project/GROUND_V5/results/v5_confirmatory.json")); op = d["PartialMix-V5"]["selected"]["op"]
print(json.dumps({"agg": op.get("agg", {"kind": "product", "L": 1.0}), "a": op.get("a", 0.5), "b": op.get("b", 0.5), "band": op.get("band", [op.get("tau", 0.5), op.get("tau", 0.5)])}))
PY
)
cd $C && source scripts/env.sh
export GROUND_ROOT=$C VNEXT_W=$W PYTHONPATH=$C OMP_NUM_THREADS=4 HF_HUB_CACHE=/ceph_data/tahirahmad/GROUND_v2/data/hf/hub PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$GPU OC_COST_SET=v5 OC_V5_OP="$OP" GROUND_RUN_ID=V5J8cost${MODE:+_$MODE}_direct_gpu$GPU
[ "$MODE" = smoke ] && export OC_SMOKE=1
echo "[$(date -u +%FT%TZ)] START $GROUND_RUN_ID gpu=$GPU OP=$OP" | tee -a $L/chain.log
python -c "import setproctitle, runpy; setproctitle.setproctitle('Tahir_Code'); runpy.run_path('scripts/vnext/oc_v5_cost.py', run_name='__main__')" 2>&1 | tee $L/$GROUND_RUN_ID.log | tail -5
echo "[$(date -u +%FT%TZ)] DONE $GROUND_RUN_ID exit ${PIPESTATUS[0]}" | tee -a $L/chain.log
