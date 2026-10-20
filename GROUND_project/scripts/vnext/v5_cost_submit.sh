#!/bin/bash
# Submit the V5 equal-caching cost run (exclusive GPU) with the DEPLOYED PartialMix-V5 operating point read from the confirmatory result.
# Usage: bash v5_cost_submit.sh [smoke]
C=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project; cd $C
RES=/home/tahirahmad/GROUND_project/GROUND_V5/results/v5_confirmatory.json
OP=$(python3 - <<'EOF'
import json; d = json.load(open("/home/tahirahmad/GROUND_project/GROUND_V5/results/v5_confirmatory.json")); op = d["PartialMix-V5"]["selected"]["op"]
out = {"agg": op.get("agg", {"kind": "product", "L": 1.0}), "a": op.get("a", 0.5), "b": op.get("b", 0.5), "band": op.get("band", [op.get("tau", 0.5), op.get("tau", 0.5)])}
print(json.dumps(out))
EOF
)
CEPH="export HF_HUB_CACHE=/ceph_data/tahirahmad/GROUND_v2/data/hf/hub PYTHONUNBUFFERED=1"
if [ "$1" = smoke ]; then bash scripts/vnext/submit89.sh V5J8cost_smoke 0 P0 "$CEPH OC_COST_SET=v5 OC_SMOKE=1 OC_V5_OP='$OP';" "python scripts/vnext/oc_v5_cost.py"
else bash scripts/vnext/submit89.sh V5J8cost 0 P0 "$CEPH OC_COST_SET=v5 OC_V5_OP='$OP';" "python scripts/vnext/oc_v5_cost.py"; fi
echo "[$(date -u +%FT%TZ)] SUBMIT V5J8cost${1:+_$1} OP=$OP" >> /ceph_data/tahirahmad/GROUND_v2/logs/v5/chain.log
