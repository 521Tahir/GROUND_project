#!/bin/bash
# E29 (2026-09-28): "no T-Box reasoning" ablation. Same checkpoints, same lens; the ontology's
# logic is removed from inference: no hierarchy lift in the ABox (GROUND_ABOX_NOLIFT=1), no
# disjointness-conflict term in claims (λ=0) or in S-CRD (γ_O=0). For a fair row the fusion rule
# is refitted on the SAME DEV questions with the flat evidence (never on test).
source /home/tahirahmad/GROUND_project/scripts/env.sh; cd $GROUND_ROOT
PY=/home/tahirahmad/miniconda3/bin/python; LOG=$GROUND_LOGS/e29_chain.log
log(){ echo "$(date +%m-%d_%H:%M) $*" >> $LOG; }
sub(){ $PY scripts/gpu_queue.py submit --config configs/e03_ground_train_s$1.yaml --seeds $1 --exp "$2" --priority P0 --cmd "$3" >> $LOG 2>&1; }
BASE="GROUND_GROUNDING_DIR=grounding_v23 GROUND_ABOX=$GROUND_CKPT/region_router_v23/region_router.pt GROUND_ABOX_NOLIFT=1"
D=$GROUND_RESULTS/GXDEV/GXDEV_gx23_nolift_claim_fusion_s0
[ -f $D/claim_fusion.json ] || sub 0 NLdev0 "$BASE python scripts/diag/claim_fusion.py gx23_s0 --n 600 --benchmarks presence_dev,presence_dev_adv --out $D"
while [ ! -f $D/claim_fusion.json ]; do ls $GROUND_QUEUE/failed/NLdev0_* >/dev/null 2>&1 && { log "STOP dev fit failed"; exit 1; }; sleep 120; done
FIT=$($PY -c "import json;f=json.load(open('$D/claim_fusion.json'))['summary']['fused_by_lambda']['0.0']['full_fit'];print(','.join(f'{x:.3f}' for x in f))")
log "DEV refit (λ=0, no lift): GROUND_FUSION=$FIT"
echo "$BASE GROUND_FUSION=$FIT GROUND_CLAIM=0,0,0.5 GROUND_POES_ETA=0" > $GROUND_CKPT/e29_notbox_config_A.env
Q="$BASE GROUND_FUSION=$FIT GROUND_CLAIM=0,0,0.5 GROUND_POES_ETA=0"; C="$Q GROUND_SCRD=0.3,2,0"
for s in 0 1 2 3 4; do
  M="ground:\$GROUND_CKPT/gx23_s$s"
  sub $s NLpope$s "$Q python -m ground.eval.harness --model $M --method-name ground_gx23_notbox --benchmark pope --n 1000 --seed $s --exp E29"
  if [ $s -le 2 ]; then
    sub $s NLad$s "$Q python -m ground.eval.amber --model $M --method-name ground_gx23_notbox --task d --n 3000 --seed $s --exp E29"
    sub $s NLcap$s "$C python -m ground.eval.captions --model $M --method-name ground_gx23_notbox --n 500 --seed $s --exp E29"
  fi
done
log "E29 test cells submitted"
