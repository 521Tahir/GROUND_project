#!/usr/bin/env bash
# E19/E20 go/no-go gate (ADR-005) for one GROUND-X checkpoint, on DEV splits only:
#   (b) presence_dev n=600 (POPE-style F1)     (d) gqa_dev n=500, mmmu n=300
#   (b) captions --split dev n=200 (CHAIR)     (e) certify n=100 (CCR_assertion)
#   (c) AIS: zebra ⊑ animal → vehicle; dog ⊑ ... via scripts/diag/ais.py
#   usage: scripts/gx_gate.sh <ckpt_dir_name> <method_name> <seed> [prio]
# Method names carry the checkpoint tag; DEV runs never enter a manuscript table.
source "$(dirname "$0")/env.sh"
cd "$GROUND_ROOT"
CK=${1:?ckpt}; MN=${2:?method}; S=${3:?seed}; PRIO=${4:-P0}
M="ground:\$GROUND_CKPT/$CK"; E=GXDEV
T=$(echo "$CK" | sed -E "s/_s[0-9]+$//;s/_//g")   # run-id tag unique per checkpoint: gx21s0 / gx21shuffled
# The daemon runs jobs in its own env: embed the ABox router and the gate's fixed
# S-CRD / claim defaults (identical for real and shuffled) into every command.
ENV="GROUND_ABOX=${GROUND_ABOX:?set GROUND_ABOX=<region_router.pt>} GROUND_SCRD=${GROUND_SCRD:-0.5,2,1} GROUND_CLAIM=${GROUND_CLAIM:-2,1,0.5}"
sub(){ python scripts/gpu_queue.py submit --config configs/e03_ground_train_s$S.yaml --seeds $S --exp "$1" --priority $PRIO --cmd "$ENV $2" | tail -1; }
sub GXpres${T}$S "python -m ground.eval.harness --model $M --method-name ${MN}_dev --benchmark presence_dev --n 600 --seed $S --exp $E"
sub GXcap${T}$S  "python -m ground.eval.captions --model $M --method-name $MN --split dev --n 200 --seed $S --exp $E"
sub GXgqa${T}$S  "python -m ground.eval.harness --model $M --method-name ${MN}_dev --benchmark gqa_dev --n 500 --seed $S --exp $E"
sub GXmmmu${T}$S "python -m ground.eval.harness --model $M --method-name ${MN}_dev --benchmark mmmu --n 300 --seed $S --exp $E"
sub GXcert${T}$S "python -m ground.eval.certify --model $M --method-name ${MN}_dev --n 100 --seed $S --exp $E"
sub GXais${T}$S  "python scripts/diag/ais.py $CK --concept zebra --old animal --new vehicle --n 40 --out \$GROUND_RESULTS/$E/${E}_${MN}_ais_zebra_s$S"
