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
sub(){ python scripts/gpu_queue.py submit --config configs/e03_ground_train_s$S.yaml --seeds $S --exp "$1" --priority $PRIO --cmd "$2" | tail -1; }
sub GXpres$S "python -m ground.eval.harness --model $M --method-name ${MN}_dev --benchmark presence_dev --n 600 --seed $S --exp $E"
sub GXcap$S  "python -m ground.eval.captions --model $M --method-name $MN --split dev --n 200 --seed $S --exp $E"
sub GXgqa$S  "python -m ground.eval.harness --model $M --method-name ${MN}_dev --benchmark gqa_dev --n 500 --seed $S --exp $E"
sub GXmmmu$S "python -m ground.eval.harness --model $M --method-name ${MN}_dev --benchmark mmmu --n 300 --seed $S --exp $E"
sub GXcert$S "python -m ground.eval.certify --model $M --method-name ${MN}_dev --n 100 --seed $S --exp $E"
sub GXais$S  "python scripts/diag/ais.py $CK --concept zebra --old animal --new vehicle --n 40 --out \$GROUND_RESULTS/$E/${E}_${MN}_ais_zebra_s$S"
