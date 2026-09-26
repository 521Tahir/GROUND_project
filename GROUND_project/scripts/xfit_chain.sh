#!/bin/bash
# Table XVII round D (2026-09-26): cross-fitted fusion DEV. For each of 5 folds of the SLAKE
# TRAIN images: train the region head without that fold (layer 24, image-level loss, early stop on
# SLAKE-val half A), then score that fold's existence / abnormality questions with it (LM margin +
# evidence). The pooled out-of-fold rows (~1,000) fit both fusion rules
# (scripts/diag/merge_oof_fusion.py). No test split is read at any step.
source /home/tahirahmad/GROUND_project/scripts/env.sh; cd $GROUND_ROOT
PY=/home/tahirahmad/miniconda3/bin/python; Q=/ceph_data/tahirahmad/GROUND_v2/queue
LOG=$GROUND_LOGS/xfit_chain.log; log(){ echo "$(date +%m-%d_%H:%M) $*" >> $LOG; }
sub(){ $PY scripts/gpu_queue.py submit --config configs/e03_ground_train_s0.yaml --seeds 0 --exp "$1" --priority P0 --cmd "$2" >> $LOG 2>&1; }
TB=$GROUND_CKPT/geometry_med_s0/tbox_train_pruned.json
for k in 0 1 2 3 4; do
  H=$GROUND_CKPT/region_router_med_xf_k$k
  [ -f $H/region_router.pt ] || sub XFhead$k "GROUND_TBOX=$TB python scripts/train_med_region_head.py --layer 24 --lens $GROUND_CKPT/region_router_med_L24/region_router.pt --dev-half A --fold $k --nfolds 5 --out $H"
done
for k in 0 1 2 3 4; do
  H=$GROUND_CKPT/region_router_med_xf_k$k
  while [ ! -f $H/dev_split.json ]; do ls $Q/failed/XFhead${k}_* >/dev/null 2>&1 && { log "STOP head fold $k failed"; exit 1; }; sleep 60; done
  $PY - <<EOF
import json,os
D=os.environ["GROUND_DATA"]; k=$k
oof=set(json.load(open("$H/dev_split.json"))["oof_images"])
tr={r["img_name"].split("/")[0] for r in json.load(open(f"{D}/medvqa/slake/train.json")) if r["q_lang"]=="en"}
os.makedirs(f"{D}/grounding_med_xf{k}",exist_ok=True); n=0
with open(f"{D}/grounding_med_xf{k}/dev_presence.jsonl","w") as f:
    for l in open(f"{D}/grounding_med/dev_presence.jsonl"):
        r=json.loads(l); im=r["image_id"].split("/")[1]
        if r["src"]=="slake_q" and im in oof and im in tr: f.write(l); n+=1
print("fold",k,"existence rows",n)
EOF
  sub XFex$k "GROUND_GROUNDING_DIR=grounding_med_xf$k GROUND_ABOX=$H/region_router.pt python scripts/diag/claim_fusion.py gxmed_s0 --n 2000 --benchmarks presence_dev --out $GROUND_RESULTS/GXDEV/GXDEV_gxmed_xf${k}_claim_fusion_s0"
  sub XFab$k "GROUND_ABOX=$H/region_router.pt python scripts/diag/abn_fusion.py gxmed_s0 --bench slake_trainq --split $H/dev_split.json --split-key oof_images --out $GROUND_RESULTS/GXDEV/GXDEV_gxmed_xf${k}_abn_fusion_s0"
  log "fold $k scoring submitted"
done
log "xfit chain: all folds submitted"
