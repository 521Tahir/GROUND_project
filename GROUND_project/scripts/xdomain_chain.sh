#!/bin/bash
# Table XVII (cross-domain, medical): stage-1 gate → DEV lens layer sweep → stage 2 ×5 →
# DEV claim-fusion refit → GROUND evals on VQA-RAD / SLAKE test (exp E23). Same recipe and
# flags as GROUND-X v2.3 (docs/REPRODUCE.md steps 2, 4–8); only the T-Box and the DEV split
# change. Idempotent: every step checks for its output and the queue dedups run ids.
source /home/tahirahmad/GROUND_project/scripts/env.sh; cd $GROUND_ROOT
PY=/home/tahirahmad/miniconda3/bin/python; Q=/ceph_data/tahirahmad/GROUND_v2/queue
LOG=$GROUND_LOGS/xdomain_chain.log
log(){ echo "$(date +%m-%d_%H:%M) $*" >> $LOG; }
sub(){ $PY scripts/gpu_queue.py submit --config configs/e03_ground_train_s$3.yaml --seeds $3 --exp "$1" --priority ${4:-P1} --cmd "$2" >> $LOG 2>&1; }
TB=$GROUND_CKPT/geometry_med_s0/tbox_train_pruned.json

# 1. stage-1 seed 0 gate
while [ ! -f $GROUND_CKPT/geometry_med_s0/stage1_metrics.json ]; do sleep 120; done
ok=$($PY -c "import json;print(json.load(open('$GROUND_CKPT/geometry_med_s0/stage1_metrics.json'))['gate_passed'])")
log "stage-1 med s0 gate_passed=$ok"; [ "$ok" = "True" ] || { log "STOP: medical geometry failed the fidelity gate"; exit 1; }

# 2. zero-shot lens: DEV layer sweep, keep the best top-8 AUC
for L in 20 24 27; do [ -f $GROUND_CKPT/region_router_med_L$L/dev_metrics.json ] || sub XDlens$L "GROUND_TBOX=$TB GROUND_GROUNDING_DIR=grounding_med python scripts/diag/lens_calibrate.py --layer $L --n-dev 600 --out $GROUND_CKPT/region_router_med_L$L" 0 P1; done
while [ $(ls $GROUND_CKPT/region_router_med_L{20,24,27}/dev_metrics.json 2>/dev/null | wc -l) -lt 3 ]; do
  ls $Q/failed/XDlens* >/dev/null 2>&1 && { log "STOP: lens calibration failed"; exit 1; }; sleep 120; done
BEST=$($PY -c "
import json;b=max((json.load(open('$GROUND_CKPT/region_router_med_L%d/dev_metrics.json'%L))['calibration']['auc_top8'],L) for L in (20,24,27));print(b[1])")
RR=$GROUND_CKPT/region_router_med_L$BEST/region_router.pt; log "lens: best layer L$BEST"; echo $BEST > $GROUND_CKPT/region_router_med_best_layer.txt

# 3. stage 2 per seed (gate per seed)
for s in 0 1 2 3 4; do
  while [ ! -f $GROUND_CKPT/geometry_med_s$s/stage1_metrics.json ]; do sleep 120; done
  ok=$($PY -c "import json;print(json.load(open('$GROUND_CKPT/geometry_med_s$s/stage1_metrics.json'))['gate_passed'])")
  [ "$ok" = "True" ] || { log "seed $s: geometry gate FAILED (reported, no stage 2)"; continue; }
  [ -f $GROUND_CKPT/gxmed_s$s/ground_modules.pt ] || sub XDs2med$s "GROUND_GROUNDING_DIR=grounding_med python -m ground.train.stage2_mllm --anchor-router --align --no-lora --mention-stoplist --mention-member --steer pullback --agca-layers 25,26 --sig-rank 64 --sig-iters 1500 --ontology-mode real --geometry $GROUND_CKPT/geometry_med_s$s --tbox $GROUND_CKPT/geometry_med_s$s/tbox_train_pruned.json --out $GROUND_CKPT/gxmed_s$s --seed $s --epochs 1" $s P0
done
log "stage-2 submitted"

# 4. DEV claim-fusion refit on seed 0 (λ = 1, as deployed)
while [ ! -f $GROUND_CKPT/gxmed_s0/ground_modules.pt ]; do ls $Q/failed/XDs2med0_* >/dev/null 2>&1 && { log "STOP: stage-2 s0 failed"; exit 1; }; sleep 300; done
FJ=$GROUND_RESULTS/GXDEV/GXDEV_gxmed_claim_fusion_s0/claim_fusion.json
[ -f $FJ ] || sub XDfuse "GROUND_GROUNDING_DIR=grounding_med GROUND_ABOX=$RR python scripts/diag/claim_fusion.py gxmed_s0 --n 1200 --benchmarks presence_dev --out $GROUND_RESULTS/GXDEV/GXDEV_gxmed_claim_fusion_s0" 0 P0
while [ ! -f $FJ ]; do ls $Q/failed/XDfuse_* >/dev/null 2>&1 && { log "STOP: fusion fit failed"; exit 1; }; sleep 120; done
FU=$($PY -c "import json;s=json.load(open('$FJ'))['summary']['fused_by_lambda']['1.0']['full_fit'];print(','.join('%.3f'%x for x in s))")
A="GROUND_GROUNDING_DIR=grounding_med GROUND_ABOX=$RR GROUND_FUSION=$FU GROUND_CLAIM=0,1,0.5 GROUND_POES_ETA=0"
echo "$A" > $GROUND_CKPT/gxmed_frozen_config_A.env; log "fusion (λ=1): $FU; frozen config written"

# 5. GROUND evals on the two test sets, each seed as its checkpoint lands
done_s=""
while true; do
  for s in 0 1 2 3 4; do
    case " $done_s " in *" $s "*) continue;; esac
    # the trainer's queue job must be DONE (a present file can still be mid-write: EOFError 09-25)
    if [ -f $GROUND_CKPT/gxmed_s$s/ground_modules.pt ] && ls $Q/done/XDs2med${s}_* >/dev/null 2>&1; then
      for b in vqa_rad slake; do sub XDg${b}$s "$A python -m ground.eval.harness --model ground:$GROUND_CKPT/gxmed_s$s --method-name ground_med --benchmark $b --seed $s --exp E23" $s P1; done
      done_s="$done_s $s"; log "GROUND evals submitted for seed $s"
    elif ls $Q/failed/XDs2med${s}_* >/dev/null 2>&1; then done_s="$done_s $s"; log "seed $s stage-2 FAILED — needs diagnosis"; fi
  done
  [ $(echo $done_s | wc -w) -ge 5 ] && break; sleep 300
done
log "chain complete"
