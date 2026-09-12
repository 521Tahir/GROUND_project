#!/bin/bash
# ground_eval_handoffs — consolidated checkpoint→eval watcher.
# Polls every 15 min; for each finished training checkpoint, submits its
# eval grid. Idempotent: gpu_queue submit dedups on run_id (done/pending),
# so re-submission after a reboot is a no-op. Registered in
# resume_after_reboot.sh so it survives power loss.
set -u
export PATH="/home/tahirahmad/miniconda3/bin:$PATH"
source "$(dirname "$0")/env.sh"
cd "$GROUND_ROOT"
CFG=configs/e03_ground_train_s0.yaml
sub() {  # sub <seed> <exp> <prio> <cmd> <results_dir>
  # results-level dedup: config-hash differences must never cause re-runs
  [ -n "${5:-}" ] && [ -f "$GROUND_RESULTS/$5/metrics.json" ] && return 0
  python scripts/gpu_queue.py submit --config $CFG --seeds "$1" \
    --exp "$2" --priority "$3" --cmd "$4" | tail -1 | grep -v "skip" || true
}
while true; do
  # E07 component ablations (Table VII)
  for v in no_omp no_agca no_crd; do for s in 0 1 2 3 4; do
    if [ -f "$GROUND_CKPT/e07_${v}_s$s/ground_modules.pt" ]; then
      for b in pope gqa scienceqa; do
        sub $s "EV7${v}${b}$s" P1 "python -m ground.eval.harness --model ground:$GROUND_CKPT/e07_${v}_s$s --method-name ground_$v --benchmark $b --n 1000 --seed $s --exp E07" "E07/E07_ground_${v}_${b}_n1000_s$s"
      done
      sub $s "EV7${v}cap$s" P1 "python -m ground.eval.captions --model ground:$GROUND_CKPT/e07_${v}_s$s --method-name ground_$v --n 500 --seed $s --exp E07" "E07/E07_ground_${v}_captions_n500_s$s"
    fi
  done; done
  # E06 LLaVA+GROUND (Table VI)
  for s in 0 1 2 3 4; do
    if [ -f "$GROUND_CKPT/llava_ground_s$s/ground_modules.pt" ]; then
      for b in pope gqa mmmu; do
        sub $s "EV6L${b}$s" P1 "python -m ground.eval.harness --model ground:$GROUND_CKPT/llava_ground_s$s --method-name ground_llava --benchmark $b --n 1000 --seed $s --exp E06" "E06/E06_ground_llava_${b}_n1000_s$s"
      done
      sub $s "EV6Lcap$s" P1 "python -m ground.eval.captions --model ground:$GROUND_CKPT/llava_ground_s$s --method-name ground_llava --n 500 --seed $s --exp E06" "E06/E06_ground_llava_captions_n500_s$s"
    fi
  done
  # E08 geometry-variant downstream (Table VIII)
  for v in box_only cone_only single_space fixed_curvature v1_product_disj; do
    if [ -f "$GROUND_CKPT/e08_${v}_model_s0/ground_modules.pt" ]; then
      for b in pope gqa muslr; do
        sub 0 "EV8${v}${b}" P2 "python -m ground.eval.harness --model ground:$GROUND_CKPT/e08_${v}_model_s0 --method-name ground_e08_${v} --benchmark $b --n 1000 --seed 0 --exp E08" "E08/E08_ground_e08_${v}_${b}_n1000_s0"
      done
      sub 0 "EV8${v}cap" P2 "python -m ground.eval.captions --model ground:$GROUND_CKPT/e08_${v}_model_s0 --method-name ground_e08_${v} --n 500 --seed 0 --exp E08" "E08/E08_ground_e08_${v}_captions_n500_s0"
    fi
  done
  # E09 coverage/corruption downstream (Table IX)
  for v in cov25 cov50 cov75 cor10 cor20; do
    if [ -f "$GROUND_CKPT/e09_${v}_model_s0/ground_modules.pt" ]; then
      for b in pope gqa mmmu; do
        sub 0 "EV9${v}${b}" P2 "python -m ground.eval.harness --model ground:$GROUND_CKPT/e09_${v}_model_s0 --method-name ground_e09_${v} --benchmark $b --n 1000 --seed 0 --exp E09" "E09/E09_ground_e09_${v}_${b}_n1000_s0"
      done
      sub 0 "EV9${v}cap" P2 "python -m ground.eval.captions --model ground:$GROUND_CKPT/e09_${v}_model_s0 --method-name ground_e09_${v} --n 500 --seed 0 --exp E09" "E09/E09_ground_e09_${v}_captions_n500_s0"
    fi
  done
  # E13 two-stage GROUND: stage-B training + gate evals
  for s in 0 1 2 3 4; do
    if [ -d "$GROUND_CKPT/task_lora_s$s/lora" ] \
        && [ ! -f "$GROUND_CKPT/ground_tl_s$s/ground_modules.pt" ] \
        && ! ls "$GROUND_CEPH/queue/running" 2>/dev/null | grep -q "^GTLB${s}_"; then
      sub $s "GTLB$s" P1 "python -m ground.train.stage2_mllm --init-lora $GROUND_CKPT/task_lora_s$s/lora --no-lora --align --geometry $GROUND_CKPT/geometry_s$s --tbox $GROUND_CKPT/geometry_s$s/tbox_train_pruned.json --out $GROUND_CKPT/ground_tl_s$s --seed $s --epochs 1"
    fi
    if [ -f "$GROUND_CKPT/ground_tl_s$s/ground_modules.pt" ]; then
      for b in pope gqa scienceqa; do
        sub $s "GTLE${b}$s" P0 "python -m ground.eval.harness --model ground:$GROUND_CKPT/ground_tl_s$s --method-name ground_tl --benchmark $b --n 1000 --seed $s --exp E13" "E13/E13_ground_tl_${b}_n1000_s$s"
      done
    fi
  done
  sleep 900
done
