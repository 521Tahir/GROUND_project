#!/bin/bash
# Train seeds 42 and 100 on single GPU each (GPU5 + GPU6 in parallel).
# Single-GPU eliminates all NCCL deadlock risk.
cd /home/tahirahmad/GROUND_project
export PYTORCH_ALLOC_CONF=expandable_segments:True

eval_all() {
    local seed=$1
    local ckpt=$2
    local tag=$3
    local gpus=(5 5 6 6 7 8 9)
    local datasets=(pope aokvqa okvqa gqa scienceqa mmmu muslr)
    for i in "${!datasets[@]}"; do
        ds="${datasets[$i]}"
        gpu="${gpus[$i]}"
        out="outputs/ground_v2_trained/${tag}_${ds}_s${seed}.json"
        log="outputs/ground_v2_trained/log_eval_${tag}_${ds}_s${seed}.txt"
        [ -f "$out" ] && echo "[SKIP] $ds seed=$seed" && continue
        echo "[$(date +%H:%M)] Eval $ds seed=$seed gpu=$gpu ..."
        CUDA_VISIBLE_DEVICES=$gpu PYTORCH_ALLOC_CONF=expandable_segments:True \
        python tools/eval_ground_v2.py \
            --dataset $ds --seed $seed --checkpoint "$ckpt" \
            --max-samples 600 --max-new-tokens 32 --out "$out" \
            >> "$log" 2>&1 &
    done
    wait
    echo "[$(date +%H:%M)] Evals done: seed=$seed tag=$tag"
}

train_single() {
    local seed=$1
    local gpu=$2
    local out_dir="outputs/ground_v2_trained/seed_${seed}"
    local log="outputs/ground_v2_trained/log_train_s${seed}.txt"
    local resume=""
    local start_stage=1

    # Resume from latest saved stage if any
    for s in 3 2 1; do
        if [ -d "${out_dir}/stage_${s}" ]; then
            resume="--resume-from ${out_dir}/stage_${s} --start-stage $((s+1))"
            start_stage=$((s+1))
            echo "[$(date +%H:%M)] Resuming seed=$seed from stage_${s}"
            break
        fi
    done

    if [ $start_stage -gt 3 ]; then
        echo "[SKIP] seed=$seed all 3 stages already done"
        return
    fi

    echo "[$(date +%H:%M)] Training seed=$seed on GPU $gpu (start-stage=$start_stage) ..."
    CUDA_VISIBLE_DEVICES=$gpu \
    accelerate launch \
        --num_processes=1 \
        --mixed_precision=bf16 \
        tools/train_ground_v2_ddp.py \
        --seed $seed \
        --out "$out_dir" \
        --max-per-ds 2000 \
        --lr 2e-4 \
        --grad-accum 8 \
        --log-every 10 \
        $resume \
        >> "$log" 2>&1
    echo "[$(date +%H:%M)] Training seed=$seed done."
}

# Run both seeds in parallel on separate GPUs
train_single 42 5 &
PID42=$!
train_single 100 6 &
PID100=$!

echo "[$(date +%H:%M)] Both training jobs launched (seed42 PID=$PID42, seed100 PID=$PID100)"
wait $PID42
echo "[$(date +%H:%M)] Seed 42 training complete"
wait $PID100
echo "[$(date +%H:%M)] Seed 100 training complete"

# Eval both seeds
echo "[$(date +%H:%M)] === Evaluating seeds 42 and 100 ==="
eval_all 42  "outputs/ground_v2_trained/seed_42/stage_3"  "s3"
eval_all 100 "outputs/ground_v2_trained/seed_100/stage_3" "s3"

echo "[$(date +%H:%M)] ALL DONE"
