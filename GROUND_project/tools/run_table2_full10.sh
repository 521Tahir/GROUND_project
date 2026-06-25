#!/bin/bash
# ============================================================================
# TABLE 2 (full) — GROUND-LoRA 10 epochs, 3 seeds + all faithful baselines.
# GPUs 5-9. GROUND training pinned to 5,6,7 (one seed each); baselines fill 8,9.
# Checkpoints local (ceph blocked: uid 2104 != /ceph_data/tahirahmad owner 3204).
# OOM-resilient (gpu_wait + trainer retry). Identifiable PID via set_proc_title.
# ============================================================================
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
CFG=configs/table2_full.yaml
LOG=outputs/table2_full/logs
mkdir -p $LOG
QWEN="Qwen/Qwen2.5-VL-7B-Instruct"
TRAIN_OVR="model.gradient_checkpointing=true"   # gc ON -> batch 2 fits without OOM

# ---- GROUND: train (10 epochs) then eval one seed on a pinned GPU ----
ground_seed() {
  local seed=$1 gpu=$2
  {
    echo "[GROUND s$seed] GPU $gpu START $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $CFG --seed $seed --override $TRAIN_OVR
    echo "[GROUND s$seed] TRAIN done $(date)"
    # VALIDATE (validation split) then TEST (held-out test split)
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method ground --seed $seed --out_dir outputs/table2_full/results/ground --split val
    echo "[GROUND s$seed] VAL done $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method ground --seed $seed --out_dir outputs/table2_full/results/ground --split test
    echo "[GROUND s$seed] TEST done $(date); PIPELINE_DONE seed=$seed"
  } > $LOG/ground_s${seed}.log 2>&1
}

# ---- baseline eval one (method,seed) ----
baseline_eval() {
  local name=$1 method=$2 model=$3 mtype=$4 seed=$5 gpu=$6
  {
    echo "[BL $name s$seed] GPU $gpu $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method $method --seed $seed --out_dir outputs/table2_full/results/${name} \
      --model_name "$model" --model_type "$mtype" --split val
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method $method --seed $seed --out_dir outputs/table2_full/results/${name} \
      --model_name "$model" --model_type "$mtype" --split test
    echo "[BL $name s$seed] done $(date)"
  } > $LOG/bl_${name}_s${seed}.log 2>&1
}

echo "############ TABLE 2 FULL (10 epochs) $(date) ############"

# === GROUND 3 seeds pinned to GPUs 5,6,7 ===
ground_seed 13  5 &
sleep 40
ground_seed 42  6 &
sleep 40
ground_seed 100 7 &
sleep 40

# === baselines fill GPUs 8,9 (eval-only, claim as they free) ===
declare -a JOBS=(
  "qwen2_5_vl  backbone     $QWEN qwen2_5_vl"
  "crd_only    crd_only     $QWEN qwen2_5_vl"
  "kg_onto_rag ontology_rag $QWEN qwen2_5_vl"
  "vcd         vcd          $QWEN qwen2_5_vl"
  "spin        spin         $QWEN qwen2_5_vl"
  "llava_1_5   backbone     llava-hf/llava-1.5-7b-hf llava"
  "llava_next  backbone     llava-hf/llava-v1.6-mistral-7b-hf llava_next"
)
for seed in 13 42 100; do
  for job in "${JOBS[@]}"; do
    set -- $job
    [ -f outputs/table2_full/results/${1}/seed_${seed}_test_metrics.json ] && continue
    gpu=$(bash tools/gpu_wait.sh "8 9" 22000)
    echo "[BL] $1 seed=$seed -> GPU $gpu $(date)"
    baseline_eval "$@" "$seed" "$gpu" &
    sleep 45
  done
done

wait
echo "[AGG] $(date)"
python tools/aggregate_results.py --results_dir outputs/table2_full/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_val.json  --split val
python tools/aggregate_results.py --results_dir outputs/table2_full/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_test.json --split test
echo "TABLE2_FULL_COMPLETE $(date)"
