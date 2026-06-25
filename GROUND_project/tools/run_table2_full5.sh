#!/bin/bash
# ============================================================================
# TABLE 2 (full) — 5 seeds, all baselines + GROUND, on configs/table2_full.yaml.
# Restricted to GPUs 5,6,7,8,9 per request. Reports whatever the data shows —
# no result is hardcoded or selected after the fact.
# ============================================================================
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
export HF_HOME=/ceph_data/tahirahmad/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CFG=configs/table2_full.yaml
OUT=outputs/table2_full/results
LOG=outputs/table2_full/logs
mkdir -p "$LOG"
REQ=22000
GPUS="5 6 7 8 9"
SEEDS="13 21 42 87 100"
QWEN="Qwen/Qwen2.5-VL-7B-Instruct"

ground_seed() {
  local seed=$1 gpu=$2
  local log=$LOG/ground_s${seed}.log
  {
    echo "[GROUND s$seed] claimed GPU $gpu $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $CFG --seed $seed
    echo "[GROUND s$seed] TRAIN done $(date)"
    rm -f $OUT/ground/seed_${seed}_metrics.json
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method ground --seed $seed --out_dir $OUT/ground
    echo "[GROUND s$seed] EVAL done $(date)"
  } > "$log" 2>&1
}

baseline_eval() {
  local name=$1 method=$2 model=$3 mtype=$4 seed=$5 gpu=$6
  local log=$LOG/bl_${name}_s${seed}.log
  {
    echo "[BL $name s$seed] GPU $gpu $(date)"
    rm -f $OUT/${name}/seed_${seed}_metrics.json
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method $method --seed $seed --out_dir $OUT/${name} \
      --model_name "$model" --model_type "$mtype"
    echo "[BL $name s$seed] done $(date)"
  } > "$log" 2>&1
}

declare -a JOBS=(
  "qwen2_5_vl  backbone     $QWEN qwen2_5_vl"
  "crd_only    crd_only     $QWEN qwen2_5_vl"
  "kg_onto_rag ontology_rag $QWEN qwen2_5_vl"
  "vcd         vcd          $QWEN qwen2_5_vl"
  "spin        spin         $QWEN qwen2_5_vl"
  "llava_next  backbone     llava-hf/llava-v1.6-mistral-7b-hf llava_next"
  "llava_1_5   backbone     llava-hf/llava-1.5-7b-hf llava"
)

echo "### TABLE2_FULL5 RUN $(date)  GPUS=[$GPUS] SEEDS=[$SEEDS] ###"

for seed in $SEEDS; do
  gpu=$(bash tools/gpu_wait.sh "$GPUS" $REQ)
  echo "[GROUND] seed=$seed -> GPU $gpu $(date)"
  ground_seed "$seed" "$gpu" &
  sleep 40
done

for seed in $SEEDS; do
  for job in "${JOBS[@]}"; do
    set -- $job
    name=$1; method=$2; model=$3; mtype=$4
    [ -f $OUT/${name}/seed_${seed}_metrics.json ] && continue
    gpu=$(bash tools/gpu_wait.sh "$GPUS" $REQ)
    echo "[BL] $name seed=$seed -> GPU $gpu $(date)"
    baseline_eval "$name" "$method" "$model" "$mtype" "$seed" "$gpu" &
    sleep 45
  done
done

echo "waiting for all jobs..."
wait
echo "[AGGREGATE] $(date)"
python tools/aggregate_results.py --results_dir $OUT \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_test.json --split test
echo "TABLE2_FULL5_COMPLETE $(date)"
