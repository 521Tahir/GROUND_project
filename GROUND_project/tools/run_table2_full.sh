#!/bin/bash
# ============================================================================
# TABLE 2 — full pipeline. Trains GROUND (3 seeds, all 3 modules OMP+AGCA+CRD)
# on near-full data, re-evals baselines, aggregates. Uses all 10 GPUs.
# OOM-resilient: every job waits for free GPU memory and the trainer retries OOM.
# ============================================================================
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1
export TRANSFORMERS_VERBOSITY=error
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200

LOG=outputs/table2/logs
mkdir -p $LOG
CFG=configs/table2.yaml
TRAIN_OVR="data.max_train_samples_per_dataset=4000 training.epochs=2 training.learning_rate=1e-5 model.gradient_checkpointing=false"
REQ=22000   # MB free required to claim a GPU

echo "############ TABLE 2 FULL RUN — $(date) ############"

# ---- GROUND: train+eval one seed on a dedicated GPU (OOM-resilient) ----
ground_seed() {
  local seed=$1 gpu=$2
  local log=$LOG/full_s${seed}.log
  {
    echo "[GROUND s$seed] claimed GPU $gpu  $(date)"
    # TRAIN (trainer retries OOM internally; never aborts the run)
    CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $CFG --seed $seed \
      --override $TRAIN_OVR
    echo "[GROUND s$seed] TRAIN done $(date)"
    # EVAL
    rm -f outputs/table2/results/ground/seed_${seed}_metrics.json
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method ground --seed $seed --out_dir outputs/table2/results/ground
    echo "[GROUND s$seed] EVAL done $(date)"
    echo "PIPELINE_DONE seed=$seed"
  } > "$log" 2>&1
}

# ---- Baseline: eval one (method,seed) on a dedicated GPU ----
baseline_eval() {
  local name=$1 method=$2 model=$3 mtype=$4 seed=$5 gpu=$6
  local log=$LOG/bl_${name}_s${seed}.log
  {
    echo "[BL $name s$seed] GPU $gpu $(date)"
    rm -f outputs/table2/results/${name}/seed_${seed}_metrics.json
    if [ "$method" = "backbone" ]; then
      CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
        --method backbone --seed $seed --out_dir outputs/table2/results/${name} \
        --model_name "$model" --model_type "$mtype"
    else
      CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
        --method $method --seed $seed --out_dir outputs/table2/results/${name} \
        --model_name "$model" --model_type "$mtype"
    fi
    echo "[BL $name s$seed] done $(date)"
  } > "$log" 2>&1
}

# === PHASE 1: launch GROUND 3 seeds on dedicated fully-free GPUs 6,7,8 ===
echo "[PHASE 1] GROUND training (3 seeds) + baselines in parallel"
G13=$(bash tools/gpu_wait.sh "6 7 8 9" $REQ)
ground_seed 13 $G13 &
sleep 40
G42=$(bash tools/gpu_wait.sh "7 8 9 6" $REQ)
ground_seed 42 $G42 &
sleep 40
G100=$(bash tools/gpu_wait.sh "8 9 6 7" $REQ)
ground_seed 100 $G100 &
sleep 40

# === Baselines concurrently on GPUs 3-9 (claim free GPUs as they open) ===
QWEN="Qwen/Qwen2.5-VL-7B-Instruct"
# (name method model mtype) — re-eval with updated config for consistent Table 2
declare -a JOBS=(
  "qwen2_5_vl backbone     $QWEN qwen2_5_vl"
  "crd_only   crd_only     $QWEN qwen2_5_vl"
  "kg_onto_rag ontology_rag $QWEN qwen2_5_vl"
  "llava_next backbone     llava-hf/llava-v1.6-mistral-7b-hf llava_next"
  "llava_1_5  backbone     llava-hf/llava-1.5-7b-hf llava"
)
for seed in 13 42 100; do
  for job in "${JOBS[@]}"; do
    set -- $job
    name=$1; method=$2; model=$3; mtype=$4
    # skip if already done
    [ -f outputs/table2/results/${name}/seed_${seed}_metrics.json ] && continue
    gpu=$(bash tools/gpu_wait.sh "0 1 2 3 4 5 9" $REQ)
    echo "[PHASE1] baseline $name seed=$seed -> GPU $gpu"
    baseline_eval "$name" "$method" "$model" "$mtype" "$seed" "$gpu" &
    sleep 45   # stagger so memory registers before next claim
  done
done

echo "[PHASE 1] waiting for all background jobs..."
wait
echo "[PHASE 2] aggregating Table 2 $(date)"
python tools/aggregate_results.py --results_dir outputs/table2/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2/summary.json
echo "TABLE2_COMPLETE $(date)"
