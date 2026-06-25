#!/bin/bash
# Re-run Table 2 (full) BASELINES cleanly: val + test, 3 seeds, on GPUs 5-9.
# Fix for prior OOM: REQ=40000 => each job claims a near-empty GPU (no co-tenancy,
# so model loading can't OOM). Skips already-complete (method,seed,split).
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
CFG=configs/table2_full.yaml
LOG=outputs/table2_full/logs
mkdir -p $LOG
QWEN="Qwen/Qwen2.5-VL-7B-Instruct"
GPUS="5 6 7 8 9"
REQ=40000   # near-empty GPU per job -> no collision

JOBS=(
  "qwen2_5_vl  backbone     $QWEN qwen2_5_vl"
  "crd_only    crd_only     $QWEN qwen2_5_vl"
  "kg_onto_rag ontology_rag $QWEN qwen2_5_vl"
  "vcd         vcd          $QWEN qwen2_5_vl"
  "spin        spin         $QWEN qwen2_5_vl"
  "llava_1_5   backbone     llava-hf/llava-1.5-7b-hf llava"
  "llava_next  backbone     llava-hf/llava-v1.6-mistral-7b-hf llava_next"
)

run_job() {
  local name=$1 method=$2 model=$3 mtype=$4 seed=$5 gpu=$6
  {
    echo "[$name s$seed] GPU $gpu START $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method $method --seed $seed --out_dir outputs/table2_full/results/${name} \
      --model_name "$model" --model_type "$mtype" --split val
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method $method --seed $seed --out_dir outputs/table2_full/results/${name} \
      --model_name "$model" --model_type "$mtype" --split test
    echo "[$name s$seed] DONE $(date)"
  } > $LOG/blfix_${name}_s${seed}.log 2>&1
}

echo "### BASELINE RE-RUN (clean, 1/GPU) $(date) ###"
for seed in 13 42 100; do
  for job in "${JOBS[@]}"; do
    set -- $job
    [ -f outputs/table2_full/results/${1}/seed_${seed}_test_metrics.json ] && { echo "skip $1 s$seed (done)"; continue; }
    gpu=$(bash tools/gpu_wait.sh "$GPUS" $REQ)
    echo "launch $1 seed=$seed -> GPU $gpu $(date)"
    run_job "$@" "$seed" "$gpu" &
    sleep 60   # let memory register before next claim (prevents co-tenancy race)
  done
done
wait
echo "### baselines done; aggregating $(date) ###"
python tools/aggregate_results.py --results_dir outputs/table2_full/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_val.json  --split val
python tools/aggregate_results.py --results_dir outputs/table2_full/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_test.json --split test
echo "BASELINES_FULL_COMPLETE $(date)"
