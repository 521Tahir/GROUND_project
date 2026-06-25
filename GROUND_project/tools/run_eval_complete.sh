#!/bin/bash
# Complete the missing Table 2 (full) eval jobs only. GPUs 5-9, one job per GPU.
# Missing after run_eval_all_fast.sh: ground s42(test), kg_onto_rag s42, vcd s42(test),
# llava_1_5 s13, llava_next all seeds (now fixed: anyres downscale + no-truncate).
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
CFG=configs/table2_full.yaml
LOG=outputs/table2_full/logs
mkdir -p $LOG
QWEN="Qwen/Qwen2.5-VL-7B-Instruct"
GPUS="5 6 7 8 9"
REQ=40000

run_job() {
  local name=$1 method=$2 model=$3 mtype=$4 seed=$5 gpu=$6
  local margs=""
  [ "$model" != "NONE" ] && margs="--model_name $model --model_type $mtype"
  {
    echo "[$name s$seed] GPU $gpu START $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method $method --seed $seed --out_dir outputs/table2_full/results/${name} $margs --split val
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method $method --seed $seed --out_dir outputs/table2_full/results/${name} $margs --split test
    echo "[$name s$seed] DONE $(date)"
  } > $LOG/cmpl_${name}_s${seed}.log 2>&1
}

# name method model mtype seed
MISSING=(
  "ground      ground       NONE NONE 42"
  "kg_onto_rag ontology_rag $QWEN qwen2_5_vl 42"
  "vcd         vcd          $QWEN qwen2_5_vl 42"
  "llava_1_5   backbone     llava-hf/llava-1.5-7b-hf llava 13"
  "llava_next  backbone     llava-hf/llava-v1.6-mistral-7b-hf llava_next 13"
  "llava_next  backbone     llava-hf/llava-v1.6-mistral-7b-hf llava_next 42"
  "llava_next  backbone     llava-hf/llava-v1.6-mistral-7b-hf llava_next 100"
)

echo "### COMPLETE MISSING EVALS $(date) ###"
for item in "${MISSING[@]}"; do
  set -- $item
  name=$1; seed=$5
  [ -f outputs/table2_full/results/${name}/seed_${seed}_test_metrics.json ] && { echo "skip $name s$seed (done)"; continue; }
  gpu=$(bash tools/gpu_wait.sh "$GPUS" $REQ)
  echo "launch $name seed=$seed -> GPU $gpu $(date)"
  run_job "$@" "$gpu" &
  sleep 70
done
wait
echo "### aggregating $(date) ###"
python tools/aggregate_results.py --results_dir outputs/table2_full/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_val.json  --split val
python tools/aggregate_results.py --results_dir outputs/table2_full/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_test.json --split test
echo "COMPLETE_EVAL_DONE $(date)"
