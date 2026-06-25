#!/bin/bash
# Re-evaluate all baselines with the CURRENT config (consistent A-OKVQA gold)
# across free GPUs, OOM-resilient. Then aggregate Table 2.
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
CFG=configs/table2.yaml
LOG=outputs/table2/logs
REQ=20000
GPUS="6 7 8 9"
QWEN="Qwen/Qwen2.5-VL-7B-Instruct"

# name method model mtype
JOBS=(
  "qwen2_5_vl  backbone     $QWEN qwen2_5_vl"
  "crd_only    crd_only     $QWEN qwen2_5_vl"
  "kg_onto_rag ontology_rag $QWEN qwen2_5_vl"
  "llava_next  backbone     llava-hf/llava-v1.6-mistral-7b-hf llava_next"
  "llava_1_5   backbone     llava-hf/llava-1.5-7b-hf llava"
)

run_one() {
  local name=$1 method=$2 model=$3 mtype=$4 seed=$5 gpu=$6
  {
    echo "[$name s$seed] GPU $gpu $(date)"
    rm -f outputs/table2/results/${name}/seed_${seed}.jsonl outputs/table2/results/${name}/seed_${seed}_metrics.json
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method $method --seed $seed --out_dir outputs/table2/results/${name} \
      --model_name "$model" --model_type "$mtype"
    echo "[$name s$seed] done $(date)"
  } > $LOG/rebl_${name}_s${seed}.log 2>&1
}

echo "### BASELINE RE-EVAL $(date) ###"
for seed in 13 42 100; do
  for job in "${JOBS[@]}"; do
    set -- $job
    gpu=$(bash tools/gpu_wait.sh "$GPUS" $REQ)
    echo "launch $1 seed=$seed -> GPU $gpu"
    run_one "$1" "$2" "$3" "$4" "$seed" "$gpu" &
    sleep 50
  done
done
wait
echo "### baselines done; aggregating $(date) ###"
python tools/aggregate_results.py --results_dir outputs/table2/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2/summary.json
echo "REBASELINE_COMPLETE $(date)"
