#!/bin/bash
# Fair fine-tuned baseline: GROUND's trained LoRA (table2_full) with ALL ontology
# modules disabled (no OMP/AGCA/CRD). Evaluates all 7 datasets, 3 seeds, val+test.
# One seed per GPU (pinned) -> train/eval gap impossible (eval-only). No co-tenancy.
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
CFG=configs/table2_full.yaml
LOG=outputs/table2_full/logs
mkdir -p $LOG
ODIR=outputs/table2_full/results/backbone_ft

# seed -> pinned GPU
declare -A GPU=( [13]=5 [42]=6 [100]=7 )

run_seed() {
  local seed=$1 gpu=${GPU[$1]}
  {
    echo "[backbone_ft s$seed] GPU $gpu START $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method backbone_ft --seed $seed --out_dir $ODIR --split val  && echo "[s$seed] VAL done $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method backbone_ft --seed $seed --out_dir $ODIR --split test && echo "[s$seed] TEST done $(date)"
    echo "[backbone_ft s$seed] DONE $(date)"
  } > $LOG/backbone_ft_s${seed}.log 2>&1
}

echo "### BACKBONE_FT (fair fine-tuned baseline) $(date) ###"
for seed in 13 42 100; do
  run_seed $seed &
  sleep 8
done
wait
echo "### aggregating $(date) ###"
python tools/aggregate_results.py --results_dir outputs/table2_full/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_test.json --split test
python tools/aggregate_results.py --results_dir outputs/table2_full/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_full/summary_val.json  --split val
echo "BACKBONE_FT_COMPLETE $(date)"
