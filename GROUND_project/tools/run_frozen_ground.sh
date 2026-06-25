#!/bin/bash
# ============================================================================
# Frozen-backbone GROUND: backbone untouched (LoRA disabled), only OMP/AGCA/CRD
# corrections trained. Paper claim: "frozen + GROUND > frozen backbone".
# 3 seeds, train -> eval, OOM-resilient on GPUs 6-9. Light training budget since
# only the small OMP/AGCA gates (init 0) are learned.
# ============================================================================
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
CFG=configs/table2_frozen.yaml
LOG=outputs/table2_frozen/logs
mkdir -p $LOG outputs/table2_frozen/results/ground
REQ=40000
GPUS="${GPUS:-5 6 7 8 9}"
SEEDS="${SEEDS:-13 42 100}"
TRAIN_OVR="data.max_train_samples_per_dataset=3000 training.epochs=2 training.learning_rate=5e-5 model.gradient_checkpointing=false"

frozen_seed() {
  local seed=$1 gpu=$2
  {
    echo "[FROZEN s$seed] GPU $gpu $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $CFG --seed $seed --override $TRAIN_OVR
    echo "[FROZEN s$seed] TRAIN done $(date)"
    rm -f outputs/table2_frozen/results/ground/seed_${seed}_metrics.json
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG \
      --method ground --seed $seed --out_dir outputs/table2_frozen/results/ground
    echo "[FROZEN s$seed] EVAL done $(date); PIPELINE_DONE seed=$seed"
  } > $LOG/frozen_s${seed}.log 2>&1
}

echo "### FROZEN GROUND RUN $(date) SEEDS=[$SEEDS] ###"
for seed in $SEEDS; do
  gpu=$(bash tools/gpu_wait.sh "$GPUS" $REQ)
  echo "launch frozen seed=$seed -> GPU $gpu $(date)"
  frozen_seed $seed $gpu &
  sleep 60
done
wait
echo "### frozen ground done; aggregating $(date) ###"
python tools/aggregate_results.py --results_dir outputs/table2_frozen/results \
  --ontology data/ontology/ground_ontology_small.json --out outputs/table2_frozen/summary.json
echo "FROZEN_COMPLETE $(date)"
