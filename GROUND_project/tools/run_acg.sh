#!/bin/bash
# Train ACG gate (gate-only, init from proven table2_full LoRA) on all 7 datasets,
# then eval. Gate learns to route backbone (knowledge VQA) vs adapted (reasoning).
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error
CFG=configs/table2_acg.yaml; LOG=outputs/table2_acg/logs; mkdir -p $LOG
declare -A GPU=( [13]=5 [42]=6 [100]=7 )
work() {
  local seed=$1 gpu=${GPU[$1]}
  {
    echo "[acg s$seed] GPU $gpu START $(date)"
    [ ! -f outputs/table2_acg/checkpoints/seed_${seed}/peft_or_base/adapter_model.safetensors ] && \
      CUDA_VISIBLE_DEVICES=$gpu python tools/train_acg_gate.py --config $CFG --seed $seed \
        --init_lora outputs/table2_full/checkpoints/seed_${seed} --max_steps 300 \
        --override model.gradient_checkpointing=true
    echo "[acg s$seed] GATE TRAINED $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG --method ground --seed $seed \
      --out_dir outputs/table2_acg/results/ground --split val
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $CFG --method ground --seed $seed \
      --out_dir outputs/table2_acg/results/ground --split test
    echo "[acg s$seed] DONE $(date)"
  } > $LOG/acg_s${seed}.log 2>&1
}
echo "### ACG GATE RUN $(date) ###"
for s in 13 42 100; do work $s & sleep 8; done
wait
echo "ACG_COMPLETE $(date)"
