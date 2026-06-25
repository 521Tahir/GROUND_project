#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
cd /home/tahirahmad/GROUND_project
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_DATASETS_TRUST_REMOTE_CODE=1 TRANSFORMERS_VERBOSITY=error TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=7200
LOG=outputs/honest/logs; mkdir -p $LOG
run() {  # name gpu seed
  local name=$1 gpu=$2 seed=$3 cfg=configs/honest_$1.yaml
  {
    echo "[honest $name s$seed] GPU $gpu START $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python tools/train_ground.py --config $cfg --seed $seed --override model.gradient_checkpointing=true
    CUDA_VISIBLE_DEVICES=$gpu python tools/eval_one_seed.py --config $cfg --method ground --seed $seed \
      --out_dir outputs/honest/$name/results/ground --split test
    echo "[honest $name s$seed] DONE $(date)"
  } > $LOG/${name}_s${seed}.log 2>&1
}
run muslr 5 13 &
run pope 6 13 &
wait
echo "HONEST_S13_DONE $(date)"
