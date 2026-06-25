#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh; conda activate ground
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=6
export PYTORCH_ALLOC_CONF=expandable_segments:True
rm -f outputs/table2/results/kg_onto_rag/seed_100_metrics.json
python tools/eval_one_seed.py --config configs/table2.yaml --method ontology_rag \
  --seed 100 --out_dir outputs/table2/results/kg_onto_rag \
  --model_name Qwen/Qwen2.5-VL-7B-Instruct --model_type qwen2_5_vl
echo "DONE kg seed100 gpu6"
