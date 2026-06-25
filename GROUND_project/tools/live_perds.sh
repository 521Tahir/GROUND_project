#!/bin/bash
# Live monitor for the per-dataset GROUND run. Usage: watch -n 20 bash tools/live_perds.sh
cd /home/tahirahmad/GROUND_project
echo "===== PER-DATASET GROUND — $(date '+%H:%M:%S') ====="
echo "## test results done (target: 7 datasets x 3 seeds = 21):"
done=0
for ds in aokvqa okvqa scienceqa_img gqa mmmu pope muslr; do
  line="   $ds:"
  for s in 13 42 100; do
    m=outputs/table2_perds/$ds/results/ground/seed_${s}_test_metrics.json
    if [ -f "$m" ]; then
      acc=$(python -c "import json;print(f\"{json.load(open('$m')).get('overall_accuracy',0)*100:.1f}\")" 2>/dev/null)
      line="$line s$s=$acc"; done=$((done+1))
    else line="$line s$s=--"; fi
  done
  echo "$line"
done
echo "   >>> $done/21 (dataset,seed) test evals complete"
echo
echo "## running jobs (train/eval progress):"
for f in outputs/table2_perds/logs/perds_*.log; do
  [ -f "$f" ] || continue
  l=$(tr '\r' '\n' < "$f" | grep -E "train seed|eval ground|TRAIN done|DONE|OutOfMemory" | tail -1)
  [ -n "$l" ] && printf "   %-24s %s\n" "$(basename "$f" .log)" "${l:0:54}"
done
echo
echo "## GPUs 5-9 (1 proc each = no co-tenancy):"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n '6,10p' | sed 's/^/   GPU /'
echo "   procs on our GPUs: $(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | wc -l)"
