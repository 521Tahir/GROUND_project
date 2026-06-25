#!/bin/bash
# Live progress monitor for the Table 2 FULL (10-epoch) run. Usage: bash tools/progress.sh
cd /home/tahirahmad/GROUND_project
clear
echo "============ GROUND Table 2 (full, 3 epochs, train->val->test) — $(date) ============"
echo
echo "## GROUND-LoRA training (3 seeds, 3 epochs, GPUs 5/6/7):"
for s in 13 42 100; do
  log=outputs/table2_full/logs/ground_s${s}.log
  [ -f "$log" ] || { printf "   seed %-4s  (not started)\n" "$s"; continue; }
  ep=$(tr '\r' '\n' < "$log" | grep -oE "epoch=[0-9]+" | tail -1)
  step=$(tr '\r' '\n' < "$log" | grep -oE "[0-9]+/[0-9]+ \[" | tail -1 | tr -d ' [')
  rate=$(tr '\r' '\n' < "$log" | grep -oE "[0-9.]+s/it" | tail -1)
  oom=$(grep -c "OOM" "$log" 2>/dev/null)
  stat=$(grep -oE "TRAIN done|VAL done|TEST done|PIPELINE_DONE" "$log" | tail -1)
  printf "   seed %-4s  %-8s step=%-12s %-9s OOM=%-4s %s\n" "$s" "${ep:-epoch=0}" "${step:-...}" "${rate:-}" "${oom:-0}" "$stat"
done
echo
echo "## Baselines done (outputs/table2_full), x/3 seeds:"
for m in qwen2_5_vl crd_only kg_onto_rag vcd spin llava_1_5 llava_next ground; do
  n=$(ls outputs/table2_full/results/$m/seed_*_metrics.json 2>/dev/null | wc -l)
  printf "   %-14s %s/3\n" "$m" "$n"
done
echo
echo "## GPUs 5-9:"
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | sed -n '6,10p' | sed 's/^/   GPU /'
echo
echo "## GPU process titles (should be identifiable):"
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -iE "GROUND|Tahir|Code" | sed 's/^/   /'
echo "===================================================================="
