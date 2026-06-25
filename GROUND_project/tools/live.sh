#!/bin/bash
# Live Table 2 progress. Run:  watch -n 15 bash tools/live.sh
cd /home/tahirahmad/GROUND_project
echo "===== GROUND Table 2 — live $(date '+%H:%M:%S') ====="
echo
echo "## test seeds done (target 3/3):"
for m in ground qwen2_5_vl crd_only kg_onto_rag vcd spin llava_1_5 llava_next; do
  t=$(ls outputs/table2_full/results/$m/seed_*_test_metrics.json 2>/dev/null | wc -l)
  mark=""; [ "$t" = "3" ] && mark="DONE"
  printf "   %-14s %s/3 %s\n" "$m" "$t" "$mark"
done
echo
echo "## running jobs (current dataset iter):"
for f in outputs/table2_full/logs/cmpl_*.log outputs/table2_full/logs/rr_*.log; do
  [ -f "$f" ] || continue
  l=$(tr '\r' '\n' < "$f" | grep -E "eval |DONE|OutOfMemory|Error" | tail -1)
  [ -n "$l" ] && printf "   %-24s %s\n" "$(basename "$f" .log)" "${l:0:58}"
done
echo
echo "## rerun (ground s42 + llava_next s100):"
grep -E "START|DONE|COMPLETE" outputs/table2_full/logs/rerun_two.log 2>/dev/null | sed 's/^/   /' || echo "   waiting for idle GPU"
echo
echo "## GPUs 5-9 (mem used / util) — should be 1 proc each:"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n '6,10p' | sed 's/^/   GPU /'
echo "==================================================="
