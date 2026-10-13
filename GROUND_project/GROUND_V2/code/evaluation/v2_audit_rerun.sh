#!/bin/bash
# V1 reproducibility audit: hash every V1 result JSON, re-run every V1 analysis script from saved predictions, re-hash, report differences.
V1=/home/tahirahmad/GROUND_project/GROUND_V1; OUT=/home/tahirahmad/GROUND_project/GROUND_V2/analysis/v1_rerun_hashes.txt
cd $V1; sha1sum results/TABLE_DATA/*.json | sort -k2 > /tmp/claude-2104/v1_before.txt
for s in v1_aggregation v1_paired_vs_compiler v1_main_results v1_seeds_and_oi v1_name_intervention v1_style_robustness v1_compute_matched v1_difficult_cases v1_cost_model v1_leakage_sensitivity v1_selective v1_equivalence v1_bool v1_stress v1_rename_draws v1_strong_prompt; do
  timeout 3000 python3 code/$s.py > /dev/null 2>&1 && echo "ran $s" || echo "FAILED $s"
done
sha1sum results/TABLE_DATA/*.json | sort -k2 > /tmp/claude-2104/v1_after.txt
{ echo "# V1 TABLE_DATA hashes before/after a full re-run ($(date -u))"; diff <(cat /tmp/claude-2104/v1_before.txt) <(cat /tmp/claude-2104/v1_after.txt) && echo "ALL IDENTICAL"; cat /tmp/claude-2104/v1_after.txt; } > $OUT
cat $OUT | head -5
