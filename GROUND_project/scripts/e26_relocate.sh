#!/bin/bash
# E26 — relocate the GROUND cells produced under claim-parser ≤ v4.2.4 on benchmarks with non-bare
# existence questions (AMBER-d, GQA, SLAKE, VQA-RAD) to <exp>/_superseded_parser_v424/ with a README.
# Run ONLY after v4.2.5 is adopted (METHODOLOGY changelog) and BEFORE scripts/e26_rerun.sh.
# R2: directories are moved, never edited. Baseline (non-GROUND) cells are untouched.
source /home/tahirahmad/GROUND_project/scripts/env.sh
for exp in E19 E07 E21 E23 E29; do
  d=$GROUND_RESULTS/$exp; [ -d $d ] || continue; s=$d/_superseded_parser_v424; mkdir -p $s
  for r in $d/${exp}_ground*_amber_d_* $d/${exp}_ground*_gqa_n* $d/${exp}_ground*_slake_n* $d/${exp}_ground*_vqa_rad_n*; do
    [ -d "$r" ] || continue; case "$r" in *_superseded*) continue;; esac
    mv "$r" $s/ && echo "moved $(basename $r)"
  done
  cat > $s/README.md <<EOT
Superseded 2026-09-30 (E26): produced with claim-parser <= v4.2.4, which fired the existence claim on
non-bare questions (attributes, counts, negations, relations: "Is the grass green?", "Is there only one
dog?") and scored them with object-existence evidence. v4.2.5 (bare-claim rule) re-runs these cells;
the runs here are kept unmodified for provenance and are excluded from every table.
EOT
done
