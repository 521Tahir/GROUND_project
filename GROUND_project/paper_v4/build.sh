#!/bin/bash
# Build the GROUND-V4 paper (paper_v4/main.pdf), mirroring the build of the previous paper in this repository:
#   1. regenerate every macro, table and figure-data file from the result JSON (GROUND_V4/evaluation/v4_tables.py writes generated/),
#      skipped when the confirmatory result file does not exist yet or with --no-generate;
#   2. compile with tectonic (runs bibtex itself; --keep-logs leaves main.log for the checker);
#   3. run the macro checker (GROUND_V4/evaluation/v4_check_paper.py). With --strict a checker failure fails the build;
#      otherwise its report is printed (expected while results are missing: undefined/TBD macros).
# Usage: bash paper_v4/build.sh [--no-generate] [--strict]
set -e
ROOT=/home/tahirahmad/GROUND_project; P=$ROOT/paper_v4; RES=$ROOT/GROUND_V4/results/v4_confirmatory.json
GEN=1; STRICT=0
for a in "$@"; do case $a in --no-generate) GEN=0;; --strict) STRICT=1;; esac; done
cd $P
[ -f acl.sty ] || cp $ROOT/GROUND_V3/paper/acl.sty .
[ -f acl_natbib.bst ] || cp $ROOT/GROUND_V3/paper/acl_natbib.bst .
if [ $GEN = 1 ] && [ -f "$RES" ]; then
  python3 $ROOT/GROUND_V4/evaluation/v4_tables.py "$RES" $P/generated | cut -c1-300
else
  echo "[build] generator skipped (no $RES or --no-generate); building with fallback macros"
fi
export PATH=/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:$PATH
tectonic -X compile main.tex --keep-logs > build.log 2>&1 || { grep -E "^error|error:" build.log | head -20; exit 1; }
echo "[build] main.pdf written; warnings: $(grep -c '^warning' build.log || true)"
if [ -f $ROOT/GROUND_V4/evaluation/v4_check_paper.py ]; then
  if [ $STRICT = 1 ]; then python3 $ROOT/GROUND_V4/evaluation/v4_check_paper.py $P
  else python3 $ROOT/GROUND_V4/evaluation/v4_check_paper.py $P | tail -n 15 || true; fi
fi
