#!/bin/bash
# Build the GROUND-ONTO ACL revision (GROUND_V5_ACL_Revision/paper/main.pdf).
#   1. copy the program-generated inputs of the earlier versions (number macros, tables, figures) from their frozen locations;
#   2. regenerate every V5 macro/table from the result JSON (GROUND_V5/evaluation/v5_tables.py) unless --no-generate;
#   3. compile with tectonic; 4. run the macro/reference checker (GROUND_V5/evaluation/v5_check_paper.py); --strict fails the build on any finding.
# Usage: bash GROUND_V5_ACL_Revision/paper/build.sh [--no-generate] [--strict]
set -e
ROOT=/home/tahirahmad/GROUND_project; P=$ROOT/GROUND_V5_ACL_Revision/paper; RES=$ROOT/GROUND_V5/results/v5_confirmatory.json
GEN=1; STRICT=0
for a in "$@"; do case $a in --no-generate) GEN=0;; --strict) STRICT=1;; esac; done
cd $P; mkdir -p generated prior/tables prior/figures
# frozen program-generated inputs of the earlier versions (read-only copies; regenerate with GROUND_V3/paper/build_v3.sh / GROUND_V2 builds)
cp $ROOT/GROUND_V2/paper/acl_numbers.tex $ROOT/GROUND_V2/paper/acl_fallback.tex $ROOT/GROUND_V2/paper/v1_numbers.tex $ROOT/GROUND_V2/paper/v2_numbers.tex $ROOT/GROUND_V3/paper/v3_numbers.tex prior/
cp $ROOT/GROUND_V3/paper/tables/*.tex prior/tables/
cp $ROOT/GROUND_V3/paper/figures/*.pdf prior/figures/
# frozen V2 tables (tables/v1, tables/v1/reused, tables/v2) and V2 figures, used by the imported earlier-round appendices (read-only copies)
mkdir -p prior/tables_v2/v1/reused prior/tables_v2/v2
cp $ROOT/GROUND_V2/paper/tables/v1/*.tex prior/tables_v2/v1/; cp $ROOT/GROUND_V2/paper/tables/v1/reused/*.tex prior/tables_v2/v1/reused/; cp $ROOT/GROUND_V2/paper/tables/v2/*.tex prior/tables_v2/v2/
cp $ROOT/GROUND_V2/paper/figures/v1/*.pdf $ROOT/GROUND_V2/paper/figures/v2/*.pdf prior/figures/
if [ $GEN = 1 ] && [ -f $RES ]; then python3 $ROOT/GROUND_V5/evaluation/v5_tables.py "$RES" $P/generated | cut -c1-300
else echo "[build] V5 generator skipped ($([ -f $RES ] && echo --no-generate || echo "no $RES")); existing generated/ used"; fi
export PATH=/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:$PATH
tectonic -X compile main.tex --keep-logs > build.log 2>&1 || { grep -E "^error|error:" build.log | head -20; exit 1; }
echo "[build] main.pdf written; warnings: $(grep -c '^warning' build.log || true); pages: $(python3 -c "import fitz;print(len(fitz.open('main.pdf')))")"
if [ $STRICT = 1 ]; then python3 $ROOT/GROUND_V5/evaluation/v5_check_paper.py $P; else python3 $ROOT/GROUND_V5/evaluation/v5_check_paper.py $P | tail -n 15 || true; fi
