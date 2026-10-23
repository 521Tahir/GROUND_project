#!/bin/bash
# Build the 8-page ACL conference version of GROUND-ONTO (GROUND_V5_ACL_Revision/paper_short/main.pdf).
# This build NEVER regenerates macros or tables: generated/, prior/ and figures/ are symlinks to the long paper's directories, which
# GROUND_V5_ACL_Revision/paper/build.sh populates (run that first). Steps: 1. compile with tectonic; 2. run the macro/reference checker
# (GROUND_V5/evaluation/v5_check_paper.py); --strict fails the build on any finding; 3. report the page on which Limitations starts
# (the ACL body, abstract through conclusion, must end on page 8 at the latest).
# Usage: bash GROUND_V5_ACL_Revision/paper_short/build.sh [--strict]
set -e
ROOT=/home/tahirahmad/GROUND_project; P=$ROOT/GROUND_V5_ACL_Revision/paper_short
STRICT=0
for a in "$@"; do case $a in --strict) STRICT=1;; esac; done
cd $P
for d in generated prior figures; do [ -e $d ] || { echo "[build] $P/$d missing: build the long paper first (paper/build.sh)"; exit 1; }; done
export PATH=/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:$PATH
tectonic -X compile main.tex --keep-logs > build.log 2>&1 || { grep -E "^error|error:" build.log | head -20; exit 1; }
echo "[build] main.pdf written; warnings: $(grep -c '^warning' build.log || true); pages: $(python3 -c "import fitz;print(len(fitz.open('main.pdf')))"); Limitations heading on page: $(python3 -c "import fitz; d=fitz.open('main.pdf'); print([i+1 for i,p in enumerate(d) if 'Limitations' in p.get_text()][:1])")"
if [ $STRICT = 1 ]; then python3 $ROOT/GROUND_V5/evaluation/v5_check_paper.py $P; else python3 $ROOT/GROUND_V5/evaluation/v5_check_paper.py $P | tail -n 15 || true; fi
