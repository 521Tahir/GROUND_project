#!/bin/bash
# Regenerate every V3 macro, table and figure from result JSON, compile FINAL_GROUND_V3.pdf, and verify.
# Usage: bash paper/build_v3.sh [--allow-tbd]
set -e
V3=/home/tahirahmad/GROUND_project/GROUND_V3; cd $V3
cp ../GROUND_V2/paper/v2_numbers.tex paper/v2_numbers.tex        # frozen V2 results (tag v2-final), read-only input
python3 code/evaluation/v3_build_numbers.py | cut -c1-300
python3 code/evaluation/v3_make_figures.py
export PATH=/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:$PATH
cd $V3/paper && tectonic -X compile main.tex > build.log 2>&1 || { grep -E "^error" build.log | head; exit 1; }
cp main.pdf FINAL_GROUND_V3.pdf
cd $V3 && python3 code/verify_v3_numbers.py "$@"
