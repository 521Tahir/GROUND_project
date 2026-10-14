#!/bin/bash
# Full-length GROUND V3 technical report: regenerate macros, tables, figures and imported prior sections from JSON, compile, check.
set -e
V3=/home/tahirahmad/GROUND_project/GROUND_V3; cd $V3
cp ../GROUND_V2/paper/v2_numbers.tex paper/v2_numbers.tex
python3 code/evaluation/v3_build_numbers.py | cut -c1-120
python3 code/evaluation/v3_make_figures.py
python3 code/evaluation/v3_import_prior_sections.py
export PATH=/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:$PATH
cd $V3/paper/full && tectonic -X compile main.tex > build.log 2>&1 || { grep -E "^error" build.log | head; exit 1; }
cp main.pdf ../FINAL_GROUND_V3_FULL.pdf
python3 - <<'PY'
import fitz, sys
d = fitz.open("/home/tahirahmad/GROUND_project/GROUND_V3/paper/FINAL_GROUND_V3_FULL.pdf"); t = "".join(p.get_text() for p in d)
bad = {"unresolved": t.count("??"), "TBD": t.count("TBD"), "identity": sum(t.lower().count(x) for x in ("tahir", "gmail", "/home/", "ceph"))}
print("FULL pages", len(d), bad); sys.exit(1 if any(bad.values()) else 0)
PY
