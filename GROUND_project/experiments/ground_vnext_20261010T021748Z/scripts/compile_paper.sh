#!/bin/bash
# regenerate macros + visible TBD fallbacks for pending runs, then compile the paper
set -e
W=/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z; cd $W
python scripts/build_paper_macros.py
python - <<'PY'
import re
W="/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/paper"
t=open(f"{W}/main.tex").read(); used=sorted(set(re.findall(r"\\(n[A-Z][A-Za-z]*)", t)))
d=set(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}", open(f"{W}/numbers.tex").read()))
miss=[u for u in used if u not in d]; print("pending macros:", miss)
open(f"{W}/fallback.tex","w").write("% visible placeholders for macros whose runs are not finished\n"+"".join(f"\\providecommand{{\\{m}}}{{\\textbf{{TBD}}}}\n" for m in used))
PY
cd paper; export PATH=/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:$PATH
tectonic -X compile main.tex 2>&1 | grep -v "CA root" | grep -E "^error|Overfull|undefined" | sort -u | head -20 || true
ls -la main.pdf
