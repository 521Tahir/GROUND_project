#!/bin/bash
# GROUND V1: regenerate every table/figure/macro from result JSON, then compile paper/FINAL_GROUND_V1.pdf (no appendix).
set -e
V1=/home/tahirahmad/GROUND_project/GROUND_V1; cd $V1
python code/v1_sync_reused.py
python code/v1_build_tables.py
python code/v1_make_figures.py
python - <<'PY'
import re, glob
P="/home/tahirahmad/GROUND_project/GROUND_V1/paper"
src="".join(open(f).read() for f in [P+"/main.tex"]+sorted(glob.glob(P+"/sections/*.tex")))
assert "\\appendix" not in src, "no appendix allowed"
defined=set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", open(P+"/v1_numbers.tex").read()+open(P+"/acl_numbers.tex").read()+open(P+"/acl_fallback.tex").read()))
used=set(re.findall(r"\\((?:[mapnyckwlrs][A-Z]|[mapnyckwlrs]o[A-Z]|[mapnyckwlrs]oT)[A-Za-z]*|n[A-Z][A-Za-z]*)", src))
LATEX={"noindent","newcommand","nolinkurl","newline","normalsize","nabla","neq","nosep","ldots","label","leq","log","left","linewidth","small","sqcup","sqsubseteq","sqcap","setlist","subsection","section","square","sigma","subseteq","setminus","sum","cdot","cite","citep","citealp","cref","Cref","centering","caption","cdots","checkmark","rightarrow","resizebox","renewcommand","ref","right","rule","rho","mathcal","mathbf","midrule","min","max","models","multicolumn","mathrm","maketitle","emph","end","epsilon","exists","textbf","textsc","textwidth","times","toprule","tau","item","input","includegraphics","ind","pi","paragraph","phantom","prime","cap","cup","alpha","beta","delta","ast","S","dagger","ddagger","quad","sim","neg","wedge","varepsilon","kappa","lambda","pm","in","not","notin","approx","ge","le","gets","geq","newtheorem","crefname","setcounter","small","Call","Function","EndFunction","If","EndIf","State","Return","Comment","ontov","onto","ours","bench","TT","TR"}
miss=sorted(u for u in used if u not in defined and u not in LATEX and not u.startswith(("text","math","begin","end","new","re")))
print("pending macros (TBD):", len(miss), miss[:40])
open(P+"/v1_pending.tex","w").write("% visible placeholders for macros whose runs are not finished\n"+"".join(f"\\providecommand{{\\{m}}}{{\\textbf{{TBD}}}}\n" for m in miss))
PY
cd paper; grep -q "v1_pending" main.tex || sed -i 's/\\input{v1_numbers}/\\input{v1_numbers}\n\\input{v1_pending}/' main.tex
export PATH=/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:$PATH
tectonic -X compile main.tex > build.log 2>&1 || { grep -E "^error|! " build.log | head -20; exit 1; }
grep -E "warning: .*(undefined|Reference)" build.log | sort -u | head -20 || true
cp main.pdf FINAL_GROUND_V1.pdf; ls -la FINAL_GROUND_V1.pdf
