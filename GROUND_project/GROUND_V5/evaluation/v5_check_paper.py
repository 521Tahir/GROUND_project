"""Macro checker for paper_v5 (acceptance criterion: every number from a macro). Fails (exit 1) when
  (1) a \\V... macro used in the sources is not defined in generated/macros.tex,
  (2) a defined macro, or a generated table used by the paper, contains \\TBD,
  (3) a result section (sections/08*, 09*, 10*) or the abstract types a numeric literal with a decimal point or a percent sign outside a
      macro, a \\ref/\\cite/\\label, a comment or a length (e.g. 0.9\\columnwidth),
  (4) the build log reports undefined references/citations or an overfull box above 10 pt.
Usage: python3 v5_check_paper.py [paper_dir]"""
import glob, os, re, sys
P = sys.argv[1] if len(sys.argv) > 1 else "/home/tahirahmad/GROUND_project/paper_v5"
errs = []
defined = {}
mp = f"{P}/generated/macros.tex"
if not os.path.exists(mp): errs.append("generated/macros.tex missing")
else:
    for l in open(mp):
        m = re.match(r"\\newcommand\{\\(V[A-Za-z]+)\}\{(.*)\}\s*$", l.strip())
        if m: defined[m.group(1)] = m.group(2)
srcs = [f"{P}/main.tex"] + sorted(glob.glob(f"{P}/sections/*.tex")) + sorted(glob.glob(f"{P}/figures/*.tex"))
def strip_comments(t): return re.sub(r"(?<!\\)%.*", "", t)
used = set()
for f in srcs:
    t = strip_comments(open(f).read())
    for m in re.finditer(r"\\(V[A-Z][A-Za-z]*)", t): used.add((m.group(1), os.path.basename(f)))
for mname, f in sorted(used):
    if mname not in defined: errs.append(f"undefined macro \\{mname} in {f}")
    elif "TBD" in defined[mname]: errs.append(f"macro \\{mname} is TBD")
for t in glob.glob(f"{P}/generated/T*.tex"):
    if "TBD" in open(t).read(): errs.append(f"{os.path.basename(t)} contains TBD")
NUM = re.compile(r"(?<![\\A-Za-z{])(\d+\.\d+|\d+\s*\\?%)")
SAFE = re.compile(r"\\(ref|cref|Cref|cite[pt]?|label|input|includegraphics|resizebox|hspace|vspace|setlength|IfFileExists|pgfplotstableread)\b(\[[^]]*\])?\{[^}]*\}|[\d.]+\\(columnwidth|textwidth|linewidth)|\[[^]]*\]")
RESULT_FILE = re.compile(r"^(s?0?8|s?0?9|s?10)[_\-]|abstract|results|analysis|not_improve", re.I)
for f in [x for x in srcs if RESULT_FILE.search(os.path.basename(x))]:
    t = SAFE.sub("", strip_comments(open(f).read()))
    for m in NUM.finditer(t): errs.append(f"typed number '{m.group(0)}' in {os.path.basename(f)}")
logp = f"{P}/main.log"
if os.path.exists(logp):
    log = open(logp, errors="ignore").read()
    if re.search(r"undefined references|Citation .* undefined|Reference .* undefined", log): errs.append("undefined references/citations in main.log")
    for m in re.finditer(r"Overfull \\hbox \((\d+\.\d+)pt too wide\)", log):
        if float(m.group(1)) > 10: errs.append(f"overfull hbox {m.group(1)}pt")
else: errs.append("main.log missing (build the paper first)")
print(f"{len(used)} macro uses, {len(defined)} macros defined")
for e in errs: print("FAIL", e)
print("PASS" if not errs else f"{len(errs)} problem(s)"); sys.exit(1 if errs else 0)
