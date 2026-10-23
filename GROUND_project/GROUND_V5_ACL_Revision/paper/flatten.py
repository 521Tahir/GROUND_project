"""Flatten the ACL revision into one self-contained LaTeX file + figures directory and verify it compiles to the same page count.
Every \\input{X} (sections, generated tables, prior macros/tables, figure sources) is inlined between '%%% begin X' / '%%% end' markers; the
bibliography is inlined from main.bbl; figure PDFs are copied to release/figures/. Usage: python3 flatten.py"""
import os, re, shutil, subprocess, sys
P = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(os.path.dirname(P), sys.argv[1] if len(sys.argv) > 1 else "release"); os.makedirs(os.path.join(R, "figures"), exist_ok=True)
def inline(path, depth=0):
    if depth > 8: raise RuntimeError("input nesting too deep: " + path)
    path = subst(path); full = path if path.endswith(".tex") else path + ".tex"; full = os.path.join(P, full)
    if not os.path.exists(full): raise FileNotFoundError(full)
    out = []
    for line in open(full):
        code = re.sub(r"(?<!\\)%.*", "", line)
        m = re.search(r"\\input\{([^}]*)\}", code)
        if m and "\\IfFileExists" not in code and "\\newcommand" not in code:
            out.append(line[:m.start()] if line[:m.start()].strip() else "")
            out.append(f"%%% begin {m.group(1)}\n" + inline(m.group(1), depth + 1) + "\n%%% end\n" + line[m.end():])
        else: out.append(line)
    return "".join(out)
src = open(os.path.join(P, "main.tex")).read()
# path macros used inside \input{...} (e.g. \newcommand{\VtwoTables}{prior/tables_v2}) are substituted textually before inlining
PATHMAC = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{((?:prior|generated|figures)[^}]*)\}", src))
def subst(path):
    for k, v in PATHMAC.items(): path = path.replace("\\" + k, v)
    return path
# macro inputs guarded by \IfFileExists{generated/macros.tex}: inline directly
src = src.replace("\\IfFileExists{generated/macros.tex}{\\input{generated/macros.tex}}{}", "\\input{generated/macros.tex}")
# table-inclusion commands defined with \input inside \newcommand are expanded by inlining their uses below
defs = dict(re.findall(r"\\newcommand\{\\(TT|TTold|TRold|GenTable)\}\[1\]\{\\input\{([^}]*)#1[^}]*\}\}", src))
tmp = os.path.join(P, "_flat_main.tex"); open(tmp, "w").write(src)
flat = inline("_flat_main")
os.remove(tmp)
for cmd, base in defs.items():
    def rep(m, base=base):
        name = m.group(1); b = subst(base); return f"%%% begin {b}{name}.tex\n" + open(os.path.join(P, f"{b}{name}.tex")).read() + "\n%%% end\n"
    flat = re.sub(r"\\" + cmd + r"\{([^}]*)\}", rep, flat)
# \GenTableFit{X}{w} -> adjustbox around the inlined table
flat = re.sub(r"\\GenTableFit\{([^}]*)\}\{([^}]*)\}", lambda m: "\\begin{adjustbox}{max width=" + m.group(2) + "}\n%%% begin generated/" + m.group(1) + ".tex\n" + open(os.path.join(P, "generated", m.group(1) + ".tex")).read() + "\n%%% end\n\\end{adjustbox}", flat)
# \GenTable{X} (guarded by \IfFileExists in main.tex) -> the inlined generated table (after GenTableFit, whose first argument it would otherwise eat)
def _gentable_line(line):
    code_end = re.search(r"(?<!\\)%", line); code = line if not code_end else line[:code_end.start()]
    return re.sub(r"\\GenTable\{([^}]*)\}", lambda m: m.group(0) if "#" in m.group(1) else "%%% begin generated/" + m.group(1) + ".tex\n" + open(os.path.join(P, "generated", m.group(1) + ".tex")).read() + "\n%%% end\n", code) + (line[code_end.start():] if code_end else "")
flat = "\n".join(_gentable_line(l) for l in flat.split("\n"))
bbl = os.path.join(P, "main.bbl")
if os.path.exists(bbl): flat = re.sub(r"\\bibliography\{[^}]*\}", lambda m: "%%% begin main.bbl\n" + open(bbl).read() + "\n%%% end\n", flat)
# figures: copy every referenced PDF into release/figures and point the paths there
figs = set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", flat))
for f in figs:
    for cand in (f, f + ".pdf", os.path.join("prior/figures", os.path.basename(f)), os.path.join("figures", os.path.basename(f))):
        c = os.path.join(P, cand)
        if os.path.exists(c): shutil.copy(c, os.path.join(R, "figures", os.path.basename(c))); break
    else: print("WARNING figure not found", f)
flat = re.sub(r"(\\includegraphics(?:\[[^]]*\])?\{)([^}]*)\}", lambda m: m.group(1) + "figures/" + os.path.basename(m.group(2)) + "}", flat)
flat = re.sub(r"\\graphicspath\{\{[^}]*\}\}", lambda m: "\\graphicspath{{figures/}}", flat)
open(os.path.join(R, (sys.argv[2] if len(sys.argv) > 2 else "GROUND_V5_ACL_Revised") + ".tex"), "w").write(flat)
for f in ("acl.sty", "acl_natbib.bst", "main.bib", "novelty_refs.bib"):
    if os.path.exists(os.path.join(P, f)): shutil.copy(os.path.join(P, f), R)
print("flattened:", len(flat), "chars;", flat.count("%%% begin"), "blocks; figures", len(os.listdir(os.path.join(R, "figures"))))
env = dict(os.environ, PATH="/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin:" + os.environ["PATH"])
r = subprocess.run(["tectonic", "-X", "compile", (sys.argv[2] if len(sys.argv) > 2 else "GROUND_V5_ACL_Revised") + ".tex"], cwd=R, env=env, capture_output=True, text=True)
if r.returncode: print(r.stderr[-3000:]); sys.exit("release compile failed")
import fitz; a, b = fitz.open(os.path.join(R, (sys.argv[2] if len(sys.argv) > 2 else "GROUND_V5_ACL_Revised") + ".pdf")), fitz.open(os.path.join(P, "main.pdf"))
same = sum(a[i].get_text() == b[i].get_text() for i in range(min(len(a), len(b))))
print(f"release pages {len(a)} vs paper {len(b)}; identical text pages {same}")
