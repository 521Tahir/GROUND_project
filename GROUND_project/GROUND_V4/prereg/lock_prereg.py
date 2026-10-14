"""Lock the GROUND-V4 pre-registration: sha256 of every benchmark file, the analysis script and PREREGISTRATION.md
-> PREREGISTRATION_HASHES.json; render PREREGISTRATION.md to preregistration_v4.pdf (minimal Markdown -> LaTeX, tectonic)."""
import hashlib, json, os, re, subprocess, sys, datetime
ROOT = "/home/tahirahmad/GROUND_project"; OV = f"{ROOT}/experiments/ground_vnext_20261010T021748Z/ontocontrol/v4"
TECTONIC = "/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin/tectonic"
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
files = sorted(f"{OV}/{f}" for f in os.listdir(OV) if f.endswith((".json", ".jsonl")))
files += [f"{ROOT}/PREREGISTRATION.md", f"{ROOT}/GROUND_V4/evaluation/v4_confirmatory.py",
          f"{ROOT}/GROUND_V4/benchmarks_v4/build_v4_benchmarks.py", f"{ROOT}/GROUND_V4/benchmarks_v4/verify_v4_gold.py",
          f"{ROOT}/GROUND_V4/benchmarks_v4/policies.py", f"{ROOT}/GROUND_V4/benchmarks_v4/annotation/items.json",
          f"{ROOT}/GROUND_V4/benchmarks_v4/annotation/instructions.md"]
WT = f"{ROOT}/experiments/ground_vnext_20261010T021748Z/code/GROUND_project"
files += sorted(f"{WT}/scripts/vnext/{f}" for f in os.listdir(f"{WT}/scripts/vnext") if f.startswith(("oc_v4_", "v4_prompts")) and f.endswith(".py"))
files += sorted(f"{ROOT}/GROUND_V4/{d}/{f}" for d in ("credal", "conformal", "fragment_v4", "cegtr") for f in os.listdir(f"{ROOT}/GROUND_V4/{d}") if f.endswith(".py"))
H = {"created_utc": datetime.datetime.utcnow().isoformat() + "Z",
     "git_head_before_lock": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"]).decode().strip(),
     "worktree_vnext_head": subprocess.check_output(["git", "-C", WT, "rev-parse", "HEAD"]).decode().strip(),
     "dirty_paths": subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain", "--", "GROUND_V4", "PREREGISTRATION.md",
                                             "experiments/ground_vnext_20261010T021748Z/ontocontrol/v4"]).decode().split("\n")[:20],
     "files": {os.path.relpath(p, ROOT): sha(p) for p in files}}
json.dump(H, open(f"{ROOT}/PREREGISTRATION_HASHES.json", "w"), indent=1)

def tex_inline(s):
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        s = s.replace(a, b)
    s = s.replace("\\textbackslash\\{\\}", "\\textbackslash{}")
    s = re.sub(r"`([^`]+)`", r"\\texttt{\1}", s); s = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", s); s = re.sub(r"\*([^*]+)\*", r"\\emph{\1}", s)
    return s
out, inlist = [], False
for line in open(f"{ROOT}/PREREGISTRATION.md").read().splitlines():
    if line.startswith("- "):
        if not inlist: out.append("\\begin{itemize}"); inlist = True
        out.append("\\item " + tex_inline(line[2:])); continue
    if inlist and line.startswith("  ") and line.strip(): out.append(tex_inline(line.strip())); continue
    if inlist: out.append("\\end{itemize}"); inlist = False
    if line.startswith("# "): out.append("\\section*{" + tex_inline(line[2:]) + "}")
    elif line.startswith("## "): out.append("\\subsection*{" + tex_inline(line[3:]) + "}")
    elif re.match(r"^\d+\. ", line): out.append("\\par\\noindent " + tex_inline(line))
    else: out.append(tex_inline(line) if line.strip() else "")
if inlist: out.append("\\end{itemize}")
out.append("\\subsection*{File hashes (sha256)}\\begin{footnotesize}\\begin{itemize}")
out += ["\\item \\texttt{" + tex_inline(k) + "}: \\texttt{" + v + "}" for k, v in H["files"].items()]
out.append("\\end{itemize}\\end{footnotesize}")
doc = ("\\documentclass[10pt]{article}\\usepackage[margin=2cm]{geometry}\\usepackage{fontspec}"
       "\\setmainfont{DejaVu Serif}\\setmonofont{DejaVu Sans Mono}[Scale=0.85]\\usepackage[hidelinks]{hyperref}\\sloppy\\begin{document}\n" + "\n".join(out) + "\n\\end{document}\n")
os.makedirs(f"{ROOT}/GROUND_V4/prereg/build", exist_ok=True); open(f"{ROOT}/GROUND_V4/prereg/build/preregistration_v4.tex", "w").write(doc)
subprocess.check_call([TECTONIC, "-o", f"{ROOT}/GROUND_V4/prereg/build", f"{ROOT}/GROUND_V4/prereg/build/preregistration_v4.tex"])
os.replace(f"{ROOT}/GROUND_V4/prereg/build/preregistration_v4.pdf", f"{ROOT}/preregistration_v4.pdf")
print("hashed", len(H["files"]), "files; pdf written")
