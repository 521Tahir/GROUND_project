"""Automated number check for the V2 manuscript (M11). Exit code 0 iff all checks pass.
 1. Re-generates v1_numbers.tex / v2_numbers.tex / all generated tables into a temporary copy from the JSON and requires byte equality with
    the committed files (no hand-edited number, no stale table).
 2. Every macro used in main.tex and sections/*.tex is defined (v1/v2/acl numbers or LaTeX), and none expands to TBD (unless --allow-tbd).
 3. Numeric literals in the section prose are allowed only (a) inside LaTeX comments, (b) in paragraphs ending with a '% SOURCE:' comment,
    or (c) in a small allow-list of non-result constants (counts fixed by design: 80 COCO classes, 866 LVIS leaves, 30 edits, ...).
    Everything else is reported.
 4. No \\appendix in the full-length master.
 5. Hash manifest of every results JSON used (results/TABLE_DATA/*.json) written to analysis/RESULTS_HASHES.json for later tamper checks."""
import os, re, sys, glob, json, hashlib, shutil, subprocess, tempfile
V2 = "/home/tahirahmad/GROUND_project/GROUND_V2"; P = V2 + "/paper"; ALLOW_TBD = "--allow-tbd" in sys.argv
fails = []
# 1. regenerate into a temp copy and compare
tmp = tempfile.mkdtemp(prefix="v2verify_")
for f in ("v1_numbers.tex", "v2_numbers.tex"): shutil.copy2(f"{P}/{f}", f"{tmp}/{f}.committed")
tabs_before = {p: open(p).read() for p in glob.glob(f"{P}/tables/v2/*.tex") + glob.glob(f"{P}/tables/v1/*.tex")}
for s in ("code/evaluation/v2_build_v1_tables.py", "code/evaluation/v2_build_numbers.py"):
    r = subprocess.run([sys.executable, f"{V2}/{s}"], capture_output=True, text=True)
    if r.returncode: fails.append(f"generator failed: {s}: {r.stderr[-300:]}")
for f in ("v1_numbers.tex", "v2_numbers.tex"):
    if open(f"{P}/{f}").read() != open(f"{tmp}/{f}.committed").read(): fails.append(f"{f} differs from a fresh regeneration (stale or hand-edited)")
for p, old in tabs_before.items():
    if os.path.exists(p) and open(p).read() != old: fails.append(f"table {os.path.relpath(p, P)} differs from a fresh regeneration")
shutil.rmtree(tmp)
# 2. macros defined / TBD / duplicates
defs = {}; seen = {}
for f in ("acl_numbers.tex", "v1_numbers.tex", "v2_numbers.tex"):
    for k, v in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", open(f"{P}/{f}").read()):
        if k in seen: fails.append(f"macro \\{k} defined in both {seen[k]} and {f}")
        seen[k] = f; defs[k] = v
fallback = set(re.findall(r"\\providecommand\{\\([A-Za-z]+)\}", open(f"{P}/acl_fallback.tex").read()))
src_files = [f"{P}/main.tex"] + sorted(glob.glob(f"{P}/sections/*.tex"))
used_tables = set()
for fpath in src_files:
    for t in re.findall(r"\\(?:input|TT)\{(tables/[^}]+|v[12]/[^}]+)\}", open(fpath).read()): used_tables.add(t)
src = "".join(open(f).read() for f in src_files)
NUMPAT = re.compile(r"\\((?:[a-z]{1,3}[A-Z][A-Za-z]*))")
used = set(NUMPAT.findall(re.sub(r"(?<!\\)%.*", "", src)))
LATEX_OK = {"textbf", "textsc", "textsubscript", "textwidth", "columnwidth", "includegraphics", "mathcal", "mathrm", "mathbf", "citealp", "citep", "Cref", "cref", "emph", "label",
            "ldots", "setminus", "sqcup", "sqcap", "sqsubseteq", "subsection", "paragraph", "rightarrow", "leq", "geq", "tfrac", "midrule", "toprule", "bottomrule"}
for m in sorted(used):
    if m in LATEX_OK or m.startswith(("text", "math", "begin", "end", "new", "re", "set", "use", "small", "large", "foot", "multi", "resize", "center")): continue
    if m not in defs and m not in fallback: fails.append(f"undefined macro \\{m}")
    elif not ALLOW_TBD and "TBD" in defs.get(m, "TBD" if m in fallback else ""): fails.append(f"macro \\{m} is TBD")
if not ALLOW_TBD:
    for t in used_tables:
        p = f"{P}/{t}" + ("" if t.endswith(".tex") else ".tex") if t.startswith("tables/") else f"{P}/tables/{t}.tex"
        if os.path.exists(p) and ("TBD" in open(p).read() or "pending" in open(p).read()): fails.append(f"table {t} contains TBD/pending")
# 3. numeric literals in prose
ALLOW = {"80", "866", "30", "16", "14", "0.3", "10{,}000", "1{,}024", "320", "384", "900", "2{,}400", "800", "500", "200", "400", "150", "300", "450", "25", "38", "36", "64", "40", "2{,}906", "5",
         "1", "2", "3", "4", "0", "10", "20", "50", "1.0", "0.5", "95", "90", "7B", "32B", "48", "4.5", "2014", "2017", "2015", "2019", "2021", "15", "12", "6", "7", "8", "29", "67", "21", "27", "31", "11", "9", "13", "199", "396", "1997", "1952", "1966", "1991", "2023", "281", "265", "41", "100",
         # design constants reviewed by hand: Bool-V2 positive-rate filter (0.1, 0.6), significance level (0.05), selection tolerance (0.1), 10,000 resamples,
         # 70 tested comparisons (V1 family size), 49-edit cost scenario, 1,000 random renamings, 32-leaf random unions, licence "CC BY 4.0"
         "0.1", "0.6", "0.05", "000", "70", "49", "1{,}000", "32", "4.0", "2{,}048", "0.7", "0.8", "0.9", "0.95"}
lit_report = []
for fpath in sorted(glob.glob(f"{P}/sections/*.tex")):
    paras = open(fpath).read().split("\n\n")
    for para in paras:
        if "% SOURCE:" in para: continue
        body = re.sub(r"(?<!\\)%.*", "", para)
        body = re.sub(r"\\(?:label|cref|Cref|ref|cite[a-z]*|input|includegraphics|TT|TR|begin|end)(\[[^]]*\])?\{[^}]*\}", "", body)
        body = re.sub(r"\$[^$]*\$", lambda m: "" if not re.search(r"\d+\.\d", m.group(0)) else m.group(0), body)
        body = re.sub(r"\b(?:VL-)?\d+B\b|\b\d{4}-\d{2}-\d{2}\b|\bQwen[\w.-]*|\bInternVL[\w.-]*|\bLLaVA[\w.-]*|\bA4\w*|\bB[0-2]\w*|\bT[1-8]\b|\bP\d+\b|\bW[1-9]\b|\bH[1-3]\b|\bE\d+\b|\bG0\d\b|val20\d\d|train20\d\d|v4\.\d\.\d", "", body)
        for num in re.findall(r"(?<![A-Za-z\\{_\d.])(\d+(?:\{,\}\d+)?(?:\.\d+)?)(?![\d])", body):
            if num not in ALLOW: lit_report.append((os.path.basename(fpath), num))
# 4. no appendix
if "\\appendix" in src: fails.append("\\appendix present in the full-length master")
# 5. results hash manifest
H = {os.path.relpath(p, V2): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sorted(glob.glob(f"{V2}/results/TABLE_DATA/**/*.json", recursive=True))}
json.dump(H, open(f"{V2}/analysis/RESULTS_HASHES.json", "w"), indent=1)
rep = {"fails": fails, "numeric_literals_to_review": lit_report, "n_macros_used": len(used), "n_results_json": len(H)}
json.dump(rep, open(f"{V2}/analysis/verify_v2_numbers_report.json", "w"), indent=1)
print(f"{len(fails)} failures; {len(lit_report)} literal numbers to review")
for x in fails[:40]: print("  FAIL", x)
for x in lit_report[:60]: print("  LITERAL", x)
sys.exit(1 if fails else 0)
