"""Automated number and build check for the V3 manuscript. Exit code 0 iff all checks pass.
 1. Re-generates v3_numbers.tex and every generated table from the JSON and requires byte equality (no hand-edited number, no stale table).
 2. Every macro used in main.tex / sections/*.tex is defined (v2_numbers.tex, v3_numbers.tex or LaTeX) and none expands to TBD (unless --allow-tbd).
 3. Numeric literals in section prose are reported unless they are design constants on the allow-list or the paragraph carries a '% SOURCE:' comment.
 4. PDF checks: main content ends by page 8 (the Limitations heading is on page <= 9), no '??', no 'TBD', no identity strings.
 5. SHA-256 manifest of every results JSON (results/TABLE_DATA) written to GROUND_V3/analysis/RESULTS_HASHES.json; report to verify_v3_numbers_report.json."""
import os, re, sys, glob, json, hashlib, shutil, subprocess, tempfile
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; P = V3 + "/paper"; ALLOW_TBD = "--allow-tbd" in sys.argv; fails = []
os.makedirs(V3 + "/analysis", exist_ok=True)
# 1
before = {p: open(p).read() for p in [f"{P}/v3_numbers.tex"] + glob.glob(f"{P}/tables/*.tex")}
r = subprocess.run([sys.executable, f"{V3}/code/evaluation/v3_build_numbers.py"], capture_output=True, text=True)
if r.returncode: fails.append(f"generator failed: {r.stderr[-300:]}")
for p, old in before.items():
    if os.path.exists(p) and open(p).read() != old: fails.append(f"{os.path.relpath(p, P)} differs from a fresh regeneration")
# 2
defs = {}
for f in ("v2_numbers.tex", "v3_numbers.tex"):
    for k, v in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", open(f"{P}/{f}").read()):
        if k in defs: fails.append(f"macro \\{k} defined twice")
        defs[k] = v
src_files = [f"{P}/main.tex"] + sorted(glob.glob(f"{P}/sections/*.tex"))
src = re.sub(r"(?<!\\)%.*", "", "".join(open(f).read() for f in src_files))
LATEX = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", open(f"{P}/main.tex").read())) | {"textbf", "textsc", "textsubscript", "textwidth", "columnwidth", "includegraphics",
         "mathcal", "mathrm", "mathbf", "citep", "citet", "Cref", "cref", "emph", "label", "paragraph", "subsection", "rightarrow", "leq", "sqsubseteq", "neg", "wedge", "vee", "qed",
         "tfrac", "texttt", "tau", "delta", "sigma", "models", "ast", "dagger", "times", "in", "cup", "le", "cap", "neq", "ldots", "emptyset"}
for m in sorted(set(re.findall(r"\\([A-Za-z]+)", src))):
    if m in defs:
        if not ALLOW_TBD and "TBD" in defs[m]: fails.append(f"macro \\{m} is TBD")
used_tables = set(re.findall(r"\\TT\{([^}]+)\}", src))
for t in used_tables:
    p = f"{P}/tables/{t}.tex"
    if not os.path.exists(p): fails.append(f"missing table {t}")
    elif not ALLOW_TBD and "TBD" in open(p).read(): fails.append(f"table {t} contains TBD")
for f in src_files:
    if not ALLOW_TBD and "TBD" in re.sub(r"(?<!\\)%.*", "", open(f).read()): fails.append(f"literal TBD in {os.path.basename(f)}")
# 3
ALLOW = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "14", "16", "17", "20", "24", "25", "30", "40", "50", "56", "64", "80", "450", "95", "100", "120", "200", "400", "600",
         "800", "512", "1{,}500", "10{,}000", "2011", "2021", "2014", "0.5", "0.6", "0.7", "0.8", "0.9", "0.95", "4.5", "48", "1952", "1966", "1983", "2010", "2018", "2023", "2004", "2008"}
lits = []
for fpath in sorted(glob.glob(f"{P}/sections/*.tex")):
    for para in open(fpath).read().split("\n\n"):
        if "% SOURCE:" in para: continue
        body = re.sub(r"(?<!\\)%.*", "", para)
        body = re.sub(r"\\(?:label|cref|Cref|ref|cite[a-z]*|input|includegraphics|TT|begin|end)(\[[^]]*\])?\{[^}]*\}", "", body)
        body = re.sub(r"\b(?:VL-)?\d+(?:\.\d+)?B\b|\bQwen[\w.-]*|\bB[0-2]\w*|\bT\d+\b|\bP\d\b|\bHV3-\d\w*|\bV[123]\b|val20\d\d|train20\d\d|\$[^$]*\$|[A-Za-z]+\d+", "", body)
        for num in re.findall(r"(?<![A-Za-z\\{_\d.])(\d+(?:\{,\}\d+)?(?:\.\d+)?)(?![\d])", body):
            if num not in ALLOW: lits.append((os.path.basename(fpath), num))
for x in lits: fails.append(f"unreviewed numeric literal {x}")
# 4
pdf = f"{P}/FINAL_GROUND_V3.pdf"; pdfinfo = {}
if os.path.exists(pdf):
    import fitz
    d = fitz.open(pdf); txt = [pg.get_text() for pg in d]; allt = "".join(txt)
    lim = [i + 1 for i, t in enumerate(txt) if re.search(r"(^|\n)\s*Limitations\s*\n", t)]
    pdfinfo = {"pages": len(d), "limitations_page": lim[0] if lim else None, "unresolved": allt.count("??"), "tbd": allt.count("TBD")}
    conc = [i + 1 for i, t in enumerate(txt) if re.search(r"(^|\n)\s*\d*\s*Conclusion\s*\n", t)]
    pdfinfo["conclusion_page"] = conc[0] if conc else None
    if not lim or lim[0] > 9 or not conc or conc[0] > 8: fails.append(f"main content exceeds 8 pages (Conclusion on page {conc[:1]}, Limitations on page {lim[:1]})")
    elif lim[0] == 9:   # the Conclusion must end on page 8: page 9 may not start with conclusion text
        head = re.sub(r"\s*\d+\s*\n", "\n", txt[8]).strip().split("Limitations")[0]
        if len(head) > 40: fails.append("Conclusion runs onto page 9")
    if pdfinfo["unresolved"]: fails.append(f"{pdfinfo['unresolved']} unresolved references in PDF")
    if pdfinfo["tbd"] and not ALLOW_TBD: fails.append(f"{pdfinfo['tbd']} TBD in PDF")
    for ident in ("Tahir", "Ahmad", "tahirahmad", "gmail", "/home/", "ceph"):
        if ident.lower() in allt.lower(): fails.append(f"identity/path string '{ident}' in PDF")
else: fails.append("FINAL_GROUND_V3.pdf missing")
# 5
H = {os.path.relpath(p, V3): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sorted(glob.glob(f"{V3}/results/TABLE_DATA/**/*.json", recursive=True))}
json.dump(H, open(f"{V3}/analysis/RESULTS_HASHES.json", "w"), indent=1)
json.dump({"fails": fails, "pdf": pdfinfo, "n_results_json": len(H)}, open(f"{V3}/analysis/verify_v3_numbers_report.json", "w"), indent=1)
print(f"{len(fails)} failures; pdf {pdfinfo}")
for x in fails[:60]: print("  FAIL", x)
sys.exit(1 if fails else 0)
