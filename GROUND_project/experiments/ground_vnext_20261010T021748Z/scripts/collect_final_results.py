"""FINAL_RESULTS_ALL.{csv,json}: every cell of every auto-generated paper_tables/*.tex (tables are script outputs; this is an index, not a new source)."""
import glob, json, csv, re, os
W = "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z"; rows = []
def clean(s): return re.sub(r"\\textbf\{(.*)\}", r"\1", s).replace("$\\pm$", "±").replace("$\\uparrow$", "↑").replace("$\\downarrow$", "↓").replace("\\_", "_").replace("\\&", "&").strip()
for p in sorted(glob.glob(W + "/paper_tables/*.tex")):
    t = os.path.basename(p)[:-4]; hdr = None
    for line in open(p):
        line = line.strip()
        if not line.endswith("\\\\") or line.startswith("%") or "multicolumn" in line: continue
        cells = [c.strip() for c in line[:-2].split(" & ")]
        if hdr is None: hdr = cells; continue
        for h, c in zip(hdr[1:], cells[1:]):
            rows.append({"table": t, "row": clean(cells[0]), "column": clean(h), "value": clean(c), "bold_best": "\\textbf" in c})
with open(W + "/FINAL_RESULTS_ALL.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["table", "row", "column", "value", "bold_best"]); w.writeheader(); w.writerows(rows)
json.dump(rows, open(W + "/FINAL_RESULTS_ALL.json", "w"), indent=1); print(len(rows), "cells from", len(glob.glob(W + "/paper_tables/*.tex")), "tables")
