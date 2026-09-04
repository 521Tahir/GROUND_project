#!/usr/bin/env python3
"""gen_tables.py — Generate table2_extended.xlsx and table2_extended.tex.

Reads outputs/table2_extended/table2_extended.csv and produces:
  - table2_extended.xlsx   (with conditional formatting)
  - table2_extended.tex    (publication-ready LaTeX booktabs table)

Usage:
    python tools/gen_tables.py \\
        --csv outputs/table2_extended/table2_extended.csv \\
        --outdir /ceph_data/tahirahmad/GROUND/tables
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

_CEPH  = Path("/ceph_data/tahirahmad/GROUND")
_LOCAL = Path("outputs/tables")


def resolve_outdir() -> Path:
    try:
        p = _CEPH / "tables"
        p.mkdir(parents=True, exist_ok=True)
        return p
    except Exception:
        p = _LOCAL
        p.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

LATEX_HEADER = r"""\begin{table*}[ht]
\centering
\caption{Extended Table 2 — Accuracy, ontology grounding, and calibration
  for all 11 methods across 7 benchmarks (3 seeds, 10k bootstrap 95\% CI).
  \textbf{Bold} = best per column; \underline{underline} = second-best.
  $\dagger$ = backbone reference (no fine-tuning). OCR\,$\uparrow$, Concept\,F1\,$\uparrow$;
  OVC\,$\downarrow$, ECE\,$\downarrow$. MMHal requires GPT-4 API (omitted).}
\label{tab:main_extended}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrrrrrrrr}
\toprule
"""

LATEX_FOOTER = r"""\bottomrule
\end{tabular}%
}
\vspace{1pt}
{\small OCR = Ontology Consistency Rate (\%)\,$\uparrow$;
  OVC = Avg violations / sample\,$\downarrow$;
  ECE = Expected Calibration Error\,$\downarrow$;
  Concept\,F1 = macro-F1 over ontology vocabulary\,$\uparrow$.
  --- = metric unavailable.}
\end{table*}
"""

COL_GROUPS = {
    "Accuracy": ["POPE_F1", "A_OKVQA", "OK_VQA", "GQA", "ScienceQA", "MMMU", "MuSLR"],
    "Ontology": ["OCR", "OVC"],
    "Calib":    ["ECE"],
    "Concept":  ["Concept_F1"],
}

ALL_COLS = (
    ["Method"]
    + COL_GROUPS["Accuracy"]
    + COL_GROUPS["Ontology"]
    + COL_GROUPS["Calib"]
    + COL_GROUPS["Concept"]
)

COL_DISPLAY = {
    "POPE_F1":    r"POPE\,F1",
    "A_OKVQA":    r"A-OKVQA",
    "OK_VQA":     r"OK-VQA",
    "GQA":        r"GQA",
    "ScienceQA":  r"ScienceQA",
    "MMMU":       r"MMMU",
    "MuSLR":      r"MuSLR",
    "OCR":        r"OCR\,(\%)",
    "OVC":        r"OVC",
    "ECE":        r"ECE",
    "Concept_F1": r"CF1",
}

# Columns where lower is better (for formatting)
LOWER_BETTER = {"OVC", "ECE"}

BACKBONE_METHODS = {"Qwen2.5-VL", "CRD-only"}


def _mean_val(cell: str) -> float | None:
    """Extract mean from 'mean±std [lo, hi]' or 'mean±std' or bare float."""
    if not cell or cell in ("—", "N/A", "— (unavailable)", "— (no valid conf scores)"):
        return None
    try:
        return float(cell.split("±")[0].strip())
    except ValueError:
        return None


def _format_cell_latex(cell: str, is_best: bool, is_second: bool) -> str:
    if not cell or cell in ("—", "N/A", "— (unavailable)", "— (no valid conf scores)"):
        return r"\textemdash"
    # Extract mean and CI for display
    if "±" in cell and "[" in cell:
        mean_s = cell.split("±")[0].strip()
        try:
            rest = cell.split("[")[1].rstrip("]")
            lo, hi = rest.split(",")
            val = f"{float(mean_s):.1f}" if "." in mean_s else mean_s
            ci  = f"{float(lo):.1f},{float(hi):.1f}"
            display = f"{val}\\,{{\\small\\textsubscript{{[{ci}]}}}}"
        except Exception:
            display = mean_s
    elif "±" in cell:
        mean_s = cell.split("±")[0].strip()
        std_s  = cell.split("±")[1].strip()
        display = f"{mean_s}\\small{{±{std_s}}}"
    else:
        display = cell

    if is_best:
        return r"\textbf{" + display + "}"
    if is_second:
        return r"\underline{" + display + "}"
    return display


def _find_best(rows: list, col: str, lower_better: bool) -> tuple:
    """Return (best_method, second_method) by column value."""
    vals = []
    for row in rows:
        v = _mean_val(row.get(col, ""))
        if v is not None:
            vals.append((v, row["Method"]))
    if not vals:
        return None, None
    vals.sort(key=lambda x: x[0], reverse=not lower_better)
    best   = vals[0][1] if len(vals) > 0 else None
    second = vals[1][1] if len(vals) > 1 else None
    return best, second


def write_latex(rows: list, outpath: Path):
    cols_display = [COL_DISPLAY.get(c, c) for c in ALL_COLS[1:]]

    # Find best/second per column
    best_map:   dict = {}
    second_map: dict = {}
    for col in ALL_COLS[1:]:
        b, s = _find_best(rows, col, lower_better=(col in LOWER_BETTER))
        best_map[col]   = b
        second_map[col] = s

    lines = [LATEX_HEADER]

    # Column header
    hdr = "Method"
    n_acc = len(COL_GROUPS["Accuracy"])
    hdr_line = r"\multirow{2}{*}{\textbf{Method}}"
    hdr_line += r" & \multicolumn{" + str(n_acc) + r"}{c}{\textbf{Accuracy (\%)}} "
    hdr_line += r"& \multicolumn{2}{c}{\textbf{Ontology}} "
    hdr_line += r"& \textbf{Calib} & \textbf{CF1} \\"
    lines.append(hdr_line)
    lines.append(r"\cmidrule(lr){2-" + str(1 + n_acc) + r"} "
                 r"\cmidrule(lr){" + str(2 + n_acc) + r"-" + str(3 + n_acc) + r"}")

    sub_hdr = " & ".join([r"\textbf{" + COL_DISPLAY.get(c, c) + "}" for c in ALL_COLS[1:]])
    lines.append(sub_hdr + r" \\")
    lines.append(r"\midrule")

    for row in rows:
        method = row["Method"]
        dagger = r"$\dagger$" if method in BACKBONE_METHODS else ""
        cells  = [method + dagger]
        for col in ALL_COLS[1:]:
            cell = row.get(col, "—")
            is_best   = (best_map.get(col) == method)
            is_second = (second_map.get(col) == method and not is_best)
            cells.append(_format_cell_latex(cell, is_best, is_second))
        lines.append(" & ".join(cells) + r" \\")

    lines.append(LATEX_FOOTER)
    outpath.write_text("\n".join(lines))
    print(f"LaTeX saved → {outpath}")


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------

def write_excel(rows: list, outpath: Path):
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("[WARN] openpyxl not installed. Install with: pip install openpyxl")
        print("       Skipping .xlsx generation.")
        return

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table 2 Extended"

    # Header row
    header = ["Method"] + [c for c in ALL_COLS[1:]]
    ws.append(header)

    # Style header
    header_fill = PatternFill("solid", fgColor="1F3864")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    for col_idx, h in enumerate(header, 1):
        cell = ws.cell(1, col_idx)
        cell.value = COL_DISPLAY.get(h, h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")

    # Find best values per column for highlighting
    best_map: dict = {}
    for col in ALL_COLS[1:]:
        b, _ = _find_best(rows, col, lower_better=(col in LOWER_BETTER))
        best_map[col] = b

    best_fill   = PatternFill("solid", fgColor="E8F5E9")  # light green
    best_font   = Font(bold=True, size=10)
    normal_font = Font(size=10)
    alt_fill    = PatternFill("solid", fgColor="F5F5F5")

    for row_idx, row in enumerate(rows, 2):
        method = row["Method"]
        is_alt = row_idx % 2 == 0
        row_fill = alt_fill if is_alt else PatternFill()

        ws.cell(row_idx, 1).value = method
        ws.cell(row_idx, 1).font = Font(bold=True, size=10)

        for col_idx, col in enumerate(ALL_COLS[1:], 2):
            cell_val = row.get(col, "—")
            # Store numeric mean for sorting / formatting
            mv = _mean_val(cell_val)
            c = ws.cell(row_idx, col_idx)
            if mv is not None:
                c.value = round(mv, 4)
                c.number_format = "0.00"
            else:
                c.value = cell_val if cell_val else "—"
            c.alignment = Alignment(horizontal="center")
            if best_map.get(col) == method and mv is not None:
                c.font = best_font
                c.fill = best_fill
            else:
                c.font = normal_font
                if is_alt:
                    c.fill = alt_fill

    # Auto-width
    for col_idx in range(1, len(header) + 1):
        max_len = max(
            len(str(ws.cell(r, col_idx).value or "")) for r in range(1, ws.max_row + 1)
        )
        ws.column_dimensions[get_column_letter(col_idx)].width = max(10, min(max_len + 2, 22))

    # Freeze top row
    ws.freeze_panes = "A2"

    wb.save(outpath)
    print(f"Excel saved → {outpath}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv",    default="outputs/table2_extended/table2_extended.csv")
    ap.add_argument("--outdir", default="")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"[ERROR] CSV not found: {csv_path}")
        sys.exit(1)

    outdir = Path(args.outdir) if args.outdir else resolve_outdir()
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))

    print(f"Loaded {len(rows)} rows from {csv_path}")

    write_latex(rows, outdir / "table2_extended.tex")
    write_excel(rows, outdir / "table2_extended.xlsx")

    # Also copy CSV to outdir
    import shutil
    shutil.copy(csv_path, outdir / "table2_extended.csv")
    print(f"CSV copied → {outdir / 'table2_extended.csv'}")


if __name__ == "__main__":
    main()
