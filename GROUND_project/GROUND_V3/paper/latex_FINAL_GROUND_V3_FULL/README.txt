Self-contained LaTeX source of FINAL_GROUND_V3_FULL.pdf (GROUND V3 full technical report, 59 pages).
All \input files (sections, imported sections, tables, number macros) are inlined into main.tex; figures are in figures/.
Compile:  pdflatex main && bibtex main && pdflatex main && pdflatex main   (or tectonic main.tex; or upload the zip to Overleaf)
Verified: compiles and reproduces the original PDF text page-for-page (59/59 pages identical).
The numbers in this file are frozen copies of the generated macros; regenerate from GROUND_V3/paper/full/build_full.sh if results change.
