#!/usr/bin/env bash
# Regenerate every publication figure (reports/figures/paper/*.{pdf,png}) from the results JSON. CPU only.
# Capture-dependent figures are skipped with a note if their run has not landed.
set -u; cd "$(dirname "$0")/../.."; source scripts/env.sh
PY=${PY:-/home/tahirahmad/miniconda3/bin/python}
for s in fig_results fig_geometry_viz fig_latent fig_poes fig_qualitative fig_components fig_confusion fig_attention fig_scrd; do
  echo "== $s"; $PY scripts/figures/$s.py 2>&1 | grep -v "Warning\|warn\|cached version\|Found the latest" | tail -4 || echo "   skipped ($s): inputs not available yet"
done
$PY scripts/analysis/e53_complexity_table.py > /dev/null && echo "== reports/complexity_table.md"
ls -1 reports/figures/paper/*.pdf | wc -l | xargs -I{} echo "{} PDF figures in reports/figures/paper"
