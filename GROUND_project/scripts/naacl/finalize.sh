#!/usr/bin/env bash
# Regenerate every derived artefact of the revision run from the results JSON, in dependency order.
set -u
export RUN_ROOT=${RUN_ROOT:-/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821}
CODE=$RUN_ROOT/code/GROUND_project; cd $CODE; source scripts/env.sh; export GROUND_ROOT=$CODE
python scripts/naacl/t07_activated.py > /dev/null && echo "table7 ok"
python scripts/naacl/t05_tradeoff_table.py > /dev/null && echo "tableE5 ok"
python scripts/naacl/render_revision_tables.py > /dev/null && echo "tables 2/3/5/8/9/10/12 ok"
python scripts/naacl/t13_paired.py > /dev/null && echo "table13 ok"
python scripts/table14_report.py > $RUN_ROOT/tables/table14/table14.txt && echo "table14 ok"
python scripts/naacl/t_runtime.py > /dev/null && echo "runtime ok"
python scripts/naacl/e2_table.py > /dev/null && echo "E2 ok"
python scripts/naacl/e6_table.py > /dev/null && echo "E6 ok"
python scripts/naacl/e3_collect.py > /dev/null && echo "E3 ok"
python scripts/naacl/e3b_compare.py > /dev/null && echo "E3b ok"
python scripts/naacl/e9_table.py > /dev/null && echo "E9 ok"
python scripts/naacl/e4_table.py > /dev/null && echo "E4 ok"
python scripts/naacl/t04_medical.py > /dev/null && echo "T04 ok"
python scripts/naacl/fw_table.py > /dev/null && echo "FW ok"
python scripts/naacl/evidence_map.py > /dev/null && echo "evidence map ok"
( cd scripts/naacl/figures && FIG_OUT=$RUN_ROOT/figures python -c "import sys; sys.path.insert(0,'.'); import fig_results as F; [getattr(F,f)() for f in ('fig_runtime','fig_scaling','fig_coverage','fig_geometry','fig_forest','fig_sweeps')]" > /dev/null && FIG_OUT=$RUN_ROOT/figures python fig1_overview.py > /dev/null && FIG_OUT=$RUN_ROOT/figures python fig3_scrd_support.py > /dev/null && FIG_OUT=$RUN_ROOT/figures python fig_e3.py > /dev/null && FIG_OUT=$RUN_ROOT/figures python fig2b_abstention.py > /dev/null ) && echo "figures ok"
python scripts/naacl/master_results.py && python scripts/naacl/make_release.py && python scripts/verify_results.py 2>&1 | tail -1
