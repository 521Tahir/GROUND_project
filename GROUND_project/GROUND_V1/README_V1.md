# GROUND V1 workspace

This workspace is separate from the original manuscript and experiment artefacts. Nothing there is modified, except that the B2 compiler outputs were re-parsed and their originals preserved (see CHANGELOG_V1.md).

## Layout
- `paper/` — the V1 LaTeX (`main.tex`, `sections/01–15`, no appendix), `tables/` (generated), `figures/` (generated), `FINAL_GROUND_V1.pdf`.
- `methodology/` — METHODOLOGY_V1, FORMAL_DEFINITIONS, THEORETICAL_RESULTS, NOVELTY_COMPARISON, ALGORITHM_SPECIFICATION.
- `code/` — every V1 analysis script (CPU), plus the paper build.
- `experiments/` — `experiment_registry.csv` and `run_manifest.yaml` (generated from queue records), and `predictions/` (per-question predictions of the aggregation study).
- `results/TABLE_DATA/*.json` — the only source of every number in the paper. `results/FIGURE_DATA/` holds figure inputs.
- `analysis/` — task board, provenance, leakage, fairness, reproducibility, and W1–W10 resolution.
- `reviews/V1_NAACL_REVIEW.md` — the independent review.

## Raw inputs (not duplicated)
- Benchmarks, leaf evidence, baseline margins and compiler outputs: `/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/`.
- GPU code (vNext worktree, branch `vnext`): `/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project/scripts/vnext/`.
- Queue (GPUs 8, 9): `/ceph_data/tahirahmad/GROUND_v2/queue_vn89`. Logs: `/ceph_data/tahirahmad/GROUND_v2/logs/`.

## Regenerate everything (CPU only, from saved outputs)
```bash
cd /home/tahirahmad/GROUND_project/GROUND_V1
python code/v1_aggregation.py            # A0–A5, adaptive verification, FP dependence, calibration
python code/v1_paired_vs_compiler.py     # W7 paired analysis vs B2-32B-CoT
python code/v1_main_results.py           # main table, all benchmarks
python code/v1_seeds_and_oi.py           # 5-checkpoint spread (part 1)
python code/v1_name_intervention.py      # W1 neutral / misleading renaming
python code/v1_style_robustness.py       # W10 rule wording
python code/v1_compute_matched.py        # W4 direct CoT / VL-32B (needs those runs)
python code/v1_difficult_cases.py        # W6 boundary tests
python code/v1_cost_model.py             # W5
python code/v1_leakage_sensitivity.py    # W9
python code/v1_build_registry.py         # experiment registry + manifest
bash   code/v1_build_paper.sh            # tables, figures, macros, PDF
```
GPU runs are submitted with `scripts/vnext/submit89.sh <exp> 0 P1 "<env>" "<python cmd>"` in the vNext code tree. The exact commands are in `experiments/experiment_registry.csv`.
