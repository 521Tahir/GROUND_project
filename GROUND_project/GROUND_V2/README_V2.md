# GROUND V2 — workspace

GROUND V2 is the research revision that answers the V2 reviewer file (`Reviewer-Suggestion V2.txt`, issues M1–M11). V1 is preserved unchanged in `../GROUND_V1/`.

## Where things are (actual paths)

| What | Path |
|---|---|
| Reference implementation (compiler, semantics, certificates) | `code/ground_onto/` |
| Property tests (15) | `code/tests/test_ground_onto_v2.py` |
| Every analysis that produces a number (one JSON each) | `code/evaluation/v2_*.py` → `results/TABLE_DATA/*.json` |
| Results documents (generated from JSON, never hand-edited) | `results/*.md`, `results/MASTER_RESULTS_V2.csv`, by `code/evaluation/v2_render_docs.py` |
| Paper tables and number macros (generated) | `paper/tables/v2/*.tex`, `paper/v2_numbers.tex`, by `code/evaluation/v2_build_numbers.py`; historical tables `paper/tables/v1/` and `paper/v1_numbers.tex`, by `code/evaluation/v2_build_v1_tables.py` |
| Figures (generated) | `paper/figures/v2/`, by `code/evaluation/v2_make_figures.py` |
| Full-length paper | `paper/main.tex` → `paper/FINAL_GROUND_V2.pdf` |
| NAACL submission build | `paper/naacl/` → `paper/FINAL_GROUND_V2_NAACL_SUBMISSION.pdf` |
| Methodology | `methodology/` |
| Audits and tracker | `analysis/` |
| Frozen confirmatory protocol and errata | `experiments/manifests/CONFIRMATORY_PROTOCOL.md` |
| Reviews | `reviews/` |
| Data builders and GPU jobs | `../experiments/ground_vnext_20261010T021748Z/code/GROUND_project/scripts/vnext/` (git worktree, branch of this repository) |
| Data, cached evidence, stored model outputs | `../experiments/ground_vnext_20261010T021748Z/ontocontrol/` (historical) and `.../ontocontrol/v2/` (fresh) |
| GPU queue (GPUs 8 and 9 only) | `/ceph_data/tahirahmad/GROUND_v2/queue_vn89/`, logs in `/ceph_data/tahirahmad/GROUND_v2/logs/` |
| Anonymized artifact | `/ceph_data/tahirahmad/GROUND_v2/artifact/ground_v2_artifact.tar.gz` (built by `code/build_artifact.py`; build report next to it) |

Large inputs are referenced, not copied:
- COCO 2014 images and annotations, and the LVIS annotations, under `/ceph_data/tahirahmad/GROUND_v2/data/`;
- model weights, in the HF cache;
- the trained GROUND checkpoints, under `$GROUND_CKPT`.

`experiments/checkpoints/` is intentionally empty, because V2 trains no model.

## Regenerating everything (CPU, from stored evidence and outputs)

```
cd GROUND_V2
python -m pytest -q code/tests
python code/evaluation/v2_gold_check.py
python code/evaluation/v2_leakage.py
python code/evaluation/v2_m3_semantics.py
python code/evaluation/v2_m7_calibration.py
python code/evaluation/v2_ablation.py
python code/evaluation/v2_m4_directcot.py
python code/evaluation/v2_rerun_v1_with_retries.py
python code/evaluation/v2_chils.py
python code/evaluation/v2_heldout.py
python code/evaluation/v2_edits.py
python code/evaluation/v2_certificates.py
python code/evaluation/v2_render_docs.py
python code/evaluation/v2_build_v1_tables.py
python code/evaluation/v2_build_numbers.py
python code/evaluation/v2_make_figures.py
python code/verify_v2_numbers.py
cd paper && tectonic -X compile main.tex
```

The GPU jobs that produced the stored evidence and outputs are listed in `CHANGELOG_V2.md`. Each was submitted with `scripts/vnext/submit89.sh` and has a queue manifest and a log.

## Rules followed

- Every number comes from a JSON written by a program.
- No threshold, band, calibrator, prompt or template is selected on TEST.
- Historical TESTs are labelled historical.
- Every harness change is logged in `HARNESS_CHANGELOG.md` and applied to all methods.
