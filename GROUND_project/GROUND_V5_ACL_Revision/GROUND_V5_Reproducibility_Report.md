# GROUND-ONTO — Reproducibility report

## 1. Artifact layout (this repository, branch `ground-v2`)
| Component | Location |
|---|---|
| Frozen interface code (compiler, exact evaluator, certificates, Z3 verifier) | `GROUND_V3/code/ground_onto/` |
| Decision family, certified tier, acquisition, evidence calibration | `GROUND_V5/code/ground_v5/`, `GROUND_V5/code/v5_evidence.py`, `GROUND_V5/code/v5_confirmatory.py` |
| GPU runner scripts (evidence, baselines, translators, cost) | worktree `experiments/ground_vnext_20261010T021748Z/code/GROUND_project/scripts/vnext/` (`oc_v5_evidence.py`, `oc_v3_partial.py`, `oc_bool_gpu.py`, `oc_llm_compile.py`, `oc_direct_cot.py`, `oc_v5_cost.py`, `oc_v5_batchbench.py`) |
| Benchmark files (questions, ontologies, splits, gold reports) | `experiments/ground_vnext_20261010T021748Z/ontocontrol/{,v2,v3,v5}/` |
| Pre-registration locks | `GROUND_V3/experiments/manifests/V3_CONFIRMATORY_PROTOCOL.md` (commit 9fba6f8); `GROUND_V5/prereg/PREREGISTRATION_HASHES_V5.json` + `V5_CONFIRMATORY_PROTOCOL.md` + `DEVIATIONS_V5.md` (lock 2026-10-20T02:47:28Z; marker `ontocontrol/v5/LOCKED`) |
| Result JSON (append-only, program-written) | `GROUND_V3/results/TABLE_DATA/*.json`, `GROUND_V5/results/*.json` (+ `stdout/` archive and sha256 of the confirmatory file) |
| Macro/table generators | `GROUND_V3/code/evaluation/v3_build_numbers.py`, `GROUND_V5/evaluation/v5_tables.py` (also writes `generated/macro_sources.csv`) |
| Checkers | `GROUND_V3/code/verify_v3_numbers.py`, `GROUND_V5/evaluation/v5_check_paper.py` |
| Tests | `GROUND_V3/code/tests` (37), `GROUND_V5/tests` (4), `GROUND_V5_ACL_Revision/tests` (125 + 7 xfail) |
| Registry | `GROUND_V5_ACL_Revision/registry/results_registry.csv` (`build_registry.py`) |
| Manuscript | conference version `GROUND_V5_ACL_Revision/paper_short/` (8-page body) → `GROUND_V5_ACL_Revised.tex/.pdf`; long technical report `GROUND_V5_ACL_Revision/paper/` → `GROUND_V5_ACL_Revised_FULL.tex/.pdf`; both flattened by `paper/flatten.py` |
| Run records | queue manifests `/ceph_data/tahirahmad/GROUND_v2/queue_vn89/done/<RUN_ID>.json` (command, env, timestamps), logs `/ceph_data/tahirahmad/GROUND_v2/logs/<RUN_ID>.log`, V5 chain log `/ceph_data/tahirahmad/GROUND_v2/logs/v5/chain.log` |

## 2. Environment
Python 3.13.7 (miniconda), PyTorch 2.9.1+cu128, transformers 4.57.3, python-sat 1.9.dev15 (CaDiCaL), z3-solver 5.1.0, numpy 1.26.4,
pymupdf; tectonic (`/ceph_data/tahirahmad/GROUND_v2/envs/tex/bin`). NVIDIA driver 535.216.01, RTX A6000 48 GB. Per-job package versions are in
the queue manifests. Model checkpoints (HF cache `/ceph_data/tahirahmad/GROUND_v2/data/hf/hub`): `Qwen/Qwen2.5-VL-7B-Instruct` (bf16),
`Qwen/Qwen2.5-32B-Instruct` and `Qwen/Qwen2.5-VL-32B-Instruct` (4-bit NF4), `google/owlv2-base-patch16-ensemble` (Stage A),
`google/owlv2-large-patch14-ensemble` and `IDEA-Research/grounding-dino-base` (Stage B evidence layer). Data: COCO 2014 images and
annotations (not redistributed; `val2014.zip`, `annotations_trainval2014.zip`), Google Product Taxonomy releases (public files, 11 versions),
WordNet, Open Images hierarchy.

## 3. Determinism and seeds
Greedy decoding everywhere; fixed hash/seed strings for splits and benchmark construction (`sha1("v3heldout|id")`, `sha1("v5heldout|id")`,
`"bool-v5-20261020"`, …, recorded in the protocol files); bootstraps `numpy.random.default_rng(0)`, 10,000 resamples; cross-validation folds
by a fixed hash of the image id (`GROUND_V5/code/ground_v5/family.py`). Every GPU script appends one JSON line per item and resumes.

## 4. Reproduce the reported numbers from cached outputs (CPU, ~1 h)
```
cd /home/tahirahmad/GROUND_project
python3 -m pytest -q GROUND_V3/code/tests                                  # 37 passed
python3 -m pytest -q GROUND_V5/tests GROUND_V5_ACL_Revision/tests          # 129 passed, 7 xfailed
python3 GROUND_V3/code/verify_v3_numbers.py                                # 0 failures (byte-identical macros/tables)
python3 GROUND_V5/code/v5_check_inputs.py                                  # ALL INPUTS COMPLETE
python3 GROUND_V5/code/v5_evidence.py v5          # calibrators (DEV-fitted) -> ontocontrol/v5/calib, GROUND_V5/results/v5_evidence_v5.json
# confirmatory analysis is run ONCE (refuses if the result exists):
bash GROUND_V5/code/run_confirmatory.sh                                    # -> GROUND_V5/results/v5_confirmatory.json (+ stdout, sha256)
python3 GROUND_V5/code/v5_summary.py                                       # -> GROUND_V5/results/summary_numbers_v5.md
python3 GROUND_V5/code/v5_split_certified.py; python3 GROUND_V5/code/v5_learned_rule.py v5; python3 GROUND_V5/code/v5_learned_rule.py v3; python3 GROUND_V5/code/v5_transfer.py   # post-review exploratory analyses (T15-T17)
bash GROUND_V5_ACL_Revision/paper/build.sh --strict                        # regenerate macros/tables, compile, checker PASS
python3 GROUND_V5_ACL_Revision/registry/build_registry.py                  # results registry
```
Stage-A post-hoc files regenerate with `python3 GROUND_V3/code/evaluation/<script>.py` (order in `GROUND_V3/V3_REPRODUCIBILITY_CHECKLIST.md`);
the V5 post-hoc files with `python3 GROUND_V5/code/v5_confirmatory.py` under `OC_V5_SET=v3`-style overrides documented in `GROUND_V5/V5_PLAN.md`
and `python3 GROUND_V5/code/v5_posthoc_prior.py {hist,v2} A5`.

## 5. Re-collect GPU outputs (optional; one A6000 each)
Stage A: `GROUND_V3/V3_EXECUTION_RUNBOOK.md` (run IDs V3L, V3W, V3P, V3Bb, V3Tb, V3Db, V3COSTc, …, with exact env/command).
Stage B: queue manifests `V5J3ev_mllm`, `V5J3ev_det`, `V5J5bool`, `V5J4pm_r2`, `V5J6comp`, `V5J7direct` (commands in `/ceph_data/tahirahmad/GROUND_v2/queue_vn89/done/`);
cost: `bash GROUND_V5/code/run_cost_v5.sh <gpu>` (reads the deployed operating point from the confirmatory result; refuses a busy card).

## 6. Provenance of every manuscript number
Every numeral in a result section is a macro: Stage A from `GROUND_V3/paper/v3_numbers.tex` and the `GROUND_V3/paper/tables/*.tex`
files (generated by `v3_build_numbers.py`, verified by `verify_v3_numbers.py`); earlier generations from `GROUND_V2/paper/*numbers.tex`
and `GROUND_V2/paper/tables/**`; Stage B from `generated/macros.tex` (`v5_tables.py`), with `generated/macro_sources.csv` mapping each
macro to its result file and JSON path. The build fails on any TBD, typed numeral, undefined reference or overfull box.

## 7. Remaining limitations of reproduction
* COCO images and the pretrained checkpoints must be obtained from their original sources (licences); manifests and ids are provided.
* Absolute latencies depend on the card and on host contention; the equal-caching protocol (same process, interleaved per image) makes the
  comparison, not the absolute numbers, reproducible.
* 4-bit NF4 quantised 32B runs depend on the bitsandbytes build; greedy decoding is deterministic given identical kernels.
* Anonymous public release of the artifact requires the authors' account; the paper leaves the URL to be inserted.
* The queue daemon used for Stage A/B data collection is a project script (`scripts/gpu_queue.py`); the direct launcher reproduces its environment.
