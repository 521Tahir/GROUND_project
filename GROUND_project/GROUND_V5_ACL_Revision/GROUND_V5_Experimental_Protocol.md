# GROUND-ONTO — Experimental protocol (benchmarks, models, compute, statistics, reproduction)

This document consolidates the frozen protocols of the two confirmatory stages reported in the revised manuscript and the status of every
other result. It is written from the committed protocol files; nothing here is a result. Numbers of questions, images and concepts are
benchmark-construction constants recorded in the locked protocol files.

Sources: `GROUND_V3/experiments/manifests/V3_CONFIRMATORY_PROTOCOL.md` (Stage A, lock commit 9fba6f8), `GROUND_V3/V3_EXECUTION_RUNBOOK.md`,
`GROUND_V5/prereg/V5_CONFIRMATORY_PROTOCOL.md` (Stage B, lock 2026-10-20T02:47:28Z, `GROUND_V5/prereg/PREREGISTRATION_HASHES_V5.json`,
27 hashed files), `GROUND_V5/prereg/DEVIATIONS_V5.md`.

## 1. Evidence status of every data generation

| Generation | Images | Benchmarks | Status for the revised manuscript |
|---|---|---|---|
| Historical | 450 COCO train2014 (fixed DEV/TEST) | o1, o2, WordNet, Open Images, misleading renamings, o1-Bool, LVIS | inspected during V1; **historical diagnostics** (appendix) |
| First confirmatory | 600 fresh val2014 (200 DEV / 400 TEST) | Retail (closed, open), Bool-V2 | pre-registered for V2, inspected since; **prior evidence** (appendix) |
| Second confirmatory (Stage A) | 600 further val2014 (200/400), disjoint from all earlier artefacts | PartialMix (three-state), Bool-V3 (forced) | pre-registered for the V3 configuration; **confirmatory for the V3 configuration**; post-hoc for the V5 configuration |
| Third confirmatory (Stage B) | 600 further val2014 (200/400), disjoint from every earlier id (5,875 excluded ids) | PartialMix-V5 (three-state), Bool-V5 (forced; templates T4–T12) | pre-registered for the V5 configuration; **confirmatory for the V5 configuration** |
| Real ontology change | Retail images | 11 Google Product Taxonomy releases 2011–2021 | post-hoc replay |

Gold labels of every three-state and forced benchmark are the exact supervaluation value of the compiled formula over the exhaustive COCO
labels with external names free; they were recomputed by an independent program (`GROUND_V5/code/verify_v5_gold.py` for Stage B;
`ontocontrol/v3/REPORT.json` for Stage A) with zero mismatches, and no model output was ever used to define gold.

## 2. Stage A protocol (V3 configuration; frozen 2026-10-14)
* Evidence: Qwen2.5-VL-7B-Instruct (bf16) yes/no first-token margins for all 80 COCO leaves; OWLv2 (`google/owlv2-base-patch16-ensemble`) max
  box score; calibrator A4-plain fitted on the historical DEV leaf labels and transferred unchanged.
* Decision: exact supervaluation (two SAT calls, CaDiCaL via PySAT); band (τ_lo, τ_hi) selected on Stage-A DEV from the V2 grid (25 quantiles
  0.80–0.99 for τ_lo; τ_hi ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1−τ_lo}); forced benchmarks select the U-policy on DEV.
* Controls: PartialMix (a)–(d) in-context controls (forced; NO→UNKNOWN; three-way prompt; confidence abstention at matched coverage);
  Bool-V3 B0, B1, B1-c (7B), B2-32B-CoT translator (Qwen2.5-32B-Instruct NF4, 2,400 tokens) controlled and independently tuned, direct CoT 7B
  on a fixed 800-question subset (1,024 tokens); acquisition orders exhaustive / prevalence / random / proof-guided.
* Hypotheses (Holm over HV3-1…HV3-5): HV3-1 proof-guided < prevalence queries with 100 % answer agreement; HV3-2a/b/c three-state accuracy >
  controls (b), (c), (d); HV3-3 Bool-V3 accuracy > B1-c. Recorded outcomes: all hold after Holm (`GROUND_V3/results/TABLE_DATA/v3_heldout.json`,
  registry `GROUND_V3/V3_RESULTS_REGISTRY.csv`). Translator and direct-CoT comparisons are descriptive.
* Post-hoc analyses of Stage A (labelled †): WMC, crisp/unrestricted band, hybrid, reasoning-only 7B/32B(/CoT), VL-32B, misleading names,
  information-gain acquisition, equal-caching cost (`v3_posthoc*.py`, `v3_compiler_matched.py`, `oc_v3_cost_fair.py`).

## 3. Stage B protocol (V5 configuration; locked 2026-10-20T02:47:28Z, before any model output on the Stage-B images)
* Evidence: the same frozen 7B MLLM margins; OWLv2-large (image and 2×2 tiles) and Grounding-DINO-base max scores; calibrator A5
  (pooled L2 logistic + per-leaf offsets) fitted on Stage-B DEV leaf labels only (`GROUND_V5/code/v5_evidence.py`); A4 fallback.
* Decision family (`GROUND_V5/prereg/v5_rule_config.json`): crisp, band, product (= WMC), Gödel, Frank (L ∈ {0.01, 0.1, 3, 10, 100}),
  two-level, hybrids; three-state thresholds (a, b) or forced threshold t on fixed grids; member chosen by 5-fold cross-validation over DEV
  images (pooled held-out accuracy; ties within 0.1 point broken by the fixed order hybrid-product, hybrid-Gödel, hybrid-Frank, product,
  Gödel, two-level, Frank, crisp, band — disclosed as fixed after inspecting the Stage-A split). Operating point re-fit on all DEV.
* Certified tier: per-leaf conformal risk control at α = 0.05 on Stage-B DEV leaf instances; certified = exact value under conformal
  decisions determinate and equal to the deployed answer; bound |leaves(f)|·α under exchangeability; UNKNOWN labelled definitional/perceptual.
* Acquisition: detector-conditioned expected information gain (prior binned on DEV) with proof-guided fallback; compared with prevalence,
  random, proof-guided, prevalence-prior information gain; all answer-preserving.
* Baselines: PartialMix-V5 controls (a)–(d), status-aware hybrid, reasoning-only 7B; Bool-V5 B0/B1/B1-c, B2-32B-CoT (controlled and
  independent), direct CoT 7B (800-question subset), own WMC and crisp variants with their own DEV operating points.
* Hypotheses (Holm over the family, sub-hypotheses as separate tests): HV5-1 (a,b,c) three-state accuracy > controls (b), (c), (d);
  HV5-2 (a,b) non-inferiority (margin 1.0 point, TOST, two-way bootstrap) to the WMC and crisp variants; HV5-3 (a) > B1-c, (b) non-inferior
  to WMC on Bool-V5; HV5-4 exact vs strong-Kleene on T11–T12 differ on > 1 % of questions with exact more accurate; HV5-5 detector-conditioned
  information gain uses fewer MLLM queries than prevalence-prior information gain and than proof-guided order, with 100 % agreement.
* Analysis run exactly once by `GROUND_V5/code/run_confirmatory.sh` (refuses to run twice; archives stdout and the result's sha256 under
  `GROUND_V5/results/stdout/`). Deviations after the lock: one (`DEVIATIONS_V5.md`): an import error in `oc_v3_partial.py` introduced by a
  pre-lock edit was fixed before any output existed; prompts, scoring and outputs unchanged.

## 4. Models and software
Qwen2.5-VL-7B-Instruct (bf16, frozen; every image-reading method), Qwen2.5-32B-Instruct and Qwen2.5-VL-32B-Instruct (4-bit NF4, bitsandbytes),
OWLv2 (base-patch16-ensemble for Stage A; large for the Stage-B evidence layer), Grounding-DINO-base (Stage B). Greedy decoding everywhere.
Python 3.13.7 (miniconda), PyTorch 2.9.1+cu128, transformers 4.57.3, python-sat 1.9.dev15 (CaDiCaL), z3-solver 5.1.0, numpy 1.26.4,
tectonic for LaTeX. HF cache `/ceph_data/tahirahmad/GROUND_v2/data/hf/hub`; COCO 2014 under `/ceph_data/tahirahmad/GROUND_v2/data/coco/`.

## 5. Compute and allocation
RTX A6000 48 GB cards; physical GPUs 5–9 are available to the project; Stage A and the Stage-B data collection ran through the queue on GPUs 8–9
(one job per card; shared host, other users' jobs on other cards), every job recording command, environment, timestamps and log
(`/ceph_data/tahirahmad/GROUND_v2/queue_vn89/done/<RUN_ID>.json`, `/ceph_data/tahirahmad/GROUND_v2/logs/<RUN_ID>.log`). Cost measurements
run on one otherwise idle card with both pipelines in the same process, interleaved per image, GPU-synchronised wall clock, model loading excluded;
median and p95 over 20 images per workload. The Stage-B cost run is launched by `GROUND_V5/code/run_cost_v5.sh <gpu>` (refuses a busy card).

## 6. Statistics
Paired bootstrap resampling images and concepts jointly (two-way) for accuracy differences; image-clustered bootstrap for acquisition
savings; 10,000 resamples, `numpy.random.default_rng(0)`; two-sided 95 % percentile intervals; one-sided p with floor 10⁻⁴; Holm correction over
each pre-registered family; non-inferiority by TOST at a margin fixed in the protocol. Inference is deterministic, so intervals reflect
sampling over images and concepts, not training seeds. Equivalence is never inferred from a non-significant superiority test.

## 7. Reproduction (cached outputs; CPU)
```
cd /home/tahirahmad/GROUND_project
python3 -m pytest -q GROUND_V3/code/tests                      # 37 frozen property tests
python3 -m pytest -q GROUND_V5/tests GROUND_V5_ACL_Revision/tests  # decision family + stress suite + certificate audit
python3 GROUND_V3/code/verify_v3_numbers.py                     # every V3 macro/table regenerates byte-identically from the JSON
python3 GROUND_V5/code/v5_check_inputs.py                       # Stage-B inputs complete
# Stage-B analysis is run once: bash GROUND_V5/code/run_confirmatory.sh  (refuses if the result exists)
bash GROUND_V5_ACL_Revision/paper/build.sh --strict             # regenerate macros/tables, compile, checker must PASS
```
GPU re-collection of evidence and baselines is documented command-by-command in `GROUND_V3/V3_EXECUTION_RUNBOOK.md` (Stage A) and in
`GROUND_V5/V5_PLAN.md` / queue manifests `V5J*` (Stage B).
