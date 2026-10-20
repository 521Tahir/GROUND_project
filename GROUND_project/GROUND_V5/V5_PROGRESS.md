# GROUND V5 — progress

Companion to `V5_PLAN.md` (phases) and `V5_DEFICITS.md` (what the V3 report lost and why). Dates UTC.

## 2026-10-20
- Read the full V3 report (59 pp.); wrote the deficit inventory. Four causes behind every GROUND-ONTO deficit on its own benchmarks: the band
  decision (discards probability; conflates perceptual and definitional UNKNOWN), prior-free acquisition, sequential deep-copied leaf queries
  (cost), and operating-point noise on first-confirmatory/historical tables. The trained GROUND MLLM (V3 App. E) is out of scope.
- Rule studies on cached V3 evidence (post-hoc): no single rule dominates; the DEV-optimal threshold lies far below 1/2 (prior shift between
  the pooled leaf base rate and the question distribution); concept-leaf false positives are positively dependent (max beats noisy-OR).
  → decision family (crisp / band / product / Gödel / Frank / two-level / hybrids) with DEV selection; module `code/ground_v5/decide.py`,
  `family.py`; 4 property tests. On V3 TEST with a DEV-refit calibrator: PartialMix 96.70 (selected hybrid_product; crisp 96.52, WMC
  96.48, V3 band 94.46); Bool-V3 91.15 (selected frank:10; WMC 91.21, V3 band 90.33).
- Acquisition study (cached V3 evidence, Bool-V3 TEST): detector-conditioned information gain 9.12 MLLM queries per question vs 10.72 (information gain,
  DEV-prevalence prior), 13.00 (proof-guided) and 15.14 (prevalence); saving vs information gain 1.59 [1.46, 1.73], p = 1e-4; every policy agrees
  with the full-evidence answer on 3196/3196 (`results/v5_acquisition_study.json`).
- Detector evidence (OWLv2-L boxes, 2×2 tiles, Grounding-DINO) for the V3 (600), V2 (600) and historical (450) images on GPUs 8–9;
  calibrator A5 fitted per set on DEV. V2 leaf-level TEST: AUROC 0.9959 (A5) vs 0.9937 (V3 calibrator); FNR at 0.5 0.171 vs 0.212.
- Fresh V5 benchmarks (PartialMix-V5, Bool-V5 with T11/T12) built on 600 never-used images; gold verified (0 mismatches). Protocol,
  rule config, confirmatory script, lock script and post-lock job chain written; lock pending the final pre-lock checks.
- Batched leaf queries: a transformers broadcasting bug for batch > 1 over a cached prefix fixed by passing explicit mRoPE position ids;
  benchmark job V5J2bench_r3 queued.
- paper_v5 skeleton builds (macro generator, checker); method, guarantees, problem, benchmarks, setup, related-work sections drafted.
