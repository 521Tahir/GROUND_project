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
- Historical benchmarks (post-hoc, A5 evidence, DEV-selected member per benchmark): o1 96.27 (V3 report: V1 rule 95.9), o2 93.14 (92.9),
  WordNet 96.03 (95.5), Open Images 96.23 (95.8; B2-32B-CoT ties with 21/21 formulas), o1-misleading 96.27 and o2-misleading 93.14 (invariant
  by construction; B1-c 66.0 / 66.8), o1-Bool 93.77 (band selected; the Gödel variant reaches 94.53, Δ −0.76 [−1.92, +0.30] — reported as an
  own-variant loss; V1's fuzzy rule was 94.33). GROUND-V5 is at or above every baseline on every historical table; the controlled
  B2-32B-CoT translator is within 0.0–1.4 points with 20–28/29 exact formulas.
- 2026-10-20 02:47Z **pre-registration locked** (`prereg/PREREGISTRATION_HASHES_V5.json`, main 78bf716, worktree 71e738d; 27 files).
  Final pre-lock decisions, all on DEV/inspected data only: calibrator A5; decision family with 5-fold cross-validated member selection and an
  exactness-preserving tie-break (hybrids first), disclosed; acquisition oracle = DEV-selected band decisions; non-inferiority margin 1 point.
  Pre-lock dry runs on the inspected V3 split (A5 evidence): PartialMix single-split DEV tied six members at 97.63 with TEST 96.26–97.54;
  cross-validation also tied them; Bool-V3 selected frank:100 → 92.46 (B2-32B-CoT controlled 88.77, Δ +3.69 [0.73, 7.45]).
  Post-lock chain (tmux v5chain) started: V5 evidence (mllm, det) → in-context PartialMix-V5 → Bool-V5 baselines → translator → direct CoT.
- 2026-10-20 04:00–05:05Z: post-lock chain. V5J4pm failed at import (my pre-lock edit of `oc_v3_partial.py` had swallowed three definitions
  with a trailing comment; fixed, logged in `prereg/DEVIATIONS_V5.md`, no output affected). The resubmission r2 started after the fix; r3 was
  submitted redundantly and killed by me after verifying its run id; the ~5 min overlap left 2,521 duplicate rows in
  `partialmix_incontext.jsonl`, all with identical values (deterministic logit scoring) — deduplicated by program (6,121 → 3,600 rows), raw file
  kept as `partialmix_incontext_raw_with_duplicates.jsonl`. Bool-V5 baselines complete (1,240 DEV / 3,200 TEST). Translator and direct CoT running.
  V5 leaf calibration (DEV-fitted A5) on the fresh TEST leaf instances: AUROC 0.9945 vs 0.9933 (V3 calibrator), FNR@0.5 0.171 vs 0.218.

## 2026-10-23 — confirmatory run and ACL revision
- Working tree had lost GROUND_V5/ (restored from git); confirmatory re-launched; first attempt did not terminate (naive Shannon expansion on T11–T12, 2^22); value-identical simplifying expansion added (DEVIATIONS_V5.md, HARNESS_CHANGELOG.md); run once in 7m50s: 9/10 pre-registered tests hold, HV5-4 fails (0.49 % differ).
- Cost run on idle GPU 5 (`run_cost_v5.sh`), imported by `v5_import_cost.py`; selective study on V5; summary.
- ACL revision deliverables under `GROUND_V5_ACL_Revision/` (audit, tests, registry, paper, reports).
