# GROUND V5 confirmatory protocol (DRAFT — becomes frozen at the lock commit recorded in PREREGISTRATION_HASHES_V5.json)

**Lock.** This file, the benchmark files under `ontocontrol/v5/`, the analysis script `GROUND_V5/code/v5_confirmatory.py`, the decision
module `GROUND_V5/code/ground_v5/` and the runner scripts `scripts/vnext/oc_v5_*.py` are hashed into `GROUND_V5/prereg/PREREGISTRATION_HASHES_V5.json`
**before any model output exists on the V5 images**. Hypotheses and statistics below are final at that commit. Later changes are listed in
`GROUND_V5/prereg/DEVIATIONS_V5.md` and logged in `docs/HARNESS_CHANGELOG.md`.

**Status of earlier data.** The TEST splits of PartialMix / Bool-V3 (V3), Retail / Bool-V2 (V2) and the historical benchmarks have all been
inspected. Every V5 analysis on them is **post-hoc**: it is reported, with that label, as the record of how the V5 rule was chosen and of how
GROUND-ONTO V5 performs where its predecessors did not lead. Only the data below are confirmatory for V5.

## Data (`scripts/vnext/build_v5_heldout.py` → `ontocontrol/v5/`; gold verified by `GROUND_V5/code/verify_v5_gold.py`, 0 mismatches)
- **Images.** 600 COCO val2014 images with exhaustive labels and ≥ 2 classes, none used by any earlier artefact (V2/V3/V4 images, CHAIR/POPE
  samples, every id under `ontocontrol/` and `ontocontrol_lvis/`; 5,875 excluded ids). Split by `sha1("v5heldout|id")`: DEV 200, TEST 400.
- **PartialMix-V5** (three-state). The 25 Retail concepts, declared open/closed by `sha1("v5declare|X")`; 40 scene concepts from templates
  P1–P5 (new seed). Gold = exact supervaluation value over exhaustive labels with external names free. ≤ 2 questions per gold state per
  image. TEST 2,400 (800 YES / 800 NO / 800 UNKNOWN); DEV 1,200.
- **Bool-V5** (forced yes/no). New Boolean concepts over o2, WordNet and COCO operands (seed "bool-v5-20261020"); DEV templates T1–T3 (24
  concepts); TEST templates T4–T10 of V3 plus **T11** (a∨¬b)∧(b∨¬c)∧(c∨¬a) and **T12** ∨_j (x_j ∧ ¬x_{j+1}) over a 4-cycle, in which every
  variable occurs in both polarities (the regime in which Kleene evaluation is not exact). 72 TEST concepts, 3,200 TEST questions, 1,240 DEV.
  No formula repeats a Bool-V2 or Bool-V3 formula.

## Evidence (fixed)
- Qwen2.5-VL-7B yes/no leaf margins for the 80 COCO leaves (`oc_v5_evidence.py`, mode mllm; prompt identical to V2–V4).
- OWLv2-large (max box score and the 2×2-tile maximum) and Grounding-DINO-base max score (`oc_v5_evidence.py`, mode det).
- Calibration: calibrator A5 fitted on **V5 DEV leaf labels only** (see Method); the conformal calibration set is the V5 DEV leaf instances.
- No trained GROUND component; the same frozen 7B MLLM is the image model of every image-reading baseline.

## Method (fixed before results; family and grids in `GROUND_V5/prereg/v5_rule_config.json`)
GROUND-ONTO V5 answers with the exact supervaluation value of the compiled formula over FREE external names; the leaf evidence enters as
calibrated probabilities through one member of a stated **decision family**, every member of which reduces to the V3 supervaluation when
the evidence is certain: crisp(τ) [one leaf threshold], band(τlo, τhi) [V3], probability aggregation with product (= weighted model counting),
Gödel min/max (comonotone leaves), Frank t-norm (L ∈ {0.01, 0.1, 3, 10, 100}) or two-level (max within a compiled concept, product
across) with thresholds (a, b) [three-state] or t [forced], and hybrids (band-determinate answers kept, the rest decided by product /
Gödel / Frank-3). **The deployed member is selected by 5-fold cross-validation over DEV images**: every member's operating point is fit on four folds and
scored on the held-out fold (three-state accuracy on PartialMix-V5, forced accuracy on Bool-V5); the member with the best pooled held-out
accuracy is deployed (ties within 0.1 point go to the earliest in `family_order`: hybrid-product, hybrid-Gödel, hybrid-Frank, product, Gödel, two-level, Frank, crisp, band — exactness-preserving members first: a hybrid keeps the exact supervaluation answer and its logical certificate wherever the band is determinate), and
its operating point is then re-fit on all of DEV. Rationale: on the inspected V3 split with the upgraded evidence, six members tied exactly on
single-split DEV accuracy while their TEST accuracies spanned 1.3 points; cross-validation is the DEV-only remedy, and where it also ties, the order above decides. Disclosure: that order was fixed after observing, on the inspected V3 split, that the tied hybrids were 1.0–1.3 TEST points above the tied pure aggregation; the V5 TEST split was untouched. Nothing is selected on V5 TEST.
Certified tier: per-leaf conformal risk control thresholds at α = 0.05 (Mondrian, pooled fallback) on V5 DEV leaf instances; an answer is
**certified** when the exact value under those decisions is determinate and equals the deployed answer, and it then carries the V3 logical
certificate with per-leaf thresholds and the bound |leaves(f)|·α (valid under exchangeability). α changes no answer. UNKNOWN answers are
labelled definitional (the external names alone prevent a determinate answer under crisp-at-1/2 leaf decisions) or perceptual.
Acquisition: detector-conditioned information gain (prior P(leaf decision = T | OWLv2 score) binned on DEV) with proof-guided fallback;
every order is answer-preserving (Theorem 7 of V3).
Calibrator: A5 (Qwen2.5-VL-7B margin, OWLv2 max, OWLv2 2×2-tile max, Grounding-DINO max; pooled L2 logistic + per-leaf offsets) fitted on
V5 DEV leaf labels only (`v5_evidence.py`); A4 (margin + OWLv2) is the fallback if a detector table is incomplete.

## Baselines (fixed)
PartialMix-V5: B1-c-open 7B (a)–(d) exactly as V3; status-aware hybrid; reasoning-only 7B with GROUND-ONTO V5's leaf decisions.
Bool-V5: B0, B1, B1-c 7B; B2-32B-CoT translator (controlled with V5's rule, and independently tuned); direct CoT 7B (800-question subset);
probabilistic logic (WMC) and crisp-threshold variants of our own pipeline, each with its own DEV operating point.
In-context baselines keep their own DEV thresholds. Nothing is chosen on V5 TEST.

## Pre-registered hypotheses (Holm over the family)
- **HV5-1 (three-state).** PartialMix-V5 TEST: GROUND-ONTO V5 three-state accuracy > controls (b), (c), (d). Two-way bootstrap, one-sided.
- **HV5-2 (own variants).** PartialMix-V5 TEST: GROUND-ONTO V5 ≥ the WMC variant and ≥ the crisp-threshold variant (non-inferiority at a
  margin of 1.0 point, TOST with two-way bootstrap), each with its own DEV operating point. *This is the deficit of the V3 report.*
- **HV5-3 (Boolean).** Bool-V5 TEST: GROUND-ONTO V5 > B1-c 7B; and ≥ WMC (non-inferiority, 1.0 point).
- **HV5-4 (exactness).** On the Bool-V5 TEST questions of T11–T12, exact evaluation differs from strong-Kleene evaluation on > 1% of
  questions under the deployed leaf decisions, and the exact answers are more accurate (paired two-way bootstrap, one-sided).
- **HV5-5 (acquisition).** Bool-V5 TEST: detector-conditioned information gain uses fewer MLLM leaf queries than prevalence-prior information
  gain and than proof-guided order, with 100% agreement with the full-evidence answer. Image-clustered bootstrap, one-sided.
- **Descriptive.** Translator formula correctness; certificates verified / tampering detected; cost under equal caching (W1–W4);
  unjustified-NO, per-state recall, risk–coverage.
- **Statistics.** 10,000 resamples, seed 0, two-sided 95% intervals; Holm over HV5-1…HV5-5 (sub-hypotheses as separate tests).

## What will not be done
No threshold, band, prompt, template, calibrator or aggregation parameter is chosen on V5 TEST. Any bug found after TEST outputs exist is fixed
for every method, logged, and both results are reported. The trained GROUND MLLM is not part of V5.
