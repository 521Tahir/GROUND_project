# GROUND V3 confirmatory protocol (frozen before any model output on the V3 images exists)

**Lock:** this file is committed before any GPU job is submitted on the V3 images; the commit hash and UTC time are recorded in `V3_EXECUTION_RUNBOOK.md`.

**Status of earlier data:**
- The V2 fresh images (Retail, Bool-V2) were inspected in V2, so every V3 analysis on them is **post-review / exploratory**.
- The historical OntoControl data remain **historical**.
- Only the data below are confirmatory for V3.

## Data (`scripts/vnext/build_v3_heldout.py` → `ontocontrol/v3/`)
- **Images.** 600 COCO val2014 images with exhaustive labels and at least two classes. None of them appears in any earlier artefact: the V2 exclusion list (CHAIR seeds 0–4, POPE), the 600 V2 fresh images, and every image id under `ontocontrol/` and `ontocontrol_lvis/`. They are split by `sha1("v3heldout|id")` into DEV (200) and TEST (400).
- **PartialMix (three-state).**
  - Ontology: the 25 Google Product Taxonomy concepts of V2 Retail. By `sha1("v3declare|X")`, 17 are declared **open** (the listed members plus "other kinds of X not listed", so status *partial*) and 8 **closed** (exactly the listed members).
  - Boolean concepts: 40 concepts over these objects, from templates P1–P5.
  - Gold: the exact three-valued value, with observable leaves taken from the COCO labels and external operands free.
  - Questions: per image, at most two per gold state. TEST has 2,273 questions (673 YES / 800 NO / 800 UNKNOWN); DEV has 1,139.
  - Verified: gold equals the compiled ontology for every question (0 mismatches).
- **Bool-V3.**
  - Concepts: new Boolean concepts over o2, WordNet and COCO operands. DEV uses templates T1–T3 (24 concepts). TEST uses T4–T8 plus two larger held-out templates, T9 (a conjunction of four disjunctions, each with a negation) and T10 (a disjunction of three negated conjunctions): 56 concepts.
  - Questions: 3,196 TEST.
  - No formula repeats a Bool-V2 formula.
  - Gold equals the compiled ontology for every question (0 mismatches).

## Evidence (fixed)
- **Leaf evidence.** Plain Qwen2.5-VL-7B yes/no margins for all 80 COCO leaves (`oc_v2_leaves.py`, the same prompt as V2), plus OWLv2 (`oc_owl.py`).
- **Calibrator.** A4-plain, fitted on the **historical** DEV leaf labels, exactly as in V2, and applied unchanged.
- **No trained GROUND component.**

## Methods (fixed before results)
1. **GROUND-ONTO V3.**
   - Exact supervaluation by SAT (no enumeration cap).
   - Banded leaf decisions; `(τ_lo, τ_hi)` is selected on **V3 DEV** by DEV accuracy over the V2 grid (25 quantiles 0.80–0.99 for τ_lo; τ_hi ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1−τ_lo}).
   - Bool-V3: answers are forced to yes/no, with the U-policy chosen on DEV.
   - PartialMix: three-state answers with no forcing. The band is selected on DEV by three-state accuracy.
2. **Controls on PartialMix**, all with Qwen2.5-VL-7B and the same definitions in context (`oc_v3_partial.py`):
   - (a) B1-c-open binary, with a DEV threshold;
   - (b) (a) with every NO read as UNKNOWN;
   - (c) the three-way prompt, taking the argmax over yes/no/unknown;
   - (d) (a) with confidence abstention: the questions whose margin is closest to the DEV threshold become UNKNOWN, at the same coverage as GROUND-ONTO V3's determinate answers.
3. **Bool-V3 baselines:**
   - B0, B1 and B1-c with 7B (`oc_bool_gpu.py baselines`);
   - B2-32B-CoT formula compilation (`oc_bool_gpu.py compile`, 2,400 tokens), evaluated with V3's evidence, band and exact evaluator (the **controlled** comparison) and with its own DEV-selected band (the **independently tuned** comparison);
   - direct CoT 7B on an 800-question TEST subset (`oc_bool_gpu.py direct`, 1,024 tokens).
4. **Evidence acquisition on Bool-V3 TEST** (`v3_acquisition` procedure): exhaustive, DEV-prevalence order (V2), random, and proof-guided. Every strategy uses the same exact evaluator and stopping rule.

## Pre-registered hypotheses (Holm over HV3-1 … HV3-5)
- **HV3-1 (acquisition).** On Bool-V3 TEST, proof-guided acquisition uses fewer leaf queries than DEV-prevalence order. Test: image-clustered paired bootstrap of the mean saving, one-sided. Additionally required: 100% answer agreement with full evidence.
- **HV3-2a/b/c (three-state).** On PartialMix TEST, GROUND-ONTO V3's three-state accuracy is higher than that of control (b), (c) and (d) respectively. Test: two-way (image × category) bootstrap, one-sided.
- **HV3-3 (Boolean).** On Bool-V3 TEST, GROUND-ONTO V3 accuracy is higher than B1-c 7B. Test: two-way bootstrap.
- **Descriptive (no test).**
  - On PartialMix: unjustified-NO rate, justified-NO recall, UNKNOWN precision and recall, YES precision and recall, and risk–coverage.
  - On Bool-V3: formula correctness, and GROUND-ONTO V3 vs B2-32B-CoT in both the controlled and the independently tuned setting, with no equivalence or superiority claim.
- **Statistics.** 10,000 bootstrap resamples, seed 0, two-sided intervals reported. No new equivalence margin is used.

## What will not be done
- No threshold, band, prompt, template or calibrator is chosen on V3 TEST.
- Any bug found after TEST outputs exist is fixed for every method, logged, and both results are reported.
