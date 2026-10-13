# GROUND V2 confirmatory protocol — frozen 2026-10-13, before any model output on the fresh images was inspected

## Data (built by `scripts/vnext/build_v2_heldout.py`; manifests in `ontocontrol/v2/`)
- **Images.** COCO val2014 images with exhaustive instance labels. Excluded: the 2,906 val2014 images of the CHAIR samples (seeds 0–4) and POPE, and every image of every OntoControl split (`excluded_val2014_ids.txt`). The images are split by an id hash into DEV (200) and TEST (400, confirmatory). The id lists are in `images.json`.
- **Benchmark (a) Retail.** The Google Product Taxonomy (2015 / 2019 / 2021 versions are identical on the groundable subtrees), deterministically mapped to 37 COCO classes through LVIS synonyms. 25 concepts.
  - CLOSED reading (primary): 1,232 TEST questions.
  - OPEN reading (secondary): correct output YES when a member is present, UNKNOWN otherwise.
- **Benchmark (b) Bool-V2.** 64 new scene concepts. DEV templates T1–T3 (24 concepts); TEST templates T4–T8 (40 concepts) never seen on DEV. 2,716 TEST questions.
- **Benchmark (c) Edit streams.** 30 seeded edits each on o1, o2, WordNet and Retail.

## Evidence (fixed)
- Plain Qwen2.5-VL-7B yes/no margins for all 80 COCO leaves, with the same prompt as V1 plain-Qwen evidence (`oc_v2_leaves.py`).
- OWLv2 scores (`oc_owl.py`).
- **No trained GROUND component.**

## Methods (fixed before results)
1. **GROUND-ONTO V2.**
   - Calibrator: A4-plain, i.e. a per-leaf-offset logistic on [plain margin, OWLv2, 1], fitted on the **historical** OntoControl DEV leaf labels (150 train2014 images). It is applied unchanged to the fresh images, which is a deliberate distribution-shift test.
   - Leaf decisions: banded three-valued, `F ≤ lo < U < hi ≤ T`. `(lo, hi)` and the forced-answer policy for U (YES / NO) are chosen on the **fresh DEV** split by DEV accuracy, with the grid as in `v2_m3_semantics.py`.
   - Answers: exact three-valued value (FORMAL_SEMANTICS_V2 Def. 4).
2. **GROUND-ONTO V1 rule** (A4 max with one threshold; for Boolean, min/max at one threshold). Thresholds are taken from fresh DEV.
3. **Baselines.** Each scored with fresh-DEV thresholds, or no threshold for direct CoT:
   - B0, B1, B1-c (Qwen2.5-VL-7B in context);
   - B2 compilers (7B, 32B, 32B-CoT) with the SAME V2 evidence and rule;
   - direct CoT 7B (800-question TEST subset, 1,024 tokens);
   - CHiLS-style (32B name-only subclasses, and compiled leaves with CHiLS name reweighting).

## Pre-registered comparisons and statistics
- **H1.** GROUND-ONTO V2 > in-context B1-c on Retail-CLOSED and Bool-V2 TEST. Tested with an image-clustered paired bootstrap, with Holm correction across the H1–H3 family.
- **H2.** GROUND-ONTO V2 vs B2-32B-CoT with the same evidence.
  - Flat Retail: equivalence within a **pre-stated margin of ±1.0 accuracy point** (TOST, 90% two-way image × category interval).
  - Bool-V2: superiority in formula correctness (exact count, with category-level bootstrap) and in accuracy (two-way bootstrap).
- **H3.** On the OPEN reading, GROUND-ONTO V2 gives no NO answer for a partial concept, whereas forced-binary baselines do. Reported as the unjustified-NO rate.
- **Secondary (no correction; descriptive):** per family / template, per category, UNKNOWN coverage, calibration under shift (Brier, NLL, ECE), and cost.
- **Uncertainty units.** Images, questions, categories (25 Retail, 40 Bool-V2 TEST), and ontologies. Retail and the COCO-based ontologies are separate ontologies; renamed and reworded variants are not counted as independent.

## What will not be done
- No threshold, prompt, calibrator or template is chosen on fresh TEST.
- If fresh-TEST results are inspected and a bug is found, the fix applies to all methods, is logged in HARNESS_CHANGELOG, and both results are reported.

## Erratum (appended 2026-10-13, before any fresh-TEST output existed; the frozen text above is unchanged)
- "mapped to 37 COCO classes" is a counting slip. A recount with the builder's own code gives **38 taxonomy nodes → 38 COCO classes** in each of the three versions. **36** of these classes occur in the 25 concepts; the other two have no mapped sibling under any node. Data, methods and hypotheses are unaffected.
- The protocol lists CHiLS rows, the H3 open reading and the Holm family H1–H3. They were added to `v2_heldout.py` in the same commit as this erratum, still before any fresh-TEST output existed.
- **Image exclusion gap.** The builder scanned `ontocontrol/*.jsonl` but not `ontocontrol_lvis/`. COCO 2017 keeps the 2014 image ids, so 5 fresh images (ids 33854, 39484, 179265, 244496, 538458: 1 DEV, 4 TEST) also occur in the V1 LVIS split. To honour the frozen exclusion rule, `v2_heldout.py` drops them for **every** method. This removes 2 DEV + 8 TEST Retail questions and 8 DEV + 28 TEST Bool-V2 questions. The ids are in `ontocontrol/v2/lvis_overlap_ids.json`. The change was made before any fresh-image model output existed (job V2L was still running, and no file under `ontocontrol/v2/` contained predictions).
- **Bool-V2 definition/gold mismatch (data bug).** The shipped Bool-V2 ontology contained WordNet definitions for 5 names that the gold labels took from o2, affecting 14 concepts and 294 questions. The file was corrected so that o2 takes precedence, matching the gold. Questions and gold are unchanged. This was fixed before any job that reads the file started; see the HARNESS_CHANGELOG entry of 2026-10-13. `code/evaluation/v2_gold_check.py` now verifies all 5,872 gold labels against the shipped ontologies (0 mismatches).
- **First exposure to fresh-TEST output (2026-10-13T01:53Z).** While the Retail base was being added to `v2_edits.py`, a test run printed one aggregate number computed on partial fresh evidence (532 of 600 images): the mean Retail edit-stream accuracy of GROUND-ONTO under the V1 max rule. No per-method comparison was printed. Nothing in `v2_heldout.py`, the grids, the calibrator or the baselines was changed after this point. The edit-stream analysis code was final at the time of the run and is committed with this note. Final numbers come from the run on complete evidence.
- **Crash fix during the confirmatory run (2026-10-13).** The first run of `v2_heldout.py` completed Retail-CLOSED, then crashed on Bool-V2 because the shared Boolean parser needs `re`, which was not imported. Adding the import changes no computation. Both benchmarks were then re-run unchanged, so the Retail numbers had already been seen before Bool-V2 was evaluated; nothing else was modified.
- **Statistical deviation corrected after independent review (2026-10-13; found AFTER all results were seen).**
  - The first runs entered the *image-clustered* p-value for H2 on Bool-V2 into the Holm family. The protocol specifies a **two-way (image × category) bootstrap** for accuracy, and a separate **category-level bootstrap for formula correctness**. The image-only p favoured GROUND-ONTO V2.
  - `v2_heldout.py` now computes both pre-registered H2 Bool-V2 tests exactly as written, and the Holm family contains them. All reported H2 conclusions use the corrected tests; the earlier image-only p is not used.
  - Also added after review, as a *reference* (not a hypothesis): forced-binary methods with NO read as UNKNOWN under the open reading, to show that H3 holds by construction for any rule that never answers NO.
- **Corrections to earlier errata (2026-10-13, prompted by independent review).**
  - *"No file under `ontocontrol/v2/` contained predictions"* (LVIS-overlap erratum) is inaccurate. The fresh evidence jobs V2L and V2W had started writing leaf scores minutes earlier. The accurate statement: no model output had been *inspected*, and no baseline or comparison existed.
  - *"Nothing in `v2_heldout.py` … was changed after this point"* (first-exposure note) is inaccurate. Later changes were:
    - the overlay of the re-generated truncated 32B-CoT Bool-V2 compile (helps the baseline);
    - the `re` import crash fix;
    - a corrected truncation flag;
    - the corrected H2 tests;
    - post-review reference rows (H3 "NO read as UNKNOWN") and VL-32B subset baselines (clearly labelled as not pre-registered).

    Each change is logged and committed.
  - The phrase "frozen before any output existed" in the manuscript is replaced by "frozen before any output was inspected".
