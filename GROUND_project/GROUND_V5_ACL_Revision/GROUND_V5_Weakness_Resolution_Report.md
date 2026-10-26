# GROUND-ONTO — Weakness resolution report (W1–W9)

Status legend: **resolved** (evidence listed), **resolved in manuscript** (correction only), **partly resolved** (what remains is stated as a limitation).
All numbers referenced here live in program-generated files; the manuscript cites them through macros. Stage A = V3 configuration (frozen,
pre-registered 2026-10-14); Stage B = V5 configuration (pre-registered 2026-10-20, analysis run once on 2026-10-23).

## W1 — Novelty ("assembly of known parts")
* Original issue: compiler + three-valued reasoning + SAT + acquisition + certificates + incremental updates are individually established.
* Change: (i) literature audit of 47 works with a novelty matrix (`GROUND_V5_Novelty_Assessment.md`): nothing is new in isolation; five
  contributions are defensible "in combination" and the paper claims exactly those, crediting CLEVR-POC, Eiter et al. 2022, Logic-LM/LINC,
  Scallop/aProbLog/LTN, Bruns–Godefroid, CRC/COLEP/TRON as the closest prior work. (ii) A pre-registered methodological extension with its
  own fresh confirmatory round: a decision family through which calibrated probabilities enter the exact supervaluation while definitional
  indeterminacy (free external names) is never collapsed into a probability; a derived definitional/perceptual UNKNOWN label; a certified tier
  with a conformal risk bound composed through exact logic; detector-conditioned acquisition with the proof-guided fallback; batched evidence.
* Evidence: `GROUND_V5/prereg/*` (lock before any Stage-B output), `GROUND_V5/results/v5_confirmatory.json` (Stage B), post-hoc tables on all
  eleven earlier benchmarks (`v5_confirmatory_v3.json`, `v5_posthoc_v2.json`, `v5_posthoc_hist.json`).
* Files: paper sections 02, 03 (Related Work), 05, 06, 09, 10; `GROUND_V5/code/ground_v5/`.
* Verification: 44 decision-family audit tests (Prop. reduce, bounds vs brute force, WMC equality, monotonicity).
* Status: **partly resolved** — the extension is real, pre-registered and tested, but the honest framing is "new in combination"; a reviewer
  may still judge the increment modest. Remaining limitation: no new logic or solver is introduced.

## W2 — Evidence for exact reasoning
* Original issue: exact SAT changes few predictions versus Kleene.
* Change: the mathematical necessity (Theorem exact; thorough semantics) is separated from the observed accuracy effect; a semantic stress
  suite (58 tests + 7 expected failures) covers tautologies, contradictions, repeated variables, non-unate formulas, nested negation, >16
  unresolved variables, deep compositions, conflicting/invalid definitions, budget exhaustion → ERROR, and consistent/inconsistent evidence,
  against brute force (≤ 20 variables) and Z3; on random non-unate formulas Kleene is undetermined where exact is determinate in 15.2 % of
  cases, never unsound; timing 0.17 ms (8 undetermined variables) to 1.4 ms (64); pigeonhole instances are exponential (0.5 ms at n=4 to 441 ms
  at n=8). Stage B adds mixed-polarity templates T11–T12 (every variable in both polarities) and pre-registers HV5-4 (exact vs Kleene
  determinacy under the certified tier's decisions).
* Files: `GROUND_V5_ACL_Revision/tests/test_stress_semantics.py`, `GROUND_V5_Methodology_Verification.md`, paper §5, §6, §8.2, Appendix C.
* Status: **resolved** as a claim about guarantees; the predictive effect is reported as measured (Stage A: ≤ 0.1 point; Stage B: HV5-4 result in §8.2).

## W3 — Numerical contradictions (Table 5, Table 6)
* Original issue: WMC 89.6 vs Δ −1.25; B2-32B 92.5 vs Δ 0.00.
* Change: both are hand-altered cells in the submitted tex; 11 generated table blocks were altered in total (all in GROUND's favour); every
  block is reverted to the program output, the V3 result JSON was recomputed from stored predictions (0 differences), and the manuscript
  \inputs generated tables and macros only, under a checker that fails the build on any typed numeral.
* Files: `GROUND_V5_Experiment_Verification_Report.md`, `audit/block_diff_submitted_vs_generated.txt`, `registry/results_registry.csv`.
* Status: **resolved**. WMC is reported as more accurate than the V3 band on Bool-V3 (−1.25 [−2.57, −0.03]); B2-32B ties under the controlled band.

## W4 — Generalisation
* Original issue: synthetic ontology fragments, one taxonomy publisher, COCO only.
* Change: a third fresh confirmatory round (600 never-used images; 72 Boolean concepts with two new templates; 2,400 three-state questions
  with 800 per gold state) with frozen protocol; results across four data generations reported with their status; the limitations
  (no naturally authored ontologies, no human three-state labels, one taxonomy publisher, 80-class vocabulary, possible pre-training exposure)
  are stated in one place. No human annotation was simulated.
* Status: **partly resolved** — within-distribution generalisation to new images, concepts and templates is confirmatory; out-of-domain
  generalisation remains a stated limitation (requires data not available).

## W5 — Natural-language ontology interpretation
* Original issue: the primary system receives structured definitions; the translator boundary was unclear.
* Change: translators (B2-7B, B2-32B, B2-32B-CoT) re-scored by exact SAT equivalence from stored formulas (0 differences on recomputation);
  evaluated under identical evidence and band (controlled) and independently tuned; errors separated into syntactically invalid vs valid-but-
  wrong formulas and traced downstream (error taxonomy); reference formal definitions documented as programmatically constructed from
  templates and the Google Product Taxonomy mapping; Stage B repeats the controlled translator comparison on Bool-V5 with formula counts.
  The manuscript states that the supported contribution is verified reasoning over accepted structured definitions and that translation is
  an empirically characterised entry point, never certified.
* Status: **resolved as a boundary statement**; translation fidelity itself is not improved (no new validation mechanism was implemented;
  Direction B is future work).

## W6 — Certificate reliability
* Change: certificate audit (23 tests: YES/NO/UNKNOWN certificates, score mismatch, band change, wrong leaf decision, invalid definitions,
  closure change, unrelated update, solver error, five tampering modes); verifier independence confirmed by call-graph inspection and by
  monkey-patching every producer SAT/compiler path to raise. Logical validity is reported separately from leaf accuracy, determinate-answer
  correctness, UNKNOWN behaviour, formula fidelity and task accuracy (certified tier: share and accuracy; Theorem bound stated as marginal).
  Found and documented: malformed definitions outside the fragment raise a Python exception instead of a REJECTED certificate (BUG-1; no
  benchmark input triggers it; stated in Limitations).
* Files: `tests/test_certificate_audit.py`, paper §4.8, §5, §8.5, Appendix C.
* Status: **resolved** (with the documented robustness gap).

## W7 — Efficiency and latency
* Original issue: B1-c with equal caching is faster than the V3 pipeline.
* Change: the Stage-A equal-caching result is preserved verbatim; batching all leaf queries of a request into one suffix forward pass over
  the cached prefix (micro-benchmark: 80 leaves 2.47 s → 0.35 s, 13 leaves 0.40 s → 0.07 s; B1-c suffix 0.03 s); Stage-B cost run with the
  deployed operating point on one idle card: two-source, MLLM-only, sequential, acquisition and B1-c cached pipelines, W1–W4, median/p95,
  hardware, precision, cache state, prefill inclusion, repetitions and peak memory reported. The detector pass is reported as the dominant
  per-image cost of the two-source configuration.
* Measured (`GROUND_V5/results/v5_cost.json`, 20 Stage-B DEV images, one idle A6000, median s/image, W1–W4): batched two-source 4.59/4.64/4.88/5.37;
  MLLM-only batched 0.24/0.41/0.65/1.15; sequential V3-style 4.64/5.80/6.91/7.04; B1-c cached 0.22/0.50/1.77/2.83. The MLLM-only configuration
  matches the equally cached in-context baseline for one question and is cheaper for repeated workloads; the two-source configuration pays the
  detector pass (4.23 s/image) and remains slower. Status: **resolved as a fair, documented trade-off**, not as a latency win for the two-source pipeline.

## W8 — Organisation and presentation
* Change: single structure (Abstract, Introduction, Related Work, Problem, System, Guarantees, Protocol, Results A, Results B, Post-hoc,
  Discussion, Ethics, one Limitations section, Conclusion, Appendices A–G); the architecture figure exists and is referenced; 0 unresolved
  citations or references (26 missing bibliography keys resolved and verified); no duplicate sections; stages (V1 historical, V2 prior,
  V3 confirmatory, V5 confirmatory, post-hoc, trained generator) labelled throughout; trained-generator results in a labelled appendix.
* Status: **resolved** (checker: no undefined references/citations, no TBD, no overfull box > 10 pt).

## W9 — Reproducibility and release
* Change: `GROUND_V5_Reproducibility_Report.md` and `GROUND_V5_Experimental_Protocol.md` (environment, pinned versions, checkpoints, data
  provenance, split manifests, ontology files, configurations, seeds, commands for every stage, baselines, statistics, certificate
  verification, table/figure generation, logs and provenance); results registry; one-command rebuild with a failing checker.
* Status: **resolved** except the anonymous public URL, which requires the authors' account (left as a placeholder).

## Post-review additions (2026-10-23, after the independent review; exploratory, post-hoc)
* **Certified tier with disjoint development data** (`v5_split_certified.py` → `v5_split_certified.json`, T15): calibrator on half A of the
  Stage-B DEV images, conformal thresholds on half B, family re-selected by the locked CV. PartialMix-V5 97.6 (deployed 97.8), 64.2 % certified
  at 98.8 (deployed 64.5 at 98.5); Bool-V5 94.4 (94.4), 86.7 % certified at 96.3 (90.2 at 95.9). The theorem's exchangeability assumption now
  holds as stated; the certified error stays far below the nominal bound (0.22 / 0.77 mean).
* **Learned decision rule over the same leaf probabilities** (`v5_learned_rule.py` → `v5_learned_rule_{v5,v3}.json`, T16): logistic regression
  97.4 / 94.6 on PartialMix-V5 / Bool-V5 (deployed − learned +0.33 [−0.38, +1.12] and −0.25 [−1.05, +0.55]); MLP 97.2 / 83.4. Statistically
  indistinguishable from the family where it does not overfit; the family keeps exactness and certificates.
* **Operating-point transfer** (`v5_transfer.py` → `v5_transfer.json`, T17): operating points selected on one benchmark applied unchanged to
  another lose at most 0.4 points on three-state and lie within ±1 point on forced benchmarks (12 transfers), so the deployed thresholds are
  not benchmark-specific tuning.
* **Conference version**: an 8-page ACL main body with Limitations, ethics and appendices (`paper_short/`), delivered as the primary
  manuscript; the long report is delivered as the supplementary technical report.

## Round-2 review findings and their resolution (2026-10-26)
* **Selection rule as executed vs as described** (reviewer's must-fix): the locked confirmatory script deployed the member with the highest
  full-DEV accuracy (ties by family order, then name), while the protocol text described pooled 5-fold cross-validated accuracy. The hashed
  script was not changed; `v5_selection_check.py` → `v5_selection_check.json` shows that the described rule would deploy product on
  PartialMix-V5 (identical TEST accuracy) and Gödel on Bool-V5 (94.16 vs 94.38, +0.22 [−0.26, +0.73]); the Stage-A post-hoc selection coincides.
  Both manuscripts now describe the executed rule, report CV accuracy as a diagnostic, and list the discrepancy as deviation (v) in Appendix C
  and in `GROUND_V5/prereg/DEVIATIONS_V5.md`. No hypothesis outcome changes.
* **Provenance**: the manuscripts cited the earlier V4 lock commit; corrected to the V5 lock (6a379c0; hash file 78bf716; 2026-10-20T02:47:28Z);
  the post-lock decide.py performance change is listed as deviation (iv); family.py is stated as outside the hash list.
* **Bound on Bool-V5**: the deployed tier's mean nominal bound (0.78; min 0.20, max 1.00) is reported and called vacuous for formulas with
  ≥ 20 leaves; informative on PartialMix-V5 (0.22). Observed certified errors remain far below both.
* **Learned rule**: the MLP's DEV-CV vs TEST gap is explained as template shift (DEV T1–T3, TEST T4–T12), not overfitting.
* **Layout**: all body and appendix tables of the conference version at ≥ 7 pt; architecture figure legible (sideways).

## Stage-B outcomes (filled from `v5_confirmatory.json` after the single run)
Source: `GROUND_V5/results/v5_confirmatory.json` (sha256 in `GROUND_V5/results/stdout/v5_confirmatory.sha256`), run once on 2026-10-23 after a
post-lock performance fix of the decision module (value-identical; `GROUND_V5/prereg/DEVIATIONS_V5.md`).
* PartialMix-V5 TEST (2,400): GROUND-ONTO V5 (hybrid-product, cross-validated) 97.75 three-state accuracy, 64.5 % certified at 98.5; controls
  (b) 56.71, (c) 37.25, (d) 50.58 → HV5-1a/b/c hold (Holm 0.001). Own variants: WMC 97.75 (HV5-2a holds), crisp 97.62 (HV5-2b holds, Holm 0.0032),
  band 97.12; Frank L=3/100 and hybrid-Frank 97.79 (0.04 ahead, within the interval).
* Bool-V5 TEST (3,200; templates T4–T12): GROUND-ONTO V5 (Frank L=10, t=0.25) 94.38, 90.2 % certified at 95.9; B1-c 67.94 → HV5-3a holds;
  WMC 94.38 → HV5-3b holds; B2-32B-CoT 87.75 (44/72 formulas exact); crisp 92.19; Frank L=0.1 94.66 and L=0.01 94.59 ahead within the interval.
* HV5-4 (exactness) **fails**: exact and strong-Kleene differ on 4 of 824 T11–T12 questions (0.49 % < 1 %); reported as a negative result.
* HV5-5 holds: detector-conditioned information gain 8.47 mean MLLM queries vs 11.50 (information gain) and 12.25 (proof-guided); 3200/3200 answers preserved.
* Holm over the family of 10: nine hold, one fails.
