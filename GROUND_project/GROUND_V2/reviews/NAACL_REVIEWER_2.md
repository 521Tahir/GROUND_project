# ARR review — Reviewer 2

**Paper:** "Answering Under User Ontologies with Verified Semantics: Certified, Versioned Compile-then-Verify Grounding" (GROUND-ONTO V2)
**Focus of this review:** mathematical correctness, data validity, experimental design and statistics.
**Material checked:** the NAACL build text and the full-length text; `code/ground_onto/*`; `code/tests/test_ground_onto_v2.py`; `code/evaluation/v2_heldout.py` and the other V2 scripts; `results/TABLE_DATA/*.json`; `paper/v2_numbers.tex`; `MATHEMATICAL_PROOFS_V2.md`; `CONFIRMATORY_PROTOCOL.md`; `DATA_LEAKAGE_AUDIT.md`; HARNESS_CHANGELOG; queue and job logs; git history; the data in `ontocontrol/v2/`.
**Reviewer scripts:** `scratchpad/rev2/` (`counterexamples.py`, `counterexamples2.py`, `fallback_check.py`, `retail_missed.py`, `stats_check.py`, and `v2_heldout_repro.py`, an unmodified copy of `v2_heldout.py` that writes to scratch). The reproduction gives a `heldout.json` that is **byte-for-byte identical in content** to the shipped one.

Line numbers below refer to the NAACL build (e.g. "l. 326").

---

## Summary

The paper presents GROUND-ONTO V2, a training-free interface that answers yes/no visual questions under a user ontology. It works in four steps:

1. it compiles object concepts (unions with add/remove edits) and Boolean scene concepts into leaf sets or leaf-level formulas over the 80 COCO classes;
2. it turns calibrated per-leaf evidence (Qwen2.5-VL-7B yes/no margin plus OWLv2, combined by a logistic calibrator) into banded three-valued leaf decisions;
3. it evaluates the formula with a supervaluation ("exact") semantics, computed with strong Kleene logic plus enumeration;
4. it returns YES/NO/UNKNOWN/REJECTED with a certificate that a separate verifier re-checks.

Eleven propositions are stated, and 14 property tests pass. A confirmatory evaluation, pre-registered on 600 fresh COCO val2014 images, reports three results:

- Bool-V2: 92.6%, against 78.8% for in-context B1-c and 91.8% for a 32B-CoT compiler with the same evidence.
- Retail (a Google Product Taxonomy subset mapped to COCO): a tie with the 32B-CoT compiler.
- The open reading: 0% unjustified NO.

The paper is unusually candid about its losses.

## Strengths

1. **Engineering and reporting discipline are well above average.**
   - A frozen protocol, with errata committed to git.
   - A HARNESS_CHANGELOG.
   - Macro-generated numbers. I spot-checked 40+ numbers; every one matches the JSON (see the checklist).
   - A heldout script that reproduces exactly.
   - Losses are reported: the V2 band is below V1 on most flat splits, B2-32B beats GROUND on Retail, and the trained MLLM is not competitive.
2. **The semantics are now coherent.** There is one decision function for accuracy, missing evidence, sequential evaluation and certificates. The code does what Section 2 says in the cases the tests cover. Kleene's incompleteness on non-unate formulas is acknowledged and fixed by enumeration.
3. **Data hygiene on the fresh images is good.**
   - DEV and TEST are disjoint.
   - CHAIR/POPE and all historical splits are excluded.
   - The LVIS overlap was found and dropped for every method.
   - The Bool-V2 definition/gold bug was caught by an automated gold-consistency check: 0 mismatches out of 5,872, which I re-ran in spirit by checking the definitions myself.
4. **The baselines are serious.** They include 32B compilers given the same evidence and rule, CHiLS-style rows, direct CoT with truncation repaired, and two-way image × category intervals.
5. **Scope statements are careful.** "REJECTED is not inconsistency"; "a certificate certifies entailment, not perception"; and the limitations section explicitly lists non-claims.

## Weaknesses (numbered, with evidence)

### W1. The H2 Bool-V2 superiority test is not the pre-registered test, and under the pre-registered test it fails (statistics; major)

- **The protocol.** `CONFIRMATORY_PROTOCOL.md` (H2) specifies Bool-V2 superiority "in formula correctness (exact count, with category-level bootstrap) **and** in accuracy (**two-way bootstrap**)".
- **The code.** `v2_heldout.py` (`FAM["H2 Bool-V2: V2 > B2-32B-CoT"] = r["p_img"]`) feeds the **image-only** bootstrap p into Holm. The formula-correctness test is not computed at all.
- **The data.** Re-running the shipped predictions (`stats_check.py`):
  - two-way 95% CI [+0.00, +2.47];
  - P(Δ*≤0) = 0.029, two-sided p = **0.057**.
- **Under Holm.** With the protocol's test in the family (raw p: 1e-4, 1e-4, 0.048, 0.057), both **H2-Bool and H1-Retail fail Holm at α = 0.05**: the adjusted p is 0.096 for both, or 0.057 with a one-sided p.
- **What the paper says** (l. 326–327, abstract l. 030–032, Conclusion l. 455–456): "p = 0.0004", "small but consistent", and "edges out". The full-length text, in §13.4, says "All pre-registered tests survive Holm correction". All of these are incorrect under the frozen protocol.
- **Where the effect comes from.** It is not "consistent". Of the 23 net discordant questions (24 vs 1), **16 come from a single concept (`losaveth`)** and the rest from four others. It is a per-concept compile error effect, which is exactly why the protocol asked for category-level inference. The category-only bootstrap gives p = 0.0098 on 40 concepts. That is the appropriate supplementary analysis, but it is not what was pre-registered.

### W2. H3 cannot fail, so the open-reading comparison is true by construction (design; major)

- **The construction.** Under the open reading, every Retail concept is given one external operand, so it is PARTIAL by construction (`tb_open` in `v2_heldout.py`). Proposition 7 guarantees that GROUND never outputs NO on a partial concept, and the scoring declares every NO wrong.
- **The baselines.** Forced-binary baselines cannot output UNKNOWN. Their "unjustified NO" rate is therefore just their NO rate (46–54%), and their "open accuracy" is capped at the positive rate.
- **What H3 actually tests.** It is a definitional consequence, not an empirical hypothesis. The "p = 0.0004" (l. 352–354) is meaningless.
- **The trivial competitor.** Any baseline post-processed with "map NO to UNKNOWN for partial concepts" also has 0% unjustified NO. The informative comparison would be YES precision and recall against such abstaining baselines. There GROUND's open-mode YES recall (80.9%) is **below** B1-c (92.0%) and below its own forced mode (90.0%) (Table 2).
- **Request.** Drop H3 from the confirmatory family, or replace it with a falsifiable selective-prediction comparison (risk–coverage against abstaining baselines).

### W3. Proposition 9 ("V1's fuzzy rule is a banded Kleene rule") is overstated, wrong at the boundary, and unproved in the proof document (mathematics; major for a paper whose contribution is "verified semantics")

- **(a) It is about Kleene, not about the V2 semantics.** The abstract (l. 019–022) and contributions (l. 078–079) say V1's rule is "a special case of the **new semantics**". The new semantics is supervaluation (l. 154–157), and Prop. 9 relates V1 to **Kleene**.
  - *Counterexample* (`counterexamples.py` CE2): f = has(a) ∧ ¬has(a) with p(a) = 0.5 and t = 0.3. V1's fuzzy score is min(p, 1−p) = 0.5 > t, so V1 answers YES. Kleene gives U, and V2's exact value is **F (NO)**.
  - *Prevalence.* This is not academic: **12 of the 40 Bool-V2 TEST concepts (928 of 2,716 questions) are non-unate**, against 1 of 24 on DEV.
- **(b) The equivalence fails on the band boundary.** Take t = 0.25 and p = 0.75 = 1−t (CE1). Then 1−p = t, so fz > t is false. But the leaf decision with τ_hi = 1−t is U, so ¬leaf is U, which counts as "T or U". The proof step "1−p > t iff p < 1−t iff the decision is F or U" is wrong, because a decision of U includes p = 1−t. The property test samples continuous p and never hits the boundary. The fix is easy: use T iff p ≥ 1−t, or state the result for p ∉ {t, 1−t}.
- **(c) The deployed system is not the special case.** The selected bands are asymmetric: (0.2169, 0.5) on both confirmatory benchmarks and (≈0.28, 0.5) historically. The "special case" therefore says nothing about the system that was evaluated.
- **(d) The numbering and proof are inconsistent across documents.**
  - The paper's Prop. 9 has **no counterpart in `MATHEMATICAL_PROOFS_V2.md`**. There, P9 is complexity, and no Gödel/fuzzy proposition exists.
  - The tracker, METHODOLOGY_V2, NOVELTY_AUDIT and V1_V2_METHOD_COMPARISON all cite "P12", which does not exist in the proofs file. Only the test name `test_P12_...` exists.
  - The "eleven propositions" of the paper and of the proof document are different sets.

### W4. The certificate claims exceed what the verifier checks (mathematics/code; major)

Run in `counterexamples.py` CE5, CE6 and `counterexamples2.py` CE9.

- **REJECTED certificates fail verification.** For 5 of the 6 rejection reasons in Layer 3, `verify()` **rejects a correctly issued REJECTED certificate**:
  - an edit operand outside V;
  - no union axiom;
  - an object concept using a scene concept;
  - has() applied to a scene concept;
  - an empty and/or.

  The cause is that the verifier's `_expand` does not implement those checks, re-derives a formula, and then returns False for REJECTED. Only cycles verify. This contradicts "attaches to **every** answer a certificate that an independent verifier re-checks" (abstract l. 015–017) and Prop. 11. The 7,110/7,110 figure contains **no** REJECTED answers, and `test_certificates_sound_and_tamper_evident` only generates cyclic bad inputs.
- **Scores and thresholds are not verified.** `verify(..., tau)` never uses `tau`. Score and threshold fields in the witness can be changed arbitrarily and the certificate still verifies (CE6). The same holds for `compile_status` (CE9). The module docstring says the verifier "checks that every certified leaf decision matches ... the stated threshold", and the paper says witnesses carry "score and threshold" (l. 172–174). The tamper-evidence claim ("any change to a certified decision or definition makes verification fail") holds only for the T/F value and the T-Box hash.
- **"Independent" is partial.** The verifier imports `eval_formula` and `eval3` from `decide.py`, so it is independent of the **compiler** but not of the **decision code**. A bug in `eval3` would be certified by itself.
- **Minimality is not guaranteed.** For non-unate formulas with more than 16 undetermined leaves, `eval3` silently falls back to Kleene. During greedy witness minimisation this happens often: **131 fallback calls on the first 800 Bool-V2 TEST questions** (`fallback_check.py`). Witnesses stay sound, but "minimal" (certificate.py docstring) is not guaranteed.
- **"6.8 of 18.1" is not an overall figure.** It is o1-Bool only (historical). Bool-V2 gives 6.2 of 16.7. The text (l. 385–386) presents it as general. The "four benchmarks" count Retail-CLOSED and Retail-OPEN, which are the same 1,224 questions.

### W5. Propositions 5, 7 and 8(d) are stated as unconditional (U) but hold only conditionally (mathematics; moderate)

- **The Prop. 5 visit bound is false.** The claim is "the number of leaf evaluations is at most |L(Q)|".
  - Missing operands are visited as well. For Q = {l1} ∪ ext with δ(l1) = F, 2 evaluations are made with |L(Q)| = 1 (CE3).
  - Scene formulas visit repeated leaves again. For ∨ over (has(A) ∧ has(l_i)), i = 3..5, with A = {l1, l2} false, 6 evaluations are made with |L(S)| = 5 (CE3b).
  - The P9 complexity bound "at most |L(Q)| leaf evaluations" inherits the error.
- **The exact semantics is exact only up to 16 undetermined leaves.** `MAX_ENUM = 16` makes `eval3` return the Kleene value for non-unate formulas with more than 16 undetermined leaves. On a 17-leaf tautology with no evidence, `decide` returns UNKNOWN although every completion is true (CE4). This contradicts the (U) "iff" of Prop. 7 and the "implementation computes Def. 4" of Prop. 8(d). The guarantees should be stated "for u ≤ 16 (otherwise sound but possibly UNKNOWN)". For transparency: in `decide()` on Bool-V2 TEST the fallback **never** fires (at most 3 undetermined leaves), so no reported accuracy is affected.
- **The Section 3 monotonicity bullet** ("Flat concepts (U): raising a leaf probability can only turn NO into YES", l. 205–206) is attached to the V2 system. Under the deployed band, raising p turns NO into UNKNOWN (CE7). The appendix restricts it correctly to the max rule, so the main text should too.
- **The Prop. 6 lower bound mixes conditioning events.** It uses q_c = P(δ(c)=T | z(c)=0), but P(YES) is conditioned on the joint event "all leaves of Q absent". max_c q_c ≤ P(YES | Q negative) needs q_c conditioned on the same event, and does not hold in general under dependence.
- **Prop. 1 has no explicit encoding.** The proof needs the DL encoding of union axioms and add/remove edits, i.e. Q ≡ ((⊔_{a,i} C_{a,i}) ⊓ ¬⊔R) ⊔ ⊔A. If the "axioms" are read as inclusions C ⊑ Q with Q ⊓ r ⊑ ⊥, then a removed leaf r ∈ L(C) becomes unsatisfiable. The proof does not state the encoding, so the reader cannot check "exact compilation".

### W6. The protocol deviations are mostly benign, but the paper's description of them is inaccurate (design; moderate)

The timeline below is reconstructed from git, the queue manifests and the job logs.

| Time (2026-10-13, UTC) | Event |
|---|---|
| 01:07:51 | Protocol frozen (efd908f) |
| 01:21:36 | CHiLS/H3/Holm code added (8ee0c09) |
| 01:21:51 | Fresh leaf-evidence job V2L starts, writing into `ontocontrol/v2/` |
| 01:24:56 | OWLv2 job V2W starts |
| 01:27:38 | LVIS erratum committed (4e9e073) |
| 01:53:16 | First exposure: aggregate edit-stream accuracy printed (a4457c0) |
| 04:50:28 | **`v2_heldout.py` changed: B2-32B-CoT Bool-V2 retry overlay (b10ab3f)** |
| ~05:00 | First heldout run: Retail seen, crash on Bool-V2 |
| 05:03:51 | `import re` fix (ebac5d3) |
| 05:17–05:23 | Final runs (identical numbers) |

- **The erratum's "nothing changed" statement is false.** The erratum states "Nothing in `v2_heldout.py`, the grids, the calibrator or the baselines was changed after this point [01:53]". The 04:50 commit changed `v2_heldout.py` and a baseline input. The change is logged in HARNESS_CHANGELOG and favours the baseline (1 of 64 formulas), so I do not consider it outcome-driven. But the erratum sentence, and "none of them led to an analysis change" (l. 517–523), should be corrected.
- **The LVIS erratum's "no predictions" statement is also false.** It states that no file under `ontocontrol/v2/` contained predictions at 01:27. V2L and V2W had been writing fresh outputs there for 3–6 minutes. The defensible claim is the protocol header's "before any output was **inspected**". The paper's repeated "frozen before any output existed" (l. 022–023, 083, 302–303, 517–518) is literally true only for the 01:07 freeze, not for the errata.
- **The crash re-run.** Retail-CLOSED TEST was seen before Bool-V2 was scored. The only change was a missing import, and the numbers are identical on re-run (I reproduced them). I judge this harmless.
- **Verdict.** The confirmatory status survives for the **Retail** analyses and for H1-Bool. It does **not** survive for the H2-Bool p-value as reported (W1). The errata wording must be fixed.

### W7. H1 confounds semantics with extra evidence and supervision (design; moderate)

- **The two sides are not matched.** GROUND decides from 80 per-leaf queries plus an **OWLv2 detector**, combined by a logistic calibrator fitted on **labelled leaf data** (150 historical DEV images). B1-c gets one holistic 7B yes/no logit with no detector and no calibration beyond a DEV threshold.
- **What the gain mixes.** The Bool-V2 gain of +13.8 therefore mixes three things: (i) decomposition, (ii) detector evidence and leaf supervision, and (iii) the symbolic semantics. No confirmatory row isolates them, for example GROUND with plain-Qwen evidence only, or B1-c given the per-leaf calibrated probabilities.
- **The baseline is misdescribed.** For Boolean concepts B1-c is a natural-language Boolean formula (`compiled_text`, "contains at least one of ...; and contains none of ..."), not "the exact member list" as the abstract (l. 028–030) and Results (l. 317–319) say.
- **The cost is not reported here.** GROUND's 0.88 s against 0.25 s per image-question (l. 395–396) is the cost of this extra evidence. It belongs in the H1 discussion.

### W8. Retail validity: the equivalence is vacuous, the mapping misses members, and accuracy does not measure conformance (data; moderate)

- **(a) The TOST cannot fail once the compile is exact.** B2-32B-CoT compiles 25/25 concepts exactly, and it shares the evidence, the band-selection code and the rule. The two pipelines are then *the same computation*, so Δ = 0 with CI [0, 0]. The "equivalence within ±1 point" is a restatement of "25/25 exact compiles", not an accuracy equivalence result.
- **(b) The string-matching mapper misses taxonomy members that exist in COCO.** I checked these against the 2021 file:

  | Taxonomy node | Missed COCO class |
  |---|---|
  | Electronics > Video > Televisions | tv |
  | Input Devices > Mice & Trackballs | mouse |
  | Flatware > Table Knives | knife |
  | Drinkware > Coffee & Tea Cups | cup |
  | Tables > Kitchen & Dining Room Tables | dining table |
  | Beds & Accessories > Beds & Bed Frames | bed |
  | Parasols & Rain Umbrellas | umbrella |
  | Home & Garden > Plants | potted plant |
  | Tennis > Tennis Racquets | tennis racket |
  | Baseballs, Soccer Balls | sports ball |

  - *Effect on gold.* The "closed reading" gold is therefore NO on **9 TEST questions** whose image contains one of these members (`retail_missed.py`). B0 answers YES on 7 of them, B1-c on 4 and GROUND on 2. The effect is small (about 0.2–0.4 points), but "the taxonomy's own definition" (l. 341) overstates it: the gold is the *mapper's* definition.
  - *Ethics statement.* "Used without modification" (l. 567–568) is true of the file but not of the extensions.
- **(c) A miscompile scores higher than the correct compile.** B2-32B's compile differs from gold only on Apparel & Accessories, where it adds `backpack`. Yet it is +1.39 points more accurate (image CI excludes 0; McNemar p = 0.003).
  - The net discordance lies in **13 other categories**: Kitchen & Dining −4, Tableware −3, Furniture −3, and so on. Apparel contributes only −1.
  - The loss therefore comes mainly from the **separately DEV-selected band** of that pipeline, not from the compile. The paper's explanation (l. 339–342) is incomplete.
  - Two issues follow: (i) GROUND's band selection is unstable, because a one-concept change in DEV compiles moves TEST accuracy by 1.4 points; and (ii) accuracy rewards perception-compensating choices and is not a measure of ontology conformance.
  - Please report a conformance metric (agreement with gold under fixed leaf decisions) beside accuracy.
- **(d) The benchmark is small.** Retail has 25 concepts over 36 leaves. They are pure unions, 5 of the 25 are single-child chain nodes (e.g. Hardware → Plumbing → Plumbing Fixtures), and there are 1,224 questions with a balanced 3-YES/3-NO sampling per image. Category-level power is low: H1-Retail two-way p = 0.24.

### W9. The gold labels and the oracle analysis are partly circular (design; minor-moderate)

- Gold is "the compiled ontology applied to exhaustive labels". `v2_gold_check.py` verifies that the gold equals the method's own compilation semantics.
- So "with oracle leaf labels the exact reasoner is correct on every question, so the residual error is perception" (l. 373–375; Prop. 2) is true by construction. It does not validate the ontology semantics against any external notion of correctness. Say so explicitly.

### W10. Smaller issues in selection and design

- **The hi boundary binds.** The band grid allows hi ∈ {0.5, …, 0.95, 1−lo}, so hi ≥ 0.5 always. The selected hi is **0.5 on every benchmark** (historical and confirmatory), i.e. at the grid boundary. With U-policy YES and hi = 0.5, forced V2 on flat concepts *is* the V1 max rule at τ = lo. This explains the near-identity of V1 and V2 (Table 3: Δ −0.08), and it means the "banded" contribution is inactive in forced mode.
- **DEV and TEST differ in formula population.** DEV Bool-V2 has 1 non-unate concept out of 24, TEST has 12 out of 40. The choice between exact and Kleene semantics is never exercised on DEV. That is acceptable as a generalisation test, but it should be stated.
- **B2-7B is a strawman.** On Bool-V2 it parses 14 of 64 formulas, and unparsed formulas are answered "NO" (`comp_ans`). Its 58.6% (FNR 81.8%) is mostly a parsing artefact.
- **The Δ for direct CoT uses a different denominator.** It is computed on the 788/793-question subset (GROUND 93.3% / 94.6% there). The abstract juxtaposes 92.6% (full TEST) with 69.0% (subset).
- **The p-values are floored.** p_img is floored at 1e-4, and "p = 0.0004" is that floor × 4. Report "p < 0.001 (bootstrap resolution)".

### W11. Text errors (exact locations)

1. **l. 363–366.** "On the **generated** ontologies, name-only CHiLS-style expansion trails ... by 4.0–36.0 points, because nonce names carry no meaning." The 4.0 is **Open Images** (`chils.json`: OpenImages CHiLS-name Δ = 3.97), which is not generated and has meaningful names. On the generated o1/o2 ontologies the range is 30.7–36.0.
2. **l. 331.** "The B1-c lead of +2.0 points" reads as B1-c leading. It is GROUND's lead over B1-c (Δ = V2 − B1-c = +1.96).
3. **Abstract l. 028–030 and l. 317–319.** "Exact member list" for Bool-V2 B1-c is wrong; it is a compiled Boolean description (W7).
4. **l. 385–386.** "6.8 of 18.1" is o1-Bool only (W4).
5. **l. 326–327, abstract l. 030–032, Conclusion l. 455–456.** "H2, p = 0.0004" and "edges out" are not supported under the pre-registered two-way test (W1).
6. **l. 022–023, 083, 302–303, 517–523.** "Frozen before any output existed" and "none of them led to an analysis change" (W6).
7. **l. 015–017 and Prop. 11.** "A certificate for every answer that the verifier re-checks" does not hold for REJECTED (W4).

---

## Verified / not-verified checklist

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | 14 property tests pass | **Verified** | `pytest -q code/tests`: 14 passed in 5.9 s |
| 2 | Confirmatory numbers reproducible from code + data | **Verified** | Scratch re-run of `v2_heldout.py` gives `heldout.json` content identical to the shipped file |
| 3 | Table 1 (Bool-V2): all Acc/FPR/FNR/Δ/CIs, 13 rows | **Verified** | `heldout.json` Bool-V2 methods |
| 4 | Table 3 (Retail-CLOSED): all rows | **Verified** | `heldout.json` Retail-CLOSED |
| 5 | Table 2 (open reading) | **Verified** (numbers) / **design flawed** (W2) | `open_reading_H3` |
| 6 | 92.6 / 78.8 / 69.0 / 91.8 (abstract) | **Verified** | macros `hBoolVTwo*` |
| 7 | 93.5 vs 91.6, +2.0, p = 0.0480; −1.4; 87.6 (Retail) | **Verified** | `hRetail*`, `pHoneRetail` |
| 8 | 51/64 compiles; +0.9 [+0.0, +2.5] | **Verified** (numbers) | `compilers`, `ci_twoway` |
| 9 | "H2 p = 0.0004" | **Not verified as pre-registered**: image-only p; two-way p = 0.057 | W1 |
| 10 | 46.2–53.6% unjustified NO; 0.0; 80.9 | **Verified** | `hOpen*` |
| 11 | n = 2,688 / 1,224; 275 / 391 images; 40 / 25 concepts; 788 / 793 subsets | **Verified** | `heldout.json` |
| 12 | 2,716 → 2,688 and 1,232 → 1,224 after the LVIS drop; gold-check totals 1,894 / 3,978 | **Verified** | data files |
| 13 | 90.1% (59.5% capped), +5.8 o1, +9.8 misleading | **Verified** | `m4_directcot.json` |
| 14 | CHiLS 4.0–36.0 | Numbers **verified**; label **wrong** | W11.1 |
| 15 | 4.1–7.1% perception error; 0.67; −0.58..+0.03; 91.5–96.3%; 96.1–97.8% | **Verified** (macros generated from `ablation.json` / `m3_semantics.json`) | `ab*` macros |
| 16 | 7,110 certificates verify | **Verified** (1974 + 1224 + 1224 + 2688); none is REJECTED | `certificates.json` |
| 17 | 6.8 of 18.1 witness leaves | Verified for o1-Bool only | W4 |
| 18 | Edits: at most 9 new queries, 1531 s, 31/31 versions, incremental = full | **Verified** | `edits.json`, `ed*` macros |
| 19 | Cost 0.25 / 0.88, 1.55 / 9.77, 0.53 / 1.33 | **Verified** (macros) | `k*` macros; not re-measured |
| 20 | C.4: 17.6 vs 32.8, 88.5 vs 87.1 | **Verified** | `acl_numbers.tex` |
| 21 | Prop. 1 (exact compilation) | Verified on the random oracle; the **DL encoding is unstated** | W5 |
| 22 | Prop. 2 / 8(d) conformance | Verified, but tautological w.r.t. gold | W9 |
| 23 | Prop. 3 (renaming) | Verified (test + reading the code) | — |
| 24 | Prop. 4 (a, b, c) | (b), (c) verified; (a) main-text wording wrong under the band | W5, CE7 |
| 25 | Prop. 5 (sequential = exhaustive) | Answer equality **verified**; visit bound **false** | CE3, CE3b |
| 26 | Prop. 6 | Upper bound fine; lower bound needs matching conditioning | W5 |
| 27 | Prop. 7 / 8(c) | True for u ≤ 16; **false beyond MAX_ENUM** | CE4 |
| 28 | Prop. 9 (Gödel = banded Kleene) | **False at the boundary**; not about exact semantics; missing from the proofs file | W3 |
| 29 | Prop. 10 (incremental = full) | Verified (code reading, test, `edits.json`) | — |
| 30 | Prop. 11 (certificates) | Sound for YES/NO/UNKNOWN; **REJECTED fails verification**; thresholds unchecked | W4 |
| 31 | No threshold/band/prompt selected on fresh TEST | **Verified** in code: bands, policies and thresholds from fresh DEV; calibrator from historical DEV | `v2_heldout.py` |
| 32 | Calibrator images disjoint from fresh images | Verified (train2014 vs val2014; audit table) | — |
| 33 | LVIS overlap dropped for all methods | Verified (`READY` excludes `LVIS_OV`) | — |
| 34 | Bool-V2 gold equals the shipped definitions | Verified (`gold_check_v2.json`; o2 precedence) | — |
| 35 | Bool-V2 DEV/TEST templates and concepts disjoint | Verified (T1–T3 vs T4–T8) | — |
| 36 | Retail mapping "without any model" | Verified (string + LVIS synonyms, singularisation) | Completeness **not** verified (W8b) |
| 37 | "Frozen before any output existed" | Only for the 01:07 freeze; errata after outputs began | W6 |
| 38 | Erratum: "nothing changed after 01:53" | **False**: b10ab3f at 04:50 | W6 |
| 39 | Pre-training overlap of COCO with Qwen/OWLv2 | Not verifiable | — |
| 40 | Artifact release | Not verifiable (no link) | — |

## Questions for the authors

1. Will you report H2-Bool with the pre-registered two-way bootstrap and the category-level formula-correctness test, and re-run Holm with them? Do you agree that H1-Retail then also fails Holm?
2. What is the formal DL encoding of multiple union axioms and of `remove`/`add` edits under which Prop. 1 holds?
3. Prop. 9: will you restate it for Kleene with the boundary fixed, drop the "special case of the new semantics" wording, and add its proof to the proof document with consistent numbering?
4. Will the verifier implement every rejection check of the compiler, so that REJECTED certificates verify, and check the scores and thresholds against the stated τ? Can the verifier's evaluation code be made independent of `decide.py`?
5. Why was the hi grid bounded below by 0.5? What do DEV and TEST look like with hi < 0.5 allowed?
6. Can you add a confirmatory row with GROUND on plain-Qwen evidence only (no OWLv2, no supervised calibrator), and a B1-c variant that receives the same per-leaf calibrated probabilities?
7. Can you add abstaining baselines (NO mapped to UNKNOWN on partial concepts) and a risk–coverage comparison in place of H3?
8. For Retail, will you report a conformance metric and explain why the B2-32B pipeline's different band improves TEST accuracy by 1.4 points?
9. Will you fix the erratum sentences (04:50 change; output existence at 01:27)?

## Scores

| Criterion | Score | Short justification |
|---|---|---|
| **Soundness** | **2.5 / 5** | The engineering and reporting are exemplary, but three claims at the centre of the paper do not hold as stated: H2-Bool superiority under the frozen test, the Prop. 9 "special case" and boundary, and certificates for every answer. H3 cannot fail. |
| **Excitement** | **2.5 / 5** | A careful systems/semantics paper. The pieces (Kleene/supervaluation, incremental classification, proof-carrying certificates) are known. The empirical win is limited to in-context answering on Boolean definitions, a comparison that also mixes in extra evidence and supervision. |
| **Overall assessment** | **2.5 / 5** (borderline; Findings at best after the corrections) | Fixable, but the corrections change the headline claims. |
| **Reviewer confidence** | **4 / 5** | I re-ran the code, reproduced the confirmatory JSON exactly, and constructed counterexamples. I did not re-measure cost or re-run the GPU evidence. |

## M1–M11: tracker status vs my judgment

| ID | Weakness | Authors' tracker | My judgment | Reason |
|---|---|---|---|---|
| M1 | Limited technical novelty | RESOLVED | **Partially resolved** | The contribution is now specified and tested, but the components are standard. The headline unification claim (Prop. 9) is overstated (W3). |
| M2 | Incorrect mathematical propositions | RESOLVED | **Not resolved (new errors)** | The old errors are fixed. New ones: Prop. 9 boundary/scope and missing proof; Prop. 5 visit bound; Props. 7/8(d) beyond MAX_ENUM; Prop. 11 for REJECTED; the Prop. 1 encoding is unstated; Prop. 6 conditioning (W3–W5). |
| M3 | Inconsistent Boolean semantics | RESOLVED | **Mostly resolved** | There is one decision function in code. But "V1 is a special case of the new semantics" is false for non-unate formulas (30% of the TEST concepts), and the deployed band is asymmetric. |
| M4 | Incomplete 32B reasoning baseline | PARTIALLY | **Partially resolved (agree)** | Truncation repaired for o1/o1-misleading. Open Images VL-32B cells are still `TBD` in the full-length text (10 TBD occurrences; `dcOiBig*` macros); 4-bit; 800-question subsets. Confirmatory direct CoT is 7B only. |
| M5 | Lack of realistic user ontologies | PARTIALLY | **Partially resolved (agree), weaker than claimed** | Retail is small and shallow, and its mapper misses ≥10 taxonomy→COCO memberships. "Taxonomy's own definition" is overstated (W8). |
| M6 | Near-equivalence with the strongest compiler | RESOLVED | **Not resolved** | The Retail TOST is vacuous (identical pipeline once the compile is exact). Bool-V2 superiority fails the pre-registered two-way test (p = 0.057) and is driven by one concept (W1, W8a). |
| M7 | Weak positive-class calibration | RESOLVED | **Resolved (descriptively)** | Class-conditional analysis and the shift test (ECE 0.0047) are adequate. Mean positive p is 0.77 and FNR 18.6% at the operating point, which is acknowledged. |
| M8 | Inconsistent cost accounting | RESOLVED | **Largely resolved** | Measured end-to-end. 20 images on a shared GPU. The extra cost should be tied to H1 (W7). |
| M9 | Low ontology-level independence | RESOLVED | **Partially resolved** | 40 TEST concepts from author templates over o2/WordNet/COCO operands. Category-level inference is the right unit, but it is not used for H2 (W1). |
| M10 | Trained GROUND underperforms | RESOLVED (scope) | **Resolved as a scope change (agree)** | Honestly reported. It is no longer part of the claim. |
| M11 | Unverifiable artifact release | PARTIALLY | **Partially resolved (agree)** | The package and checker exist (and the heldout script reproduces exactly), but there is no anonymous link. |
