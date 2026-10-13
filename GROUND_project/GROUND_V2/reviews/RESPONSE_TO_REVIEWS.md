# Response to the two independent reviews (Phase 17)

Each point is marked **FIXED** (code, data or text changed; commit given), **ADDED** (new analysis), **ACKNOWLEDGED** (true and now stated in the paper, but not fixable in this revision) or **UNRESOLVED**. Numbers are not repeated here; they come from `results/TABLE_DATA/heldout.json` and are rendered into the paper by macros.

## Reviewer 1 (novelty, significance)

| Point | Status | What changed |
|---|---|---|
| W4 / Q1: the H2 Bool-V2 test used an image-only bootstrap instead of the pre-registered two-way test | **FIXED** (f677b11, a0ea9cc) | Both pre-registered H2 Bool-V2 tests are now implemented exactly as written: two-way accuracy, and category-level formula correctness. Under them, H2 accuracy and H1 Retail **fail** Holm, while H2 formula correctness holds. The abstract, introduction, results, discussion and conclusion are rewritten accordingly, and the deviation is logged in the protocol and the limitations. |
| W3 / Q2: H3 holds by construction | **FIXED / ADDED** | H3 is now presented as a verified property, not an advantage. "NO read as UNKNOWN" reference rows are added. A matched-coverage abstention comparison (post-review) shows that UNKNOWN equals confidence abstention on Retail but not on Bool-V2. |
| W5 / Q3: Retail ties or losses, a degenerate equivalence test, and B2-32B's advantage | **ACKNOWLEDGED / ADDED** | The abstract now states the B2-32B loss and that the H1 lead is not significant. The equivalence is called nearly-by-construction in the results and the limitations. A per-category analysis shows the B2-32B advantage is spread across categories, consistent with its band. |
| W8 / Q8: the verifier is not independent and does not check thresholds | **FIXED** (0ff5166, 2445300) | The verifier now checks each recorded score against its band, checks the scores against the evidence store, and checks the certified compile status. It implements every compiler rejection reason, and REJECTED certificates verify (new test). Its shared use of the evaluator is stated in the paper and the code docstring. A score-tamper test is added to the certificate study. |
| W9 / Q4: "exact" holds only up to 16 undetermined leaves | **FIXED / ADDED** | The implementation bound is stated in the propositions. `exact_fallback.json` counts how often the fallback occurs (0 on both Boolean TEST sets) and how often exact and Kleene differ (very rare). The paper says the exact check rarely changes answers. |
| Q5: VL-32B baselines on the confirmatory data | **ADDED** (post-review, labelled) | VL-32B in-context (B0/B1/B1-c) and direct CoT runs on fixed subsets of Retail and Bool-V2, paired with V2 on the same questions. |
| W1: limited technical novelty | **ACKNOWLEDGED** | The novelty claim is restricted to the verified integration: semantics, certificates, versioning. The discussion and limitations say that the components are known, and that on flat definitions the method equals CHiLS with the true hierarchy. |
| W2: the new semantics adds no flat accuracy | **ACKNOWLEDGED** | Already stated (ablation). The exact-vs-Kleene count is added. |
| W6 / Q6: natural-language definitions are not handled | **UNRESOLVED** (scope) | Stated as a limitation: the method assumes the ontology is given in the formal fragment. Translating natural-language policies is left to future work. |
| W7: narrow scope (COCO vocabulary, synthetic Boolean templates, no user-authored ontologies) | **ACKNOWLEDGED** | User-authored ontologies remain BLOCKED: they need human participants. |
| W10 / Q9: the cost argument at LVIS scale | **ACKNOWLEDGED** | Measured costs are for COCO only. The cost section states the conditions under which the method is cheaper and where it is not. |
| W11: presentation (empty appendix headings, the "not run yet" cell, citations, references to V1) | **FIXED** | Appendix floats are fixed in place. The Open Images VL-32B cell is filled once the sharded run completes. Citations for COCO, LVIS, Open Images, WordNet, Qwen2.5(-VL), OWLv2 and the taxonomy are added. The NAACL build defines \ontov{} in-paper, so it is self-contained. |
| W12 / Q7: selective prediction | **ADDED** | Matched-coverage abstention comparison (post-review). |
| Q10: is V1 published? | **FIXED (text)** | It is not published. The NAACL build defines V1 inside the paper and depends on no unpublished material. |

## Reviewer 2 (mathematics, data, statistics)

| Point | Status | What changed |
|---|---|---|
| W1: H2-Bool is not the pre-registered test | **FIXED** | As for R1 W4. |
| W2: H3 cannot fail | **FIXED / ADDED** | As for R1 W3. |
| W3: Prop. 9 overstated, wrong at the boundary, missing from the proof document | **FIXED** | The proposition is restated for *strong Kleene*, with the tie condition `p ≠ 1 − t`. A scope paragraph explains the non-unate counterexample `a ∧ ¬a` and the asymmetric deployed band. P12 is added to `MATHEMATICAL_PROOFS_V2.md` with its proof. Every "special case" wording is replaced. |
| W4: certificate claims exceed the verifier | **FIXED** | As for R1 W8. "Minimal" is softened to "greedily minimised, locally minimal when no fallback occurs". |
| W5: Props. 5, 7 and 8(d) are conditional | **FIXED** | P5's bound is restated as leaf occurrences in `f` (|L(Q)| for flat concepts). P7 and P8(d) state the 16-leaf implementation bound. |
| W6: inaccurate descriptions of the protocol deviations | **FIXED** | Correction notes are appended to the protocol. "Frozen before any output existed" is replaced by "before any output was inspected" everywhere. The limitations list every deviation. |
| W7: H1 confounds semantics with extra evidence | **ADDED** | V2 on plain-margin-only evidence (no detector, no supervised calibrator), post-review. |
| W8: Retail validity (vacuous equivalence, missed mappings, conformance) | **ACKNOWLEDGED** | The limitations now state the conservative mapping, with verified examples (*Televisions*, *Kitchen Knives* have COCO classes but are unmapped), and the near-tautological equivalence. |
| W9: gold labels and the oracle analysis are partly circular | **ACKNOWLEDGED** | Gold is defined as the ontology's semantics over exhaustive labels. The oracle analysis is presented as a decomposition, not as independent evidence. |
| W10 / Q5: the high end of the band grid is bounded below by 0.5 | **UNRESOLVED (by design)** | The grid was pre-registered and is kept. A wider grid would have to be selected on DEV and confirmed on new data. |
| W11: text errors (CHiLS range, "B1-c lead", "exact member list", witness numbers, H2 claims, "frozen before output existed") | **FIXED** | Each is corrected. The CHiLS range macro now covers generated ontologies only. Witness numbers are given for both o1-Bool and Bool-V2. |
| Q2: DL encoding for Prop. 1 | **FIXED** | An encoding paragraph is added to the proof. |

## Follow-up on the meta-review (NAACL_META_REVIEW.md)

| Point | Status | What changed |
|---|---|---|
| N1: appendix tables missing from the NAACL PDF | **FIXED** | `table*[H]` is not valid in two-column mode. Tables are now top-placed wide floats, and each appendix subsection points to its tables. All 16 tables render, and the appendix stays two-column (ARR). |
| N2: "no truncation" claim vs 14 Bool-V2 VL-32B outputs | **FIXED** | The 14 outputs were re-generated with 2,048 tokens before the final run (overlay file; logged). The text now says truncated outputs were re-generated, not that none were truncated. |
| N3: "inside the family" | **FIXED** | It now reads: V1's band is one point of V2's search grid, but V2 evaluates with the exact value, so the two coincide only on unate formulas. |
| H3 still presented as a finding in the abstract and intro | **FIXED** | The abstract and intro call it a property that holds by construction. They also note that a trivial NO→UNKNOWN mapping avoids it, and give V2's own forced-pipeline reference (higher open accuracy). |
| Prop. 4(a) false under the band | **FIXED** | It is now an order statement (NO < UNKNOWN < YES) in the paper, the NAACL build and the proofs document. |
| Sequential bound for partial concepts | **FIXED** | The bound is the leaf occurrences in `f`; `|L(Q)|` only for flat OK concepts. |
| Prop. 6 untested | **FIXED** | New simulation test of the Fréchet/Boole bounds under independent, comonotone and disjoint false positives (17 tests in total). |
| "Independent verifier" wording; deleting score fields still verified | **FIXED** | The wording is now "verifier working from the raw definitions without the compiler; shares only the evaluator". With an evidence store, missing score or threshold fields now fail verification (test added). |
| "Exact compiled member list" for B1-c | **FIXED** | It is now described as the reasoner's compiled definition (member list or Boolean description). |
| Undisclosed lower bound of 0.5 on the band grid | **FIXED (disclosed)** | The grid is stated in the setup. |
| B2-32B band explanation cannot be checked | **ACKNOWLEDGED** | The text now says the band was not recorded and that the explanation is an interpretation. |
| Stray "(yes)", the −1.4 wording, the intro omitting the B2-32B loss, the appendix B.1 reference | **FIXED** | |
| No conformance metric; no natural-language definitions; no risk–coverage curves; novelty | **UNRESOLVED / ACKNOWLEDGED** | A matched-coverage comparison replaces the curves. Natural-language definitions and limited novelty are stated as limitations. |
