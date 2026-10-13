# NAACL (ARR) Meta-Review: Area Chair

**Submission:** "Answering Under User Ontologies with Verified Semantics: Certified, Versioned Compile-then-Verify Grounding" (GROUND-ONTO V2), revised version.

**Material read:**
- the two reviews (written on the earlier draft) and the authors' response;
- the revised NAACL build (`paper/FINAL_GROUND_V2_NAACL_SUBMISSION.pdf`, 13 pages, and its text extraction) and the full-length build.

**Material checked independently:**
- `results/TABLE_DATA/heldout.json`, `exact_fallback.json`, `certificates.json`, `chils.json`;
- `paper/v2_numbers.tex`;
- `experiments/manifests/CONFIRMATORY_PROTOCOL.md`;
- `code/ground_onto/certificate.py`, `code/evaluation/v2_heldout.py`;
- `methodology/MATHEMATICAL_PROOFS_V2.md`;
- `python3 -m pytest -q code/tests`: **16 passed** (5.2 s).

Line numbers ("l.") refer to the NAACL build's margin numbering.

---

## Summary

The paper answers yes/no visual questions under a user ontology written in a small formal fragment:
- object concepts are unions of COCO/LVIS leaves with add/remove edits;
- scene concepts are Boolean formulas over `has(C)`.

GROUND-ONTO V2 is training-free. It works in four steps:
1. it compiles each concept to its entailed leaf set or formula, with a status of OK, PARTIAL or REJECTED;
2. it bands calibrated per-leaf evidence (Qwen2.5-VL-7B margin plus OWLv2) into T/F/U;
3. it returns the supervaluation value: strong Kleene, plus enumeration for non-unate formulas with up to 16 undetermined leaves;
4. it attaches a certificate that a separate verifier re-checks.

A pre-registered confirmatory evaluation on fresh COCO val2014 images has three parts: a Google Product Taxonomy subset (Retail, closed and open readings), 40 held-out-template Boolean concepts (Bool-V2), and seeded edit streams.

**What the revision does.** It corrects the H2 Bool-V2 test to the pre-registered two-way bootstrap. Under that test, the accuracy lead over the 32B chain-of-thought (CoT) compiler is **no longer significant**: Holm p = 0.096, and H1-Retail also fails. The abstract and results now say so. The revision also:
- reframes H3 as holding by construction;
- adds post-review analyses: VL-32B baselines, plain-margin evidence, matched-coverage abstention and a Retail per-category breakdown;
- strengthens the certificate verifier;
- restates Proposition 9 and Proposition 5.

**What the confirmatory evidence now supports:**
- a clear accuracy win over in-context answering on synthetic Boolean definitions, with the 7B model (+13.8, two-way [+9.8, +18.3]) and with VL-32B (+7.1, two-way [+2.7, +11.9] on a fixed subset);
- formula correctness that holds by construction (40/40 vs 32/40);
- a tie or a loss on the real taxonomy against the strongest baselines;
- an open-reading property that holds by definition.

---

## Consensus strengths

1. **Exceptional transparency and reproducibility.** R2 reproduced `heldout.json` byte for byte. Every number I spot-checked in the revised text (about 45 values) matches `heldout.json` or the macros. Losses are reported in the abstract (the B2-32B loss on Retail, the H2 accuracy result, single-ontology cost, and the trained MLLM).
2. **A genuine confirmatory design.** It has:
   - fresh disjoint images;
   - a frozen protocol;
   - errata now *corrected* in the protocol file (`CONFIRMATORY_PROTOCOL.md` §"Corrections to earlier errata");
   - DEV-only selection;
   - two resampling units.

   The revision applies the protocol's own test even though this removes a headline claim. That is to the authors' credit.
3. **Coherent semantics.** One decision function serves accuracy, missing evidence, sequential evaluation and certificates. The strong-Kleene limits and the 16-leaf implementation bound are now stated.
4. **A useful diagnostic decomposition.** Perception and reasoning are separated (oracle leaves give 100%). The renaming intervention isolates name-attributable error.
5. **The baselines are serious and have improved.** They include 32B compilers on identical evidence, CHiLS-style rows, completed direct CoT and, new, VL-32B in-context and CoT rows on the confirmatory sets.

## Consensus weaknesses

1. **Limited technical novelty (R1 W1; R2 Excitement).** The components are classical: CHiLS given the true hierarchy, Kleene/supervaluation (certain answers), memoised recompilation, and certifying-algorithm-style checks. The authors now concede this. Exactness changes 1 and 3 TEST answers (`exact_fallback.json`).
2. **The empirical advantage is narrow.**
   - On the real taxonomy GROUND-ONTO V2 ties B2-32B-CoT (identical computation) and VL-32B B1-c (94.2 vs 94.6), and loses to B2-32B by 1.39 points (image CI [−2.51, −0.40]).
   - On Bool-V2 it ties the 32B-CoT compiler in accuracy.
   - The remaining wins are against in-context answering on author-designed nonce-name Boolean templates, and on a formula-correctness test that the deterministic compiler wins by construction.
3. **Definitional results are presented as findings.** H3 (0% unjustified NO) holds by construction. The revised body says so (l. 410–421), but the abstract (l. 050–053) and the intro findings (l. 115–117) still present it as a result.
4. **The setting assumes away the language problem.** The ontology must already be in the formal fragment. Translating natural-language definitions is out of scope (now an explicit limitation, l. 563–571). This matters for an NLP venue.
5. **Narrow ecological validity.** The vocabulary is COCO-80. The Retail mapping is conservative and small (25 concepts, about 3.8 leaves each). There are no user-authored ontologies and no user study.

---

## Point-by-point resolution check

Status key:
- **Fixed**: verified in the text or code.
- **Partial**: some sub-points fixed, others not.
- **Acknowledged**: stated as a limitation, not changed.
- **Not addressed**.

### Reviewer 1

| R1 point | Status (my verification) | Evidence |
|---|---|---|
| W1 novelty | **Acknowledged** | Related Work l. 504–508 concedes CHiLS. The positioning is unchanged otherwise. The missing prior work (certain answers, Imieliński & Lipski / Libkin; certifying algorithms, McConnell et al.; knowledge compilation, Darwiche & Marquis) is **still not cited**. "Our certificates follow that pattern [proof-carrying code]" (l. 529–531) remains, although the verifier needs the full decision store. |
| W2 no accuracy gain from the new rule | **Acknowledged** | l. 464–467 and l. 581–588. Exact ≠ Kleene on 1 / 3 TEST questions is stated (l. 252–254), matching `exact_fallback.json`. |
| W3 H3 is a tautology; baselines cannot abstain | **Partial** | The body is fixed. l. 410–421 says "holds by construction", and Table 2 adds NO→UNKNOWN reference rows (B1-c 91.6 open accuracy; B2-32B-CoT 93.5), matching `open_reading_H3`. Still open: (i) the abstract l. 050–053 and the intro l. 115–117 present H3 as a finding with no "by construction" qualifier; (ii) H3 stays in the Holm family with "p = 0.0005" (l. 408–409); (iii) the text omits that GROUND's *own* forced pipeline with NO read as UNKNOWN (93.5%) beats GROUND's open mode (89.9%). That undercuts l. 417–421 ("makes it from the ontology's own status"). |
| W4 H2-Bool test departed from protocol | **Fixed** | `heldout.json → preregistered`: two-way p = 0.0572, Holm 0.096 for both H2-Bool accuracy and H1-Retail. The text reports this at l. 039–043, 110–112, 376–380, 386–389 and in the Conclusion l. 541–543, and logs the deviation at l. 635–641 and in the protocol. "edges out", "small but consistent" and "p = 0.0004" are gone from both builds (grep). Residual: the formula-correctness "hold" (40/40 vs 32/40, p = 0.0005, l. 380–382) is won by construction by a deterministic compiler, and the text does not say so. |
| W5 Retail ties or loses; degenerate TOST; B2-32B advantage | **Partial** | The abstract now states the B2-32B loss and that the B1-c lead is not significant (l. 044–049). The Limitations call the equivalence "nearly by construction" (l. 610–615). The per-category claim "12 of the 25" is verified (B2-32B better on 12, worse on 3). But the explanation "points to its separately selected band" (l. 436–439) is **not verifiable**: `v2_heldout.py` (l. 127–135) selects the compiler's band but `heldout.json` does not record it. The intro findings (l. 113–114) still omit the loss. |
| W6 weak or straw-man baselines; NL definitions | **Partial** | VL-32B B0/B1/B1-c/direct CoT added (`vl32b_subset`, numbers verified: Bool-V2 B1-c 86.2 vs 93.3, two-way [+2.70, +11.90]; Retail 94.2 vs 94.6). NL definitions: unresolved, stated as scope (l. 563–571). |
| W7 narrow scope | **Acknowledged** | l. 547–562, 572–580, 616–621. |
| W8 verifier not independent; thresholds unchecked | **Fixed (mostly)** | `certificate.py`: `_rec_consistent` checks the score against the band and against the evidence store; `compile_status` is checked; `_expand` implements every rejection reason; `test_rejected_certificates_verify_for_every_reason` and `test_certificate_checks_score_against_band` pass; `certificates.json` reports score-tamper detection (e.g. 2477/2477 Bool-V2). Residuals: (i) `_rec_consistent` returns True whenever `score` or `threshold` is None, so **deleting** those fields from a witness evades the score check; (ii) UNKNOWN is still verified by recomputing `eval3` over the full store; (iii) the abstract (l. 015–017) and intro (l. 083–085) still say "independent verifier", although l. 211–213 concede the shared evaluator; (iv) none of the 7,110 verified certificates is REJECTED. |
| W9 "exact" only up to 16 leaves | **Fixed** | l. 248–254; Prop. 7 l. 959–970; `exact_fallback.json` (fallback 0/0). |
| W10 narrow cost argument | **Acknowledged** | No break-even as a function of \|V\|, questions and versions; no LVIS cold-cache measurement. |
| W11 presentation | **Not addressed, and worse in the NAACL build** | See New issue N1: **10 of the 11 appendix tables are absent from the PDF**. Also still present: B.6 is an empty heading (l. 1076); "275 TEST images for Retail, out of 200 DEV and 400 TEST" (l. 304–306) is unchanged; "V1 reported 59.5%" (l. 444) remains; GQA/MuSLR losses are claimed in the Limitations (l. 655–657) with no supporting table; proposition numbering is inconsistent with the proofs file (paper Prop. 9 = proofs P12; paper complexity = proofs P9). Fixed: "not run yet" cells, dataset and tool citations, "B1-c lead" wording (l. 386), and an in-paper definition of V1 (l. 140–150). |
| W12 selective prediction | **Partial** | A single matched-coverage point was added (Bool-V2 81.2 vs 93.9; Retail 93.9 vs 94.1; verified in `selective_matched`). There are no risk–coverage curves. The Retail result shows UNKNOWN is *no better* than confidence abstention. |
| Minor: B2 unparsed formulas scored NO | **Not addressed in NAACL** | Table 1 shows B2-7B at 58.6% (FNR 81.8%) without explanation (14/64 parsed). |
| Minor: tanesaq regeneration in main text | **Fixed** | Limitations l. 633. |

### Reviewer 2

| R2 point | Status (my verification) | Evidence |
|---|---|---|
| W1 H2-Bool not the pre-registered test | **Fixed** | As R1 W4. Holm family: raw p = (1e-4, 1e-4, 1e-4, 0.048, 0.0572), giving Holm (0.0005 ×3, 0.096, 0.096); I recomputed this by hand. H1-Retail uses the image-clustered p, which **is** what the protocol specifies for H1 (protocol l. 29), so that is correct. Not disclosed: 16 of 23 net discordant questions come from one concept (`losaveth`). |
| W2 H3 cannot fail | **Partial** | As R1 W3. |
| W3 Prop. 9 overstated, wrong at the boundary, missing proof | **Partial** | (b) The boundary is fixed: "Suppose no leaf probability equals 1−t" (l. 996–997, and proofs P12). The proof's negation step now uses p ≠ 1−t. (d) The proof was added to `MATHEMATICAL_PROOFS_V2.md` as P12, but the numbering still differs from the paper (Prop. 9). (a) and (c) are **not fully fixed**. The scope paragraph gives the non-unate counterexample a ∧ ¬a (l. 1003–1005) and then concludes "V1's rule therefore lies inside the family V2 searches over" (l. 1011–1012). That contradicts the counterexample, because V2 always evaluates exactly and never uses Kleene, so V1's rule is a member of V2's family only on unate formulas. The abstract (l. 021–024, "inside the family the new semantics selects from") and the contributions (l. 091–093) keep the overstatement. The "1974/1974 agree" check (l. 1008) is on o1-Bool only. Bool-V2 TEST has 922 non-unate questions and is not checked. |
| W4 certificate claims exceed the verifier | **Fixed (mostly)** | As R1 W8. "Minimal" is softened in the NAACL build (l. 201–203), but the full-length build still says "a minimal witness" (contributions). |
| W5 Props. 5, 7, 8(d) conditional; monotonicity; Prop. 6; Prop. 1 encoding | **Partial** | **Fixed:** the Prop. 5 bound in the appendix (l. 930–935); Props. 7 and 8(d) bound (l. 959–964); the Prop. 1 encoding (l. 864–870). **Not fixed:** (i) the main-text Sequential bullet (l. 267–270) still says look-ups are bounded by "\|L(Q)\| for flat concepts". R2's CE3 counterexample is a *flat partial* concept (2 look-ups, \|L(Q)\| = 1), i.e. exactly the Retail-open case. (ii) `MATHEMATICAL_PROOFS_V2.md` P9 still states "Sequential decision: at most \|L(Q)\| leaf evaluations", so the proofs file contradicts its own corrected P5. (iii) The **monotonicity bullet is unchanged**: "Flat concepts (U): raising a leaf probability can only turn NO into YES" (l. 240–241; appendix Prop. 4(a), l. 910–914). It is false for the deployed band (τ_lo = 0.2169 < τ_hi = 0.5: NO → UNKNOWN). The proof ("max is non-decreasing") is about the max rule, as the proofs file says, but the paper does not restrict it. (iv) Prop. 6's conditioning issue is unchanged (l. 939–945); the response does not mention it, and Prop. 6 has no property test despite "each statement is checked by a randomised property test" (l. 219–221, 843–846). |
| W6 protocol-deviation descriptions | **Fixed** | Protocol corrections appended (protocol l. 52–62). "frozen before any output existed" is replaced by "…was inspected" everywhere (l. 024–026, 096–097, 353–355, 626–627; grep finds no remaining "existed" in either build). |
| W7 H1 confounds semantics with evidence | **Partial (good addition)** | Plain-margin-only row: Bool-V2 91.6 vs B1-c 78.8; Retail 92.6 (verified). This shows that most of the H1 gain does not need the detector or calibrator. The mirror row (B1-c given the calibrated per-leaf probabilities) was not run. "Exact member list" is fixed in the abstract (l. 031–033, "a natural-language formula") but **not in the Methods**: "B1-c: the exact compiled member list in context" (l. 339). |
| W8 Retail validity | **Acknowledged** | The mapping is conservative (l. 603–609) and the equivalence is nearly by construction (l. 610–615). No conformance metric was added. Ethics l. 685–686 still says "used without modification". |
| W9 gold and oracle circularity | **Partial** | Gold is defined (l. 329–331), but "every remaining error is therefore a perception error" (l. 230–232, 458–460) is still presented as a finding, not as true by construction. |
| W10 hi grid bound at 0.5; DEV/TEST non-unate mismatch; floored p; denominators | **Not addressed** | hi = 0.5 at the grid boundary on both benchmarks (`v2_rule`) is not disclosed. The DEV/TEST non-unate imbalance is not disclosed. p-values are still printed as "0.0005" (5 × 1e-4 resolution floor). The abstract still sets 92.6% (full TEST) beside 69.0% (788-question subset), while the same bullet uses the subset figure 93.3% for VL-32B (l. 030–037). |
| W11 text errors | **Mostly fixed** | CHiLS range fixed: "30.7–36.0" on generated ontologies (l. 448–451), verified against `chils.json` (o1 35.95, o2 30.71). Witness numbers given for both benchmarks (l. 470–472, verified against `certificates.json`: 6.81/18.08 and 6.16/16.66). H2 claims and "inspected" fixed. Not fixed: "exact member list" (l. 339). |
| Q2 DL encoding | **Fixed** | l. 864–870. |

---

## New issues found

**N1 (major, presentation and build): 10 of the 11 appendix tables are missing from the NAACL PDF.**
- **Where.** `paper/naacl/main.tex` l. 54–72 places every appendix table as `table*` with `[H]`. In the compiled `FINAL_GROUND_V2_NAACL_SUBMISSION.pdf` (13 pages), only Table 1, Table 2 and Table 11 (the single-column cost table) render.
- **Which tables.** None of these captions occurs anywhere in the PDF: Retail-CLOSED (Table 3), Retail-open, VL-32B, direct-CoT audit, CHiLS, component replacement, certificates, edits, calibration, trained MLLM, V1 historical, renaming.
- **What the reader sees.**
  - Table numbering jumps from 2 to 11.
  - Appendix B.1–B.3 (l. 1061–1064) and B.6 (l. 1076) are empty headings.
  - The main text points into these empty sections (e.g. "appendix B.3", l. 592; "appendix B.4", l. 601; "appendix B.5", l. 657).
  - The Retail-closed result, the paper's only real-ontology accuracy benchmark, has **no table** in the submitted PDF.
- **Response is inaccurate here.** The response's claim "Appendix floats are fixed in place" is false for this build. The full-length build does contain the tables.

**N2 (moderate, claim versus data): VL-32B direct CoT on Bool-V2 is truncated.**
- **The claim.** Contributions (l. 101–104) claim "direct multimodal chain-of-thought with no truncation".
- **The data.** `heldout.json → Bool-V2.direct_cot_vl32b_meta.at_1024 = 14` of 788 outputs reached the 1,024-token cap.
- **Disclosure.** This is not disclosed in either build. The full-length build even states "Direct-CoT VL-32B outputs are complete (no truncation)" for the historical audit.
- **Effect.** It affects the 82.4% row (l. 433–434).

**N3 (moderate, internal contradiction): Proposition 9's scope.**
- **The contradiction.** l. 1003–1005 gives a counterexample where V1 and the exact value differ. l. 1011–1012 then concludes that V1 "lies inside the family V2 searches over".
- **Where it propagates.** The same claim is in the abstract (l. 021–024) and the contributions (l. 091–093).
- **What can be supported.** "V1's rule is banded *strong Kleene* with a symmetric band; V2 differs from it in using the exact value (and they coincide on unate formulas)."

**N4 (minor, wrong cross-reference).**
- **The broken reference.** Limitations l. 584 cites "appendix B.1" for o1-Bool's fuzzy-rule comparison. In the NAACL build, `\label{sec:boolinc}` is attached to "B.1 Retail and the open reading" (`naacl/main.tex` l. 53). That reuses the full-length label for a different section, and B.1 contains nothing about o1-Bool.

**N5 (minor, macro or rendering glitch).**
- **Where.** l. 473–474: "incremental recompilation equals full recompilation (yes)".

**N6 (minor, sign and wording).**
- **Where.** Abstract l. 045–047: "a 32B compiler without chain-of-thought is more accurate (by −1.4 points against GROUND-ONTOV2)". "More accurate by −1.4" reads as a contradiction.
- **Fix.** "is 1.4 points more accurate".

**N7 (minor, inconsistency across abstract, intro and methods).**
- **Inconsistent descriptions of B1-c.** The abstract calls B1-c "a natural-language formula" (l. 031–033), while the Methods call it "the exact compiled member list" (l. 339).
- **Inconsistent reporting of the Retail loss.** The abstract reports the B2-32B Retail loss (l. 044–047); the intro findings (l. 113–114) do not.

**N8 (minor, unverified explanation).**
- **The claim.** "This points to its separately selected band" (l. 436–439).
- **Why it cannot be checked.** The selected (lo, hi, policy) of the B2-32B pipeline is not written to `heldout.json`. This should be reported, or the sentence weakened.

**N9 (minor, proofs file versus paper).**
- **P9 bound.** `MATHEMATICAL_PROOFS_V2.md` P9 keeps the refuted "Sequential decision: at most |L(Q)| leaf evaluations".
- **Complexity bound.** P9 gives an upper bound of `O(|E| + Σ|L(Q)|·d̄)`, while the paper states Θ(|E| + Σ|L(Q)|) as the cost (l. 278–279, 1045–1047). The paper's Θ is only the lower bound in the proofs file.

No number in the NAACL text disagreed with `heldout.json`. I checked:
- Bool-V2: 92.63 / 78.79 / 91.78 / +0.86 [+0.52, +1.22] [+0.00, +2.47] / Holm 0.096 / 40 vs 32 / 51/64;
- Retail: 93.55 / 91.58 / +1.96 / −1.39 / 87.58;
- the open reading: 0.0 / 89.9 / 80.9 / 46.2–53.6 / 91.6;
- VL-32B: 86.2 / 93.3 / [+2.7, +11.9] / 82.4 / 94.2 vs 94.6;
- plain margin: 91.6;
- matched coverage: 81.2 / 93.9 / 93.9 / 94.1;
- determinate rates: 92.2 / 94.5;
- the "12 of 25" categories;
- exact/fallback counts: 1, 3, 0, 0;
- 7,110 certificates;
- 16 tests.

**8-page rule and format (verified on the PDF).**
- **Length.** The main text runs from p. 1 to p. 7. The Conclusion (l. 536–545) ends on p. 7, within the 8-page limit. About one page is unused, so the Retail table could move into the main text.
- **Limitations.** It is present and placed directly after the Conclusion (l. 546, p. 7–8), before Ethics (p. 8) and the References (p. 9). It introduces no new numbers.
- **Anonymity.** The author line reads "Anonymous ACL submission" and the PDF metadata author field is empty. I found no names, paths or non-anonymous links. Two mild points:
  - "An independent review found…" (l. 635) and the "post-review" row labels reveal the review history. That is acceptable for an ARR resubmission, but the wording should be neutral.
  - The paper builds on "V1" and a "trained GROUND MLLM". If either is public under that name, anonymity is at risk. The authors state that V1 is unpublished.

---

## Recommendation

**Findings (not Main).** Expected overall score range: **2.5–3.0**, with Soundness 3–3.5 and Excitement 2–2.5.

**Why not Reject.** The revision resolves the most serious soundness problems, and does so honestly:
- the pre-registered H2 test is now applied as written, and the authors accept the loss of a headline claim;
- the verifier now checks scores, bands, status and every rejection reason;
- Proposition 9's boundary is fixed and proved;
- the protocol errata are corrected.

The reporting standard is well above the venue norm. The core numbers reproduce exactly. The remaining claims are mostly correct as stated.

**Why not Main.**
- **What survives under the pre-registered tests.** (i) GROUND-ONTO V2 beats in-context answering on synthetic Boolean templates, robustly, including against VL-32B. (ii) Formula correctness, which a deterministic compiler wins by construction. (iii) An open-reading property that is true by definition.
- **The real taxonomy.** GROUND-ONTO V2 ties or loses to the strongest baselines.
- **Novelty.** It lies in the integration of known components. Exactness changes almost no answers.
- **The language problem.** Turning natural-language definitions into the fragment, the part closest to NAACL's interests, is out of scope.

**Condition.** The Findings recommendation assumes the camera-ready fixes N1 (the missing appendix tables), N2 and N3. As submitted, the NAACL PDF does not show the Retail table that backs one of its two real-data claims.

---

## What would most raise the paper's quality

1. **Fix the NAACL build (N1).** Use `table*[t]` or `[p]`, or single-column tables. Move the Retail-closed table into the unused main-text page. Then re-verify every caption in the PDF. This is cheap, and it is currently the most damaging defect.
2. **Correct the remaining overclaims:**
   - Prop. 9 "inside the family" (abstract, contributions, l. 1011);
   - "independent verifier" (abstract and intro), changed to "a verifier that re-derives the formula independently of the compiler";
   - "no truncation" for VL-32B CoT (disclose 14/788 at the cap, or re-generate);
   - the flat monotonicity bullet (restrict it to the max rule or to forced mode, or state NO → UNKNOWN under a band);
   - the main-text sequential bound for partial concepts;
   - the "by construction" qualifiers for H3 and for formula correctness in the abstract and intro.
3. **Add a natural-language-definition setting.** Use an LLM translator into the fragment, followed by GROUND-ONTO V2's verified pipeline, and compare end to end with B2 and VL-32B in-context. This is the single change most likely to raise excitement at an NLP venue. It would also test whether the validating compiler's REJECTED and PARTIAL statuses catch translation errors.
4. **Make UNKNOWN falsifiable.** Report full risk–coverage curves against confidence-abstaining B1-c and B2 on both benchmarks, and against "NO → UNKNOWN on PARTIAL" applied to every baseline. Explain why GROUND's forced pipeline with NO read as UNKNOWN (93.5) beats its own open mode (89.9).
5. **Strengthen ecological validity.** Extend Retail with a complete taxonomy-to-COCO/LVIS mapping, fixing the ten missed members R2 found. Add a conformance metric (agreement with gold under fixed leaf decisions) and report each pipeline's selected band. Ideally, add one user-written task ontology.
6. **Positioning.** Cite and engage:
   - certain-answer semantics (Imieliński & Lipski 1984; Libkin 2016);
   - certifying algorithms (McConnell et al. 2011);
   - knowledge compilation (Darwiche & Marquis 2002), which also removes the 16-leaf cap;
   - Holm, TOST and the bootstrap.

   Also align the proposition numbering between the paper and `MATHEMATICAL_PROOFS_V2.md`, and fix that file's P9 sequential bound.
