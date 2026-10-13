# NAACL (ARR) Review — Reviewer 1

**Submission:** "Answering Under User Ontologies with Verified Semantics: Certified, Versioned Compile-then-Verify Grounding" (GROUND-ONTO V2)
**Reviewer focus:** novelty, significance, positioning (plus any serious soundness issue found)
**Material reviewed:** the 14-page NAACL build (main text, Limitations, Ethics, appendix; text extraction `GROUND_V2_naacl_review_draft.txt`), the full-length draft, and the released code and result JSON under `GROUND_V2/` (`code/ground_onto/*`, `code/evaluation/v2_heldout.py`, `results/TABLE_DATA/heldout.json`, `m4_directcot.json`, `experiments/manifests/CONFIRMATORY_PROTOCOL.md`, `analysis/REVIEWER_WEAKNESS_V2.md`).
**Checks I ran myself:** `pytest code/tests` (14 passed). I also wrote two short read-only scripts that reuse the calibrator and decision code of `v2_heldout.py` on the shipped fresh evidence. They measure (a) how often exact supervaluation differs from plain strong Kleene on Bool-V2 and (b) whether the 16-leaf enumeration cap is ever reached on Bool-V2 TEST. The results are cited below as "reviewer check".

---

## Paper summary

The paper studies yes/no questions about an image, such as "is there a Q in this image?", where the meaning of Q comes from a user ontology rather than from what the model knows about the name. The ontology language is a small fragment:
- **object concepts** are unions of leaf classes (80 COCO or 866 LVIS classes, assumed pairwise disjoint), with optional add/remove edits;
- **scene concepts** are Boolean formulas over `has(C)`.

GROUND-ONTO V2 is a training-free pipeline with four steps:
1. It compiles each concept to its entailed leaf set or a leaf-level formula, with status OK, PARTIAL or REJECTED.
2. It computes a calibrated per-leaf probability from a Qwen2.5-VL-7B yes/no margin plus an OWLv2 score, and turns it into a T/F/U leaf decision using a band chosen on DEV.
3. It returns the supervaluation value over all completions of the U leaves. This is strong Kleene when the formula is unate; otherwise it enumerates up to 16 undetermined leaves.
4. It attaches a certificate that a separate verifier re-checks: a minimised witness for YES/NO, two disagreeing completions for UNKNOWN.

Recompilation after an edit is incremental, and per-leaf visual evidence is cached across ontology versions. Eleven propositions are stated and checked by randomised property tests.

The evaluation has two parts:
- **Historical benchmarks** inherited from a prior version ("V1").
- **A confirmatory set**, frozen before any output existed, on fresh COCO val2014 images:
  - Retail: 25 Google Product Taxonomy nodes mapped to 36 COCO classes, scored under a closed reading and an open reading;
  - Bool-V2: 40 TEST scene concepts built from 5 held-out templates;
  - seeded edit streams.

Headline results:
- On Bool-V2, 92.6% versus 78.8% for in-context answering with the exact compiled definition (B1-c), and 91.8% for a 32B chain-of-thought (CoT) compiler that uses the same evidence.
- On Retail-closed, the system gives answers identical to the 32B-CoT compiler.
- Under the open reading, it gives 0% unjustified NO answers, against 46–54% for forced-binary methods.
- All 7,110 certificates verify, and incremental recompilation equals full recompilation.

The paper reports its losses openly: single-ontology cost, no gain in forced flat accuracy, and the trained GROUND MLLM.

---

## Strengths

1. **Honest, unusually complete reporting.** The paper reports results that go against it:
   - the banded V2 rule does not improve forced flat accuracy, and is below V1's fuzzy rule on o1-Bool;
   - in-context answering is 3.5× cheaper for a single ontology (Table 10: 0.25 s vs 0.88 s);
   - the 32B compiler gives identical answers on Retail;
   - a plain 32B compiler is *more* accurate on Retail (Table 3);
   - the trained GROUND MLLM loses on CHAIR and AMBER.

   This is rare and valuable.
2. **A real confirmatory design.** It has fresh images disjoint from all earlier splits, a protocol frozen with written hypotheses and an erratum log (LVIS overlap, the Bool-V2 definition/gold mismatch, one early aggregate exposure, the `re` crash), DEV-only selection of thresholds and bands, and intervals with two resampling units (images, and images × categories). The two-way intervals are reported even where they hurt the claims.
3. **The V1 formal statements are now correct.** The old monotonicity statement is replaced by three correct ones. The complexity bound now includes the output-size term. Kleene's incompleteness is stated with a counterexample. "REJECTED ≠ inconsistent" is made explicit. The property tests exist and pass: I ran 14 of 14.
4. **A clean separation of perception from reasoning.** With oracle leaf labels the reasoner scores 100% (Table 7), so the remaining error is attributable to leaf perception. This is a useful diagnostic framing for neuro-symbolic VQA.
5. **The renaming intervention (V1, retained, Table 14)** is a good counterfactual design for name-attributable error. It shows that in-context methods lose 23–30 points under misleading names.
6. **Proposition 9** (V1's Gödel min/max threshold equals banded Kleene accepting {T, U}) is a neat, correct observation. It explains what V1's fuzzy rule actually did.

---

## Weaknesses

### W1. Limited technical novelty: the core mechanism is CHiLS plus textbook three-valued logic plus memoised recompilation
- **Flat concepts.**
  - The decision is the maximum over compiled leaves, which is CHiLS (Novack et al., 2023) given the true hierarchy. The paper's own table shows this directly. On Retail-closed (Table 3), "CHiLS (compiled leaves)" has *exactly* the V1-rule numbers (93.63 / 2.78 / 9.97), and V2 differs from it by −0.08 [−0.25, +0.00].
  - With the DEV-selected policy U→YES (heldout.json: `lo=0.2169, hi=0.5, u_policy=YES`), V2's forced answer on a flat concept is `1[max p > 0.2169]`, i.e. a single threshold.
- **Boolean concepts.**
  - Supervaluation over completions of unknown atoms is the classical *certain-answers* semantics for incomplete information (Imieliński & Lipski 1984; Libkin 2016). Strong Kleene being sound, and complete on unate formulas, are textbook facts.
  - The exactness layer barely matters in practice. Reviewer check: exact supervaluation and plain strong Kleene disagree on **3 of 3,942** Bool-V2 DEV+TEST questions.
- **Compilation.** Over a disjoint leaf vocabulary with unions and add/remove edits, this is reachability on an acyclic definition graph. Proposition 1 is correct but elementary.
- **Incremental compilation.** Recompiling the reverse-dependency closure is standard memoisation. Proposition 10's proof is two lines.
- **Certificates.** These are certifying-algorithm checks (McConnell et al., 2011) and sufficient-reason / prime-implicant explanations (Darwiche & Hirth, 2020) applied to a propositional formula.

The authors' own tracker (`analysis/REVIEWER_WEAKNESS_V2.md`, M1 "Remaining risk") acknowledges that "the components are individually known". I agree with that self-assessment. The contribution is specifying and coupling these pieces, which is worth something but is incremental for a main-track NLP venue.

### W2. The new semantics adds no accuracy, so the contribution reduces to UNKNOWN on partial concepts, which is true by construction
- **No accuracy gain from the new rule:**
  - Bool-V2 (Table 1): V2 vs V1 rule is +0.37, 95% CI [−0.45, +1.17] over images and [−0.94, +1.67] over images × categories;
  - Retail-closed (Table 3): −0.08;
  - historical flat benchmarks: −0.58 to +0.03 (§5.3);
  - o1-Bool: below the V1 fuzzy rule (Limitations).
- **Where V2 differs observably, the difference is definitional.** The only observable difference is UNKNOWN, which appears in only two places:
  - roughly 5–8% of questions (determinate rate 92.2–94.5%), where it is mapped back to YES for scoring;
  - the open reading (W3).

### W3. H3 (open reading, "0% unjustified NO") is a tautology, and the baselines are denied the abstention option
- **How the open reading is built.** In `v2_heldout.py` (open-reading block), an external name `"unmapped product types of {k}"` is appended to *every* Retail concept, which makes all 25 concepts PARTIAL.
- **0% follows from the paper's own proposition.** Proposition 7 states that "a partial concept without a positive witness is never NO", so 0% unjustified NO follows from the definitions, not from the data.
- **The baselines cannot abstain.** Every baseline is scored "forced binary": none is given an UNKNOWN option or told that NO is inadmissible. The trivial rule "replace NO by UNKNOWN for partial concepts" applied to *any* baseline also gives 0%.
- **The comparison is uninformative as stated.** "46.2–53.6% unjustified NO (p = 0.0004)" is a pre-registered hypothesis test of a definition. It should not appear in the abstract as an empirical finding.
- **Abstention has a cost that is not discussed.** YES recall drops from 90.0% (forced) to 80.9% (open), because band-U leaves become UNKNOWN rather than YES (Table 2).

### W4. The H2 Bool-V2 superiority test departs from the frozen protocol in GROUND's favour
- **What the protocol specifies.** `CONFIRMATORY_PROTOCOL.md` fixes H2 on Bool-V2 as "superiority … in accuracy (**two-way bootstrap**)".
- **What the code computes.** `v2_heldout.py` line 240 enters the **image-only** bootstrap p-value (`r["p_img"]`) into the Holm family. That p-value is 0.0001 raw and 0.0004 after Holm.
- **What the pre-registered test gives.** The pre-registered two-way 95% interval is **[+0.00, +2.47]** (Table 1). Its lower endpoint is at zero, so the two-sided two-way bootstrap p-value is at least about 0.05. After Holm, H2-Bool would then very likely *not* be significant.
- **Consequence.** The abstract ("edges out a 32B chain-of-thought compiler") and §5.1 ("small but consistent", p = 0.0004) overstate a +0.86-point difference. That difference is driven by 13 of 64 imperfect LLM-written formulas; note that the 51/64 count includes DEV concepts.
- **The formula-correctness half of H2 is trivially won.** The deterministic compiler is exact by construction.

### W5. Retail-closed: the system ties or loses to the strongest baselines, and the equivalence test is degenerate
- **The 32B-CoT tie is degenerate.** The 32B-CoT compiler's answers are byte-identical, with Δ = 0 and CI [0, 0], so the TOST "equivalence within ±1" adds nothing beyond "same leaf sets".
- **A plain 32B compiler wins.** B2-32B without CoT is **+1.39 points better** than GROUND-ONTO V2 (CI over images [−2.51, −0.40], which excludes zero).
- **The lead over B1-c is fragile.** The +1.96 lead over in-context B1-c loses significance under category resampling, with CI [−1.17, +5.33].
- **The abstract omits the B2-32B loss.** It mentions only that "that compiler gives identical answers".
- **The B2-32B result needs explaining.** B2-32B compiles one category *differently from the taxonomy*, yet scores higher against gold derived *from the taxonomy*. This implies that accuracy is dominated by per-leaf perception noise on a few COCO classes, not by fidelity to the definition. This undercuts the paper's thesis that following the ontology exactly is what matters. A per-category breakdown is needed.

### W6. The setting assumes the hard (language) part away, so the comparison set is partly a straw man for an NLP venue
- **Exact compilation is easy in this setting.** The user ontology arrives already written in the formal fragment, where exact compilation is a graph traversal.
- **The B2 baselines solve a problem nobody has.** They ask an LLM to translate an already-formal ontology. They measure LLM transcription errors, a problem that does not arise in practice when the ontology is formal.
- **The realistic problem is out of scope.** The realistic NLP problem, turning natural-language category definitions, policies or product descriptions into the fragment, is not addressed, and that is exactly where an LLM compiler would be needed.
- **The in-context baselines are weak:**
  - B1/B1-c on Bool-V2 use a 7B model, no CoT, and a single yes/no logit for formulas with up to 38 leaves, double negations and negated conjunctions;
  - direct CoT on the confirmatory sets is 7B only, on subsets (n = 788/793), with no interval;
  - no VL-32B (or stronger) in-context or CoT baseline is run on Retail or Bool-V2, although VL-32B B1-c *timings* appear in Table 10.
- **The best comparison is missing.** The most informative comparison would be a strong MLLM that receives the compiled formula and per-leaf questions, i.e. a VisProg/ViperGPT-style program over the same detectors. In this setting that is essentially B2, which ties.

### W7. Narrow scope and limited ecological validity
- **Vocabulary.** All confirmatory evidence is over the 80 COCO classes.
- **Retail.** Retail concepts average 3.8 formula leaves (Table 8), and only 9/25 even differ from a name-only CHiLS expansion.
- **Bool-V2.** Bool-V2 is synthetic: nonce names (e.g. `tanesaq`, `zuzumox`) and author-designed templates chosen to stress logic, such as double negation and negated conjunction.
- **Edit streams.** Edit streams are seeded, because the real taxonomy history has no groundable edits.
- **Excluded constructs.** Attributes, relations, counting and object-level conjunction are REJECTED, yet these are what real user categories usually involve ("stainless kitchen appliances", "a person holding a knife").
- **No user-authored ontology and no user study** (acknowledged).
- **Overall.** Significance for deployed systems is therefore asserted rather than shown.

### W8. Certificates: the verifier is not independent, and the 100% verification rate is uninformative
- **The verifier shares the evaluator.** `certificate.py` line 23 imports `eval_formula` and `eval3` from `decide.py`. Only the leaf *expansion* is re-implemented, so a bug in the evaluator is shared by producer and checker. The phrase "independent verifier" (abstract, §2) is therefore overstated.
- **Thresholds are not checked.** `verify()` (lines 98–106) checks recorded decisions against the full decision store `dec`, which is passed in and trusted. It never checks score against threshold: the `tau` argument is unused, although the module docstring and §2 say each witness carries "its score and threshold" and is re-checked.
- **UNKNOWN verification is recomputation.** For UNKNOWN, the verifier re-runs `eval3` on the full store. This is recomputation, not certificate checking in the proof-carrying-code sense, where the checker needs only the certificate.
- **100% is expected.** Given the shared evaluator and recomputation, 7,110/7,110 verified is the expected outcome and carries little evidential weight.
- **Usefulness is untested.** No experiment shows that certificates help a user or auditor (e.g. error localisation or audit time).

### W9. The "exact" (U) claim holds only up to 16 undetermined leaves
- **The code falls back silently.** `decide.py` line 68 falls back to strong Kleene, which is sound but incomplete, when more than 16 leaves are undetermined.
- **The statements are made without that condition.** §3 and Proposition 7 state "UNKNOWN exactly when two completions disagree" as unconditional (U).
- **Empirical impact is nil.** Reviewer check: 12 of the 40 Bool-V2 TEST concepts are non-unate, with up to 38 literals, but the cap was never reached on TEST (0 of 2,688 questions). So this is a statement-precision issue, not an empirical one.
- **Fix.** Either condition the statement on u ≤ 16, or use a SAT/BDD check; the latter is cheap here.

### W10. The cost argument is narrow
- **Where it loses.** For one ontology, GROUND-ONTO is 3.5× slower than B1-c, and it reaches parity only at five ontologies × 10 questions (Table 10: W3, 1.68 s vs 1.78 s).
- **Where it wins.** The win is at 30 versions × 10 questions. There the warm cost (0.001 s) is a cache lookup of 80 precomputed leaf scores, and a cold 80-leaf pass costs 2.67 s per image.
- **Vocabulary scaling is unmeasured.** Cost scales with vocabulary size; with 866 LVIS leaves, a cold pass would be roughly 10× larger.
- **The measurement is thin.** Timings come from 20 images on a GPU shared with other jobs (tracker M8).
- **Fix.** The paper should give the break-even point explicitly as a function of |V|, the number of questions and the number of versions.

### W11. Presentation and positioning problems that a camera-ready could not fully fix
- **Empty or orphaned appendix sections:**
  - Appendix A ("Full statements and proofs") is an empty heading, immediately followed by Appendix B;
  - C.1, C.2, C.3 and C.5 are empty headings, and Tables 3–14 float without text;
  - Table 5 contains a "**not run yet**" cell (Open Images, VL-32B).
- **Not self-contained, and an anonymity risk:**
  - the paper relies on "V1" throughout ("V1's three error notions" are "kept" but never defined in the main text; "V1 reported 59.5%"; "V1's fuzzy rule");
  - a reader cannot evaluate this without the prior paper, and if V1 is a public paper, this framing breaks anonymity. It should be cited in the third person or the needed content made self-contained.
- **Out of scope:** the trained GROUND MLLM (Table 12, C.4, abstract) is unrelated to every V2 result and distracts.
- **Unsupported Limitations claim:** Limitations mention GQA and MuSLR losses that no table shows.
- **Unclear or incorrect wording:**
  - "275 TEST images for Retail, out of 200 DEV and 400 TEST" (l. 257–258) is confusing;
  - "The B1-c lead of +2.0 points" (l. 332) refers to GROUND-ONTO's lead over B1-c, which is +1.96;
  - Proposition 4's first item is missing its "(a)" label.
- **Proposition numbering:** the paper's Propositions 1–11 do not match the methodology files and tracker (P1–P12; e.g. the paper's Proposition 9 is the tracker's P12).
- **Underused space:** the main text ends on page 6. The space could carry the material currently orphaned in the appendix.

### W12. Calibration and abstention are not evaluated as selective prediction
- **Low ECE hides a recall shortfall.** Per-leaf ECE is low (0.0047 on fresh images), but mean positive probability is 0.77, and errors are dominated by false negatives (Retail FNR 9.97% vs FPR 2.94%).
- **UNKNOWN is never compared with confidence-based abstention.** UNKNOWN is never evaluated as abstention against baselines given an equal abstention budget, e.g. through risk–coverage curves for B1-c logits or B2 scores.
- **Consequence.** Without that comparison, the claim that explicit UNKNOWN is a *useful* output, as opposed to a definitionally correct one, is untested.

### Minor
- The 32B models run in 4-bit NF4. Thresholded methods get DEV calibration while direct CoT does not (acknowledged).
- One B2-32B-CoT Bool-V2 compile (`tanesaq`, 2,474 tokens) was re-generated with a larger budget. This favours the baseline and is logged, which is fine, but it should be stated in the main text.
- B2 compilers whose formula fails to parse are scored as constant NO (`v2_heldout.py` l. 122). This explains B2-7B's 81.8% FNR on Bool-V2 (14/64 parsed). It should be stated, or a fallback reported.
- Holm is applied to four tests labelled "H1–H3", while TOST sits outside the family; the text should say so.

---

## Comments on novelty versus closest prior work

| Prior work | What it already provides | What GROUND-ONTO V2 adds | Assessment |
|---|---|---|---|
| **CHiLS** (Novack et al., 2023) | Scores a superclass by its best subclass under a hierarchy. | Takes the hierarchy from a user ontology instead of an LLM, and adds edits and Boolean scene formulas. | On flat concepts the decision is CHiLS given the true hierarchy. Table 3's "CHiLS (compiled leaves)" equals the V1 rule exactly. The gain over name-only CHiLS (4–36 points) measures *hierarchy access*, not a new mechanism. The authors correctly do not claim the max step. |
| **VisProg / ViperGPT** (Gupta & Kembhavi 2023; Surís et al. 2023) | An LLM writes a program over visual primitives, which is then executed. | A deterministic compiler instead of an LLM, plus exact three-valued evaluation. | When the ontology is formal, replacing the LLM with a compiler is the obvious move. When given the same evidence, the B2-32B-CoT instantiation of this paradigm ties on Retail and is 0.86 points behind on Bool-V2, a gap that is not significant under the pre-registered test. The paper's distinction ("none checks conformance") holds, but its empirical value is small. |
| **Ontology-RAG / OG-RAG** (Sharma et al., 2025) | Puts the ontology in context. | Executes the ontology symbolically instead of in context. | Mirrored by B1/B1-c. This is the comparison where GROUND-ONTO clearly wins on Bool-V2 (+13.8). However, the in-context baseline is a 7B model without CoT; a stronger in-context reasoner is missing. |
| **Kleene / supervaluation** (Kleene 1952; van Fraassen 1966; Fitting 1991) | Three-valued semantics and truth over all completions. | Applies them to banded visual leaf decisions. | Classical. The closest technical prior is certain-answer semantics in incomplete databases (Imieliński & Lipski 1984; Libkin 2016), which is not cited. The open-world reading is the standard open-world assumption of DL reasoners. Exactness changes 3/3,942 Bool-V2 answers (reviewer check). |
| **Incremental EL reasoning** (Kazakov & Klinov 2013) | Incremental classification for a far more expressive logic. | Recompilation of the reverse-dependency closure in a union-only fragment, plus reuse of cached visual evidence. | The reasoning side is a strict, much simpler special case. The genuinely specific observation is that per-leaf visual evidence is ontology-independent and can be reused. This is correct and practical, but close to "precompute detector scores for the vocabulary". |
| **Proof-carrying code** (Necula 1997) | An untrusted producer paired with a small trusted checker that needs only the certificate. | Witness/completion certificates for answers. | The verifier needs the full decision store, shares the evaluator, and recomputes for UNKNOWN (W8). Closer analogues are *certifying algorithms* (McConnell et al., 2011) and DL *justifications* / *sufficient reasons* (Kalyanpur et al., 2007; Darwiche & Hirth, 2020). Neither is cited. |

**Net:** the paper has positioned itself honestly and avoids over-claiming any single component. But its novelty claim rests on the *integration*, and the experiments show that this integration rarely changes an answer relative to (i) CHiLS with the true hierarchy or (ii) a strong LLM compiler given the same evidence. The clearest wins are against weak in-context baselines on synthetic Boolean templates, and on a definitional open-reading metric.

---

## Questions for authors

1. **H2-Bool.** Why does the Holm family use the image-only p-value for H2-Bool when the protocol specifies a two-way bootstrap? What is the two-way bootstrap p-value, and does H2-Bool survive Holm with it?
2. **H3 baselines.** For H3, what is the unjustified-NO rate and open accuracy of B1-c (and of B2-32B-CoT) when the prompt or rule admits UNKNOWN, or when NO is mapped to UNKNOWN for partial concepts? What does the open reading show that this trivial adaptation does not?
3. **B2-32B on Retail.** Which Retail category does B2-32B compile differently, and why does that deviation *increase* accuracy against taxonomy-derived gold? Please give a per-category accuracy breakdown.
4. **Exactness in practice.** On how many confirmatory questions does exact supervaluation differ from plain strong Kleene, and from the V1 fuzzy rule? My count for the first is 3/3,942 on Bool-V2.
5. **Stronger baselines.** Can you report VL-32B (or a stronger MLLM) B1-c and direct CoT on Retail and Bool-V2, with intervals?
6. **Natural-language definitions.** Can the pipeline take *natural-language* definitions, such as a store policy or a product-category description? If an LLM must first translate them into the fragment, how does end-to-end accuracy compare with B2?
7. **Abstention.** How does UNKNOWN compare with confidence-based abstention for the baselines at matched coverage (risk–coverage curves)?
8. **Verifier independence.** Is the verifier's reuse of `eval3` intended? Would an independently written evaluator (or a SAT check) change any certificate outcome? Why does `verify` not check score against threshold?
9. **Cost at scale.** What is the cold-cache cost with 866 LVIS leaves, and where is the break-even against B1-c as a function of |V|, the number of questions and the number of versions?
10. **V1.** Is "V1" a published or concurrently submitted paper? If so, how should reviewers judge the delta, and how is anonymity preserved?

---

## Missing references

- **Tools and data used but not cited:**
  - OWLv2 / OWL-ViT (Minderer et al., 2022; 2023);
  - Qwen2.5-VL (Bai et al., 2025);
  - COCO (Lin et al., 2014);
  - LVIS (Gupta et al., 2019);
  - WordNet (Miller, 1995);
  - Open Images (Kuznetsova et al., 2020);
  - MMHal-Bench (Sun et al., 2023);
  - the baselines in Table 12 (SPIN, VTI, MR-MKG, ASD/AOD).
- **Statistics:** Holm (1979); TOST (Schuirmann, 1987); bootstrap (Efron & Tibshirani, 1993); McNemar (1947).
- **Incomplete information and certain answers:** Imieliński & Lipski (1984); Libkin (2016), "SQL's three-valued logic and certain answers".
- **Explanations, justifications and certificates:**
  - McConnell, Mehlhorn, Näher & Schweitzer (2011), certifying algorithms;
  - Kalyanpur et al. (2007), DL justifications;
  - Darwiche & Hirth (2020) and Ignatiev et al. (2019) on sufficient reasons and abductive explanations.
- **Neuro-symbolic perception plus logic:**
  - NS-VQA (Yi et al., 2018);
  - DeepProbLog (Manhaeve et al., 2018);
  - Scallop (Li et al., 2023);
  - concept bottleneck models (Koh et al., 2020).
- **Hierarchical prediction with abstention:** "Hedging your bets" (Deng et al., 2012).
- **Selective prediction / abstaining VQA:** Geifman & El-Yaniv (2017); Whitehead et al. (2022), "Reliable VQA".
- **Knowledge compilation:** Darwiche & Marquis (2002). The paper uses "compile" without engaging this literature, which would also give exact non-unate evaluation without the 16-leaf cap.

---

## Scores

| Criterion | Score | Justification |
|---|---|---|
| **Soundness** | **3 / 5** (Acceptable) | Most claims are supported, the formal statements are now correct, and losses are reported. However: the H2-Bool test departs from the frozen protocol in the direction that helps the method (W4); H3 is definitional (W3); verifier independence and threshold checking are overstated (W8); and the "exact" claim omits its enumeration cap (W9). |
| **Excitement** | **2 / 5** (Potentially interesting, but with substantial limitations) | A tidy and honest integration of known pieces, on a COCO-80 propositional fragment. Accuracy ties the strongest same-evidence baseline. The main wins come from weak in-context baselines, synthetic templates and a definitional metric. The language problem central to NAACL is out of scope. |
| **Overall assessment** | **2.5 / 5** (Borderline Findings) | Commendable rigour and transparency, but limited novelty and significance for a main-conference acceptance. With W3–W5 fixed (abstaining baselines, the pre-registered H2 test, Retail per-category analysis) and a natural-language-definition setting added, it could be a solid Findings paper. |
| **Confidence** | **4 / 5** | I read the paper and appendix carefully, and checked the core claims against the released code and result JSON, including two independent re-computations. |

---

## Independent assessment of earlier issues M1–M11

The authors' tracker (`analysis/REVIEWER_WEAKNESS_V2.md`) marks 7 of 11 as RESOLVED. My independent judgment:

| ID | Issue | Authors' status | My judgment | Evidence |
|---|---|---|---|---|
| M1 | Limited technical novelty | RESOLVED | **Not resolved** | The components are classical, as the authors' own "remaining risk" note admits. The flat decision equals CHiLS with compiled leaves (Table 3). Exactness changes 3/3,942 answers. V2 semantics add no accuracy (W1, W2). |
| M2 | Incorrect mathematical propositions | RESOLVED | **Largely resolved** | Propositions are rewritten correctly and 14/14 property tests pass (re-run). Residual issues: the unconditional "exact UNKNOWN" claim ignores the 16-leaf cap (`decide.py:68`), and proposition numbering is inconsistent with the methodology docs. |
| M3 | Inconsistent Boolean semantics | RESOLVED | **Resolved** (semantics) | One rule is used throughout, and Proposition 9 ties it to V1's fuzzy rule. Accuracy is not improved, and it is below the fuzzy rule on o1-Bool (honestly reported). |
| M4 | Incomplete 32B reasoning baseline | PARTIALLY RESOLVED | **Partially resolved** | Truncated outputs were re-generated (o1 VL-32B 59.5 → 90.1). Remaining gaps: Open Images VL-32B is still "not run yet" (Table 5), although the tracker's "Changes implemented" says it was run; no VL-32B direct CoT or in-context baseline on the confirmatory sets; 4-bit; 800-question subsets. |
| M5 | Lack of realistic user ontologies | PARTIALLY RESOLVED | **Partially resolved** | The Google Product Taxonomy is a genuine external ontology, but its groundable part is tiny (25 concepts, about 3.8 leaves each, closed reading). There is no user-authored ontology and no study. |
| M6 | Near-equivalence with strongest compiler | RESOLVED | **Not resolved** | Answers are identical on Retail (degenerate TOST). B2-32B beats GROUND-ONTO on Retail by 1.39 points (image CI excludes 0). The Bool-V2 +0.86 is not significant under the pre-registered two-way bootstrap, with lower bound 0.00 (W4, W5). The reframing toward "semantic/operational value" rests on H3, which is definitional (W3). |
| M7 | Weak positive-class calibration | RESOLVED | **Partially resolved** | The analysis is much better (class-conditional ECE, AUROC, shift test), but the issue is reframed rather than fixed: mean p⁺ is 0.77, errors are FN-dominated, there is no concept-level calibration, and UNKNOWN is not evaluated as selective prediction. |
| M8 | Inconsistent cost accounting | RESOLVED | **Resolved** (with caveats) | End-to-end measured workloads, VL-32B prefill included, and the old model reconciled. Caveats: 20 images on a shared GPU, a COCO-80 vocabulary only, and a single-ontology loss (honestly reported). |
| M9 | Low ontology-level independence | RESOLVED | **Partially resolved** | Two new structures with 25 and 40 concepts, and two-way intervals are reported. Under those intervals the key contrasts (vs B1-c on Retail, vs 32B-CoT on Bool-V2) include or touch zero. Bool-V2 is still built from o2/WordNet/COCO operands by the authors' templates. |
| M10 | Trained GROUND underperforms | RESOLVED (scope revision) | **Resolved as scope revision** | Diagnosed and descoped honestly. The model should now be removed from the abstract and main paper, since no V2 result uses it (W11). |
| M11 | Unverifiable artifact release | PARTIALLY RESOLVED | **Not resolved (from a reviewer's standpoint)** | A package is built and self-tested, but no anonymous URL is provided. A reviewer cannot access or verify it. |

**Summary of M-table:** 3 resolved (M3, M8, M10 as descoping), 1 largely resolved (M2), 4 partially resolved (M4, M5, M7, M9) and 3 not resolved (M1, M6, M11). The authors' tracker is too generous on M1, M6, M7 and M9.
