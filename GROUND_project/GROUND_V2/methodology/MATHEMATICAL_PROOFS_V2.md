# GROUND-ONTO V2 — propositions and proofs

**Notation and markers.** Definitions are in FORMAL_SEMANTICS_V2.md.
- **(U)** marks an unconditional statement.
- **(C)** marks a statement conditional on leaf decisions or coverage.
- Each statement names the test that checks it in `GROUND_V2/code/tests/test_ground_onto_v2.py`.

**Lemmas on strong Kleene logic** (test `test_truth_tables_and_lemmas`).
- **L1:** on inputs without U, the connectives agree with Boolean logic.
- **L2 (k-monotonicity):** if an input is refined from U to T or F, a T/F output is unchanged.
  *Proof.* By inspection of the truth tables: an absorbing input (F for AND, T for OR) determines the output whatever the other input is, and otherwise the output is U unless both inputs are determined. Induction on formula depth. □
- **L3 (soundness):** if `K(f, δ) ∈ {T, F}` then every completion gives the same value.
  *Proof.* By L2 applied to every completion, then L1. □

---
### P1 (U) Exact compilation for accepted inputs
**Statement.** For every concept with status ok, `L(Q) = {c ∈ V : T_u ∪ A0 ⊨ c ⊑ Q}`. For partial concepts `L(Q)` is the same set computed with every external name treated as an undefined atomic concept. That set is a lower bound on the leaves the user intends.
**Rejection.** Every input outside the fragment is rejected with a reason (`test_P1_rejections_are_explicit`).
**Proof.** Induction over the acyclic dependency order of accepted concepts.
- *Leaves.* By A0, for distinct leaves `c, r` we have `T ⊨ c ⊑ ¬r` and `T ⊭ c ⊑ r`.
- *Unions, several axioms.* `c ⊑ ⊔_a ⊔_i C_{a,i}` is entailed iff `c ⊑ C_{a,i}` for some `(a, i)`.
  - (⇐) is immediate.
  - (⇒): take a model with one fresh element in `c` only, which A0 allows, interpreting each user concept as its compiled leaves. It satisfies `T`, and the element lies outside every `C_{a,i}` with `c ∉ L(C_{a,i})`.
- *External names.* An undefined atomic `x` entails no leaf, so `x` contributes `∅`, as in the implementation.
- *Edits.* For `r ∈ R`, `r ⊑ ¬⊔R`, so `r` leaves `Q` unless `r ∈ A`, which `A ∩ R = ∅` excludes. For `c ∉ R`, A0 gives `c ⊑ ¬⊔R`, so membership is kept. For `a ∈ A`, `a ⊑ Q`. Hence the result is `(L \ R) ∪ A`.

Checked against a brute-force set-semantics oracle on 500 random TBoxes (`test_P1_exact_compilation_against_reference`). □

### P2 (C) Conditional conformance (flat concepts)
**Layers kept apart.**
- `z(c, I)`: true presence.
- `δ(c, I)`: the leaf decision, i.e. *predicted* presence.
- Availability: evidence exists or `δ = U`.
- Ontology validity: status.

**Statement.** If `Q` has status ok, every leaf in `L(Q)` has a decision, and `δ(c, I) = z(c, I)` for all `c ∈ L(Q)`, then `val = y(Q, I)`. With `τ_lo = τ_hi = τ`, the answer equals the V1 rule `1[max_{c ∈ L(Q)} p(c, I) > τ]`.
**Proof.**
- `f = OR_{c ∈ L(Q)} leaf(c)` has no U inputs, so by L1 `val` is the Boolean OR of the decisions, which equals the gold answer when decisions equal truth.
- `max p > τ` iff some `p(c) > τ` iff some `δ(c) = T`. □

**What P2 does not say.** Correct compilation does **not** make visual recognition correct. Every error under complete evidence is a leaf-decision error.

### P3 (U) Renaming invariance
**Statement.** Let `π` be a bijection on `N_u` (leaves fixed). Apply it consistently to:
- definitions;
- union operands;
- `has`/`scene` references;
- queries.

Then for all decisions `δ`, `val_{π(T)}(π(Q), δ) = val_T(Q, δ)`, and statuses and missing sets are preserved.
**Scope.** This holds with nested definitions, edits, overlapping leaf sets, Boolean scenes, incremental updates and missing evidence (`test_P3_renaming_invariance`, 300 random TBoxes with scenes and missing operands).
**Proof.** The compiler only uses the definition graph, and `π` is a graph isomorphism fixing `V`. External names are not renamed. □

### P4 Monotonicity — three distinct statements (replaces V1 P4)
**(a) (U) Truth-monotonicity of the max rule under complete evidence.** For a flat concept with complete evidence, increasing a leaf probability can only move the answer upward in NO < UNKNOWN < YES (with a band it can turn NO into UNKNOWN; with τ_lo = τ_hi only NO → YES). Original wording: increasing a leaf probability can only change NO to YES.
*Proof.* `max` is non-decreasing. □
It is **false** for scene concepts with negation: `¬has(l1)` turns YES into NO when `p(l1)` rises (`test_P4_old_statement_counterexample`).

**(b) (U) Information monotonicity.** If `δ ≤_k δ'` (`δ'` refines some U leaves of `δ` to T or F), then `val(f, δ) ∈ {T, F}` implies `val(f, δ') = val(f, δ)` (`test_P4_information_monotonicity`).
*Proof.* Every completion of `δ'` is a completion of `δ`. □

**(c) Ontology edits are not monotone in either order.**
- Adding a member **without evidence** can turn NO into UNKNOWN: `q = {l1}`, `δ(l1) = F` gives NO; `q = {l1, l2}` with no evidence for `l2` gives UNKNOWN.
- Adding a member **with evidence** can turn NO into YES. Removing a member can turn YES into NO or UNKNOWN.

This is the counterexample to V1's unconditional P4 (`test_P4_old_statement_counterexample`).

### P5 (U) Safe sequential evaluation
**Statement.** For every visiting order, the sequential procedure returns exactly the exhaustive value `val(f, δ)`, including UNKNOWN. This holds for:
- complete and missing evidence;
- early positive witnesses;
- all-negative observed leaves;
- partial concepts;
- Boolean formulas.

The procedure short-circuits OR at the first T and AND at the first F; non-unate formulas whose Kleene value is U get the exact check of Def. 4. The number of evidence look-ups is at most the number of leaf occurrences in `f`. For a flat concept that is `|L(Q)|`; missing operands and repeated subformulas add occurrences. With memoised look-ups the bound is the number of distinct leaves of `f`. *(Corrected after review: the earlier bound `|L(Q)|` was false for those cases.)*

*Proof.*
- An absorbing value fixes the output of its connective (L2), so skipping the remaining operands cannot change the Kleene value.
- The exact check uses all leaves irrespective of order.
- In particular, a query whose leaves are all F or U, with at least one U, returns U and never NO.

Checked on 500 random TBoxes with random orders (`test_P5_sequential_equals_exhaustive`). □

### P6 (U) Large unions: false-positive bounds
**Statement.** Let `Q` be truly negative, let `q_c = P(δ(c) = T | z(c) = 0)`, and let `k = |L(Q)|`. Then
`max_c q_c ≤ P(YES) ≤ min(1, Σ_c q_c)`.
With conditionally independent leaf errors this is `1 − ∏(1 − q_c)`.
*Proof.* Fréchet and Boole inequalities. □

**Not claimed.** P6 implies nothing about calibration. A calibrated probability can still have a larger `q_c` at the operating threshold. Whether the V1 calibrator lowered false positives is an empirical question (CALIBRATION_ANALYSIS.md).

### P7 (U) UNKNOWN semantics
`val = U` iff there exist two completions, one true and one false, that agree with every observed decision. Consequently:
- **missing leaf, observed positive witness:** YES (P2/L3);
- **missing leaf, all observed leaves negative:** UNKNOWN, because the missing leaf may be present;
- **completely unobserved query:** UNKNOWN;
- **partial ontology with a positive witness:** YES;
- **partial ontology with no positive evidence:** UNKNOWN, never NO;
- **invalid ontology:** REJECTED, which is not an answer;
- **Boolean formula determined despite unknown operands** (e.g. `has(l1) ∧ has(l2)` with `δ(l1) = F`): NO.

"UNKNOWN" means *we cannot prove the answer from the evidence*. It is distinct from visual absence, which is an observed F (`test_P7_unknown_semantics_cases`).

### P8 Boolean semantics — the parts are proved separately
- **(a) (U) Exact symbolic compilation.** The leaf-level formula of a scene concept is equivalent to its definition under A0 for every leaf assignment.
  *Proof.* Structural induction using P1 for each `has(C)`.
- **(b) (U) Soundness of strong Kleene evaluation.** This is L3.
- **(c) (U) Completeness of Kleene on unate formulas.** If no leaf occurs with both polarities, `K(f, δ) = val(f, δ)`.
  *Proof.* Push negations to the leaves. `f` is then monotone in each literal. The completion that sets every U literal to false is the minimum, and the one that sets every U literal to true is the maximum. Both bounds are attained by actual completions because every variable has a single polarity. Kleene evaluation of a monotone formula returns T iff the minimum completion is true, F iff the maximum is false, and U otherwise, by induction over AND/OR using the truth tables. □
  The converse fails: `has(l1) ∨ ¬has(l1)` with `δ(l1) = U` has Kleene value U but every completion is true. The test finds such non-unate cases in random data.
- **(d) (U) The implementation computes Def. 4** (Kleene plus unate check plus enumeration). Checked against brute-force completion enumeration (`test_P8_kleene_sound_exact_complete_and_unate_equivalence`).
- **(e) (C) Conditional conformance.** With complete and correct leaf decisions, `val` equals the Boolean gold (`test_P2_P8_agreement_with_two_valued_logic_on_complete_decisions`).
- **(f) Behaviour under negation.** A leaf false negative under `¬has(·)` produces a concept false positive. Negation reverses truth-monotonicity (P4a).
- **(g) What V1 claimed and V2 drops.** V1's min/max probability scoring is not a thresholded Boolean evaluation. With `τ ≠ 0.5`, `1 − p > τ` and `¬(p > τ)` disagree. V2 therefore uses crisp leaf decisions followed by Def. 4 as its only decision semantics.

### P9 (U) Complexity
- **Full compilation:** `O(|E| + Σ_Q |L(Q)| · d̄)` set operations, where `|E|` is the number of operand occurrences and `d̄` the mean in-degree.
  - *Lower bound:* `Θ(|E| + Σ_Q |L(Q)|)`. Materialising the output alone is `Σ_Q |L(Q)|`, which can be `Θ(|N_u| · |V|)` (e.g. a chain of concepts each including all leaves).
  - The bound is therefore linear in input **plus output** size, not in input size alone. V1 stated O(|T_u| + Σ|operands|), which omits this output term.
- **Incremental edit to `Q`:** `O(Σ_{K ∈ R(Q)} (deg(K) + |L(K)|))`, where `R(Q)` is the reverse-dependency closure (found in `O(|E|)` here; it can be maintained incrementally).
- **Decision:** `O(|f|)` for unate formulas (all flat concepts), and `O(|f| · 2^u)` for non-unate formulas with `u ≤ 16` undetermined leaves.
- **Sequential decision:** at most `|L(Q)|` leaf evaluations.

### P10 (U) Incremental compilation equals full recompilation
After any sequence of set/delete edits, the incremental compiler's results and scene formulas equal those of a full recompilation.
*Proof.* A concept's compiled result is a function of its own definition and of the results of its dependencies. Concepts outside `R(Q)` depend on nothing inside `R(Q)` that changed, so their cached results remain valid. Concepts inside `R(Q)` are recomputed in dependency order. Checked with 300 random TBoxes × 5 random edits each (`test_incremental_equals_full`). □

### P11 (U) Certificate soundness and tamper-evidence
- **Soundness.** If `verify(cert, T, V, δ)` accepts a YES/NO certificate, then `val_T(Q, δ') = answer` for every decision store `δ'` that agrees with the certified witness decisions. An accepted UNKNOWN certificate exhibits two completions with different values.
- **Tamper-evidence.** Changing a witness decision or the ontology (hash) makes verification fail (`test_certificates_sound_and_tamper_evident`).
- **Consistency of the recorded evidence (added after review).** The verifier also checks three things:
  - every recorded leaf decision follows from its recorded score and band;
  - the recorded scores equal the evidence store, when one is given;
  - the certified compile status equals the status implied by the raw definitions.

  REJECTED certificates verify for every rejection reason of the compiler (`test_rejected_certificates_verify_for_every_reason`).
- **Independence.** The verifier does not use the compiler. It shares the three-valued evaluator (`eval3`), which is tested separately against brute-force completion enumeration (P8 tests).
- **Exactness bound.** `eval3` is exact for unate formulas and for at most 16 undetermined leaves. Beyond that it returns the sound Kleene value, so P7 and P8(d) hold *as implemented* only within that bound (the fallback count is in `exact_fallback.json`). Witness minimisation inherits the bound: a witness is always sound, and locally minimal whenever no fallback occurs.
- *Proof.* Soundness follows directly from Def. 4 and the verifier's re-evaluation on the raw definitions. □

### P12 (U) V1's fuzzy rule is a banded strong-Kleene rule
**Statement.** Let `t < 1/2` and `fz(f, p)` be the Gödel min/max score with `¬p = 1 − p`. Assume no leaf probability equals `1 − t`. Then `fz(f, p) > t` iff the strong-Kleene value of `f` under the band `τ_lo = t`, `τ_hi = 1 − t` is T or U.

*Proof.* By induction on `f`:
- Leaf: `p > t` iff the decision is T or U.
- Negation: `1 − p > t` iff `p < 1 − t` iff the decision is F or U (using `p ≠ 1 − t`), iff the negated literal is T or U.
- Conjunction: `min > t` iff no conjunct is ≤ t, iff no conjunct is F, iff the Kleene AND is T or U.
- Disjunction is symmetric. □

**Scope (added after review).**
- The equivalence is with banded *Kleene*, not with the exact value (Def. 4). They coincide on unate formulas (P8c) but not in general: for `has(a) ∧ ¬has(a)` with `a` undetermined, V1 accepts and the exact value is F.
- At `p = 1 − t` the two rules can differ.
- The deployed V2 band is chosen on DEV and need not be symmetric, so V1's rule lies inside V2's search family, not necessarily at V2's operating point.
- Empirically, the two rules agree on 1,974/1,974 o1-Bool TEST questions (`m3_semantics.json`).

---
**Not claimed anywhere:**
- no statement about the probability that a leaf decision is correct, and no distribution-free guarantee on accuracy or calibration;
- no claim that "rejected" inputs are logically inconsistent;
- no guarantee beyond the stated fragment (attributes, relations, counting and object-level conjunction are rejected).
