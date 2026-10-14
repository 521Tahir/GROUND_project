# GROUND-ONTO V3 — formal statements, assumptions, proofs and independent tests

Code: `GROUND_V3/code/ground_onto/`:
- `semantics.py`
- `compiler.py`
- `decide.py`
- `exact_sat.py` (new)
- `certificate.py`
- `verify_z3.py` (new)

Tests: `GROUND_V3/code/tests/`, 37 passing. These are the 17 V2 tests, updated where V3 deliberately changes semantics, plus 20 new V3 tests (two added after internal review: self-contained UNKNOWN certificates; verifier-side closure hash) in `test_v3_exact_and_certificates.py`. Failing randomised examples are written to `tests/failing_examples_v3.jsonl`. At the time of writing that file does not exist, because no failure occurred.

Throughout: `f` is a leaf-level formula. `δ` maps leaves to {T, F, U}; missing (external) operands are always U. A *completion* replaces every U variable by T or F. Repeated occurrences of a name are one variable.

## Definition (exact value; supervaluation)
`val(f, δ)` is defined as follows:
- **T** if every completion makes `f` true;
- **F** if every completion makes `f` false;
- **U** otherwise.

## What changed from V2 and why
| V2 | Problem | V3 |
|---|---|---|
| Exact value computed by enumerating at most 16 undetermined leaves, then **falling back to strong Kleene** | The value is no longer exact. Counterexample: the conjunction of 17 tautologies `(x_i ∨ ¬x_i)`, with all variables undetermined, has value T but Kleene gives U (`test_tautology_17_variables`). | Strong Kleene first. Its T/F is exact (L3), and it is exact on unate formulas (P8c). Otherwise the value is decided by two SAT calls with no cap (`exact_sat.exact_value`). |
| Solver limits | n/a | A conflict-budget overrun raises `ExactSolverLimit`; `decide` returns **ERROR**, never UNKNOWN, and certificates refuse to certify. |
| Verifier shares the producer's evaluator | Errors in that evaluator would go undetected. | The verifier re-derives `f` from the raw definitions and checks YES/NO/UNKNOWN with **Z3** (`verify_z3`), a different solver with separately written encoding code. Completions are checked by a plain two-valued evaluator. |
| Certificate bound to a hash of the whole ontology | Any unrelated edit invalidates every certificate (measured: 0/5,544 unchanged certificates stayed valid across a real taxonomy version). | Bound to the hash of the concept's **dependency closure** (`closure_hash`). |
| Threshold recorded but not checked | A tampered threshold that still yields the same decision is undetectable. | The deployed band is a verifier input. Every certified record must carry it, and each decision must follow from its recorded score and band. |
| Formula-equivalence check (harness) sampled 50,000 assignments above 16 variables | Non-equivalent formulas could be judged equivalent, which overstated baseline correctness. | Exact SAT equivalence (`exact_sat.equivalent`). |

## Statements

### Exact evaluation (U)
**Theorem 1.** For every formula `f` and store `δ`, `eval3(f, δ, "exact")` returns `val(f, δ)` or raises `ExactSolverLimit`.

*Proof.* There are three branches.
- If the strong-Kleene value is T or F, it equals `val` by soundness (L3).
- If `f` is unate, Kleene equals `val` (P8c).
- Otherwise `exact_value` encodes `f` by the Tseitin transformation, with one variable per distinct name. The encoding is equisatisfiable and preserves models on the original variables. Determined leaves are fixed by unit clauses. Then:
  - `f ∧ δ` is satisfiable iff some completion makes `f` true;
  - `¬f ∧ δ` is satisfiable iff some completion makes `f` false.

  The three outcomes (only the first satisfiable, only the second, both) are exactly T, F and U. Both cannot be unsatisfiable, because the completion space is non-empty. □

*Independent tests:*
- `test_exact_vs_bruteforce_small_random` (1,500 random formulas with missing operands);
- `test_exact_vs_z3_large_nonunate` (120 non-unate formulas with 17–40 undetermined variables);
- `test_tautology_17_variables`, `test_contradictions_with_repeated_variables`, `test_double_negation_and_nesting`, `test_mixed_known_false_unknown_assignments`, `test_shared_variables_across_nested_scene_definitions`, `test_unate_shortcut_matches_exact`.

*Historical compatibility* (`results/TABLE_DATA/v3_exact_compat.json`):
- on all 8,816 o1-Bool, Bool-V2 and Retail questions (DEV and TEST), V3 equals the independent reference (brute force or Z3);
- **no answer differs from V2**, because the V2 cap was never reached (at most 4 undetermined leaves per question);
- exact and plain Kleene differ on 1 o1-Bool and 3 Bool-V2 questions.

### Compilation (U)
The V2 statements are unchanged and are re-tested here:
- P1, exact compilation, now with its DL encoding stated;
- P3, renaming invariance;
- P10, incremental equals full recompilation.

New tests:
- `test_edits_introducing_new_dependencies`: an undefined operand becomes defined;
- `test_cyclic_and_unsupported_definitions_are_rejected`;
- `test_missing_external_operands_and_partial_definitions`.

### Information monotonicity (U)
**P4b.** If `δ'` refines `δ` (some U become T/F), then `val(f, δ) ∈ {T, F}` implies `val(f, δ') = val(f, δ)`.

*Proof.* Every completion of `δ'` is a completion of `δ`. □

### Sequential evaluation (U)
Sequential evaluation returns `val`. Evidence look-ups are bounded by the number of leaf occurrences in `f`, and by `|L(Q)|` for flat OK concepts.

*Test:* `test_sequential_equals_exhaustive_beyond_cap`, with up to 30 leaves.

### Proof-guided evidence acquisition (new; U)
**Theorem 2 (early termination is exact).** Consider any acquisition policy that queries leaves one at a time and stops as soon as `val(f, δ_acquired)` ∈ {T, F}, or when all leaves of `f` have been queried. It returns `val(f, δ_full)`, the value with all evidence.

*Proof.* `δ_full` refines `δ_acquired`, so the claim follows from P4b. If the policy stops because every leaf was queried, then `δ_acquired = δ_full` on the leaves of `f`. □

**Lemma 3 (the proof-guided choice is always available).** If `val(f, δ) = U`, take models `m_T` of `f ∧ δ` and `m_F` of `¬f ∧ δ`. They differ on at least one variable that is undetermined under `δ`.

*Proof.* `m_T` and `m_F` agree on every determined leaf. If they agreed on all variables they would be equal, yet one satisfies `f` and the other does not. Missing operands are never queried, so the policy picks a differing *observable* leaf if one exists, and otherwise the next leaf in prevalence order. □

*What is not claimed:*
- optimality: minimising the expected number of tests is NP-hard in general for sequential Boolean testing;
- a guaranteed saving on every question: it is measured, and it is worse than prevalence ordering on a minority of questions.

*Tests and evidence:*
- `test_acquisition_early_stop_is_exact_and_proof_choice_exists`: Theorem 2 and Lemma 3 on 400 random formulas × 3 policies.
- `v3_acquisition.json`: exploratory, on inspected data. 100% answer agreement for every policy. Proof-guided acquisition uses fewer queries than prevalence order on o1-Bool and Bool-V2, and is identical to it on flat Retail.
- The confirmatory test HV3-1 is on Bool-V3.

### UNKNOWN semantics (U)
P7 is unchanged: `val = U` iff two completions disagree, and a partial concept without a positive witness is never NO.

In V3 the implementation satisfies P7 for **every** formula; the V2 16-leaf restriction is removed.

### Certificates
**Theorem 4 (soundness).** Suppose the verifier accepts certificate `c` for concept `Q`, raw definitions `𝒯`, decision store `δ`, evidence store `s` and deployed band `b`. Then:
1. `c` is bound to the current definitions of `Q`'s dependency closure: its closure hash equals `closure_hash(𝒯, Q)`;
2. every certified leaf decision equals `δ`, carries the deployed band `b`, and follows from its recorded score, which equals `s`;
3. for UNKNOWN certificates, the certified `known` records equal the store's determined decisions of the formula (the certificate is self-contained), and the closure hash is recomputed by the verifier's own traversal;
4. its answer depends on the case:
   - YES (NO): the witness decisions entail (refute) the formula re-derived from `𝒯`, checked by Z3;
   - UNKNOWN: under `δ` the formula is neither entailed nor refuted (Z3), and the two completions assign every undetermined variable, keep every determined one, and evaluate to true and false;
   - REJECTED: the raw definitions are outside the fragment, by an independent re-derivation covering all compiler rejection reasons.

*Proof.* Each clause is checked literally by `verify`. Z3's soundness gives clause 3. □

**Not shown by a certificate.** That the image was perceived correctly. If a leaf decision is visually wrong, the answer is logically certified and factually wrong.

**Witnesses.** Greedily minimised: no single certified decision can be dropped (*locally* minimal). Global minimality is not claimed. Under V3's exact evaluator this holds without the V2 cap, which V2's minimisation had hit; mean Bool-V2 witness size fell from 6.16 to 6.05.

*Tests:*
- `test_certificates_valid_and_tamper_rejected`, covering: a valid YES/NO/UNKNOWN certificate; a tampered decision; a tampered probability; a tampered threshold; missing evidence; an incomplete witness; swapped completions; a closure-definition change versus an edit outside the closure; a changed compiled leaf set; and a flipped answer;
- `test_malformed_certificates_rejected`;
- `test_stale_certificate_after_edit_with_cached_evidence`;
- `test_large_nonunate_unknown_certificate_has_real_completions`, with more than 16 undetermined variables;
- `test_rejected_certificates_verify_for_every_reason`.

*At scale* (`v3_certificates.json`): 7,110 of 7,110 certificates verify on four benchmarks, every tamper is detected, and solver errors are 0.

*Real versions* (`v3_real_versions.json`): every stale certificate is detected, and every certificate whose closure did not change remains valid.

### Complexity (honest)
- **Compilation:** `Θ(|E| + Σ_Q |L(Q)|)`.
- **Exact evaluation:** linear for determinate-Kleene or unate cases. Otherwise it costs two SAT calls on a Tseitin CNF of size `O(|f|)`, which is **exponential in the worst case** (SAT is NP-complete). On every formula in our data a call takes under 1 ms (`v3_exact_compat`: mean 0.01 ms per question; W8 in `COST_V3.json`).
- **Certificates:** witness minimisation makes up to `|W|` exact calls, and verification makes 1–2 Z3 calls.
