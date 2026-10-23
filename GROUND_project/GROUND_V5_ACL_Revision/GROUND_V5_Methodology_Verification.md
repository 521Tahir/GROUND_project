# GROUND-ONTO — Methodology verification (assumptions, proofs, tests, implementation findings)

Prepared 2026-10-23. Test files: `GROUND_V5_ACL_Revision/tests/{test_stress_semantics,test_certificate_audit,test_decision_family_audit}.py` (run: `python3 -m pytest -q GROUND_V5_ACL_Revision/tests`). Frozen suites: `GROUND_V3/code/tests` (37 pass), `GROUND_V5/tests` (4 pass). Findings D-9, D-10, D-7/8, D-13 and BUG-1 are reflected in the manuscript wording (Method, Guarantees, Limitations, Appendix C).

# GROUND-ONTO formal core: methodology verification draft (ACL revision, Agent B, 2026-10-23)

Scope. Read-only audit of the frozen V3 reasoning core (`GROUND_V3/code/ground_onto/{semantics,compiler,decide,exact_sat,certificate,verify_z3}.py`)
and the pre-registered V5 decision family (`GROUND_V5/code/ground_v5/{decide,family}.py`) against the formal statements in
`GROUND_V3/paper/full/sections/f02_problem.tex`, `f03_method.tex`, `f04_theory.tex` and `paper_v5/sections/{03_problem,04_method,05_guarantees}.tex`.
CPU only. No file outside `GROUND_V5_ACL_Revision/` was modified; SHA-256 prefixes of every audited source file equal the entries of
`GROUND_V5/prereg/PREREGISTRATION_HASHES_V5.json` (compiler fc440b92…, decide aa89bbf9…, exact_sat abdbde82…, certificate c2fe220f…,
verify_z3 c1cf1f04…, ground_v5/decide 3281b015…, conformal 7abde068…). Backends: PySAT 1.9.dev15 (CaDiCaL 1.5.3), Z3 5.1.0, Python 3.13.7.

## 0. Test runs (final summary lines, `python3 -m pytest <file> -q`)

| Suite | Command (cwd) | Result |
|---|---|---|
| Existing V3 property tests (paper claims 37) | `cd GROUND_V3/code && python3 -m pytest tests -q` | `37 passed in 10.82s` (re-run: `37 passed in 9.82s`); no `tests/failing_examples_v3.jsonl` written |
| Existing V5 tests | `cd GROUND_V5 && python3 -m pytest tests/test_decide_v5.py -q` | `4 passed in 0.21s` |
| New `tests/test_stress_semantics.py` | `GROUND_V5_ACL_Revision/tests` | `58 passed, 7 xfailed in 3.75s` (the 7 xfail are BUG-1 reproductions, strict) |
| New `tests/test_certificate_audit.py` | idem | `23 passed in 16.96s` |
| New `tests/test_decision_family_audit.py` | idem | `44 passed in 6.14s` |
| All three new files together | idem | `125 passed, 7 xfailed in 27.49s` |

`sitecustomize.py` in `GROUND_V3/code` only sets the process title; the existing tests put `GROUND_V3/code` on `sys.path` themselves
(`sys.path.insert(0, dirname(__file__)/..)`), so running pytest from that directory is what the paper's "37 tests pass" refers to. Confirmed.

## 1. Statement-by-statement verification

Notation: `val(f, δ)` = supervaluation value (Def. val / Def. superval); `K` = strong Kleene; "exact" = `decide.eval3(f, dec, "exact")`.

### 1.1 V3 definitions (f02_problem.tex)

**Def. lang (ontology language).** Object concepts = union axiom over leaves / object concepts / external names + `remove`/`add` edits with
`R, A ⊆ V`; scene concepts = Boolean formula over `has(O)` and `scene(S')`; everything else rejected with a reason.
Implementation: `compiler.py:Compiler._object` (lines 71–89), `Compiler._scene` (90–113), `_get` (63–70).
Match: yes for every rejection reason listed in the docstring (cycle, add∩remove, edit operand ∉ V, unknown rule type, no union axiom,
dependency on a rejected concept, has(scene), object-uses-scene, empty connective, unknown operator): new test
`test_invalid_definitions_rejected_with_reason` (15 cases) + existing `test_P1_rejections_are_explicit`, `test_cyclic_and_unsupported_definitions_are_rejected`,
`test_rejected_certificates_verify_for_every_reason`.
Gap: **BUG-1** (section 4): `{"scene": X}` with X an object concept, a leaf, or an undefined name, and malformed rule dictionaries, raise
`KeyError`/`TypeError` inside `Compiler.__init__` instead of yielding `rejected`. "Rejected with a reason, never guessed" therefore holds for
the enumerated cases but the fragment boundary is not total. **D-2**: a definition that has both `formula` and `rules` is compiled as a scene
concept (formula wins) without rejection (`_get` tests `"formula" in d` first).

**Def. compile (compiled extension and formula).** `L(Q) = {c ∈ V : T ∪ A0 ⊨ c ⊑ Q}`, `M(Q)` = reachable externals, `f_has(Q) = ∨ x_c ∨ ∨ x_m`,
scenes by substitution, repeated names = one variable.
Implementation: `Compiler._object` (union of operands' leaves minus `rem` plus `add`, externals propagated in `missing`), `_scene.comp`
(`has` → OR of leaves and `{"missing": m}` nodes; `scene` → the referenced scene's compiled formula, i.e. substitution), `decide.concept_formula`.
One variable per name: `exact_sat._encode` maps every distinct leaf name and every `"?"+missing` name to one SAT variable; `verify_z3._z` uses one
`z3.Bool` per name. Match: yes. Tests: existing `test_P1_exact_compilation_against_reference` (500 random ontologies vs set-theoretic reference),
`test_shared_variables_across_nested_scene_definitions`; new `test_deep_boolean_compositions_through_scene_chain` (40 random ontologies, scene chains
of depth ≥ 6 through object concepts with edits and externals, compiled formula proved logically equivalent to an independent raw expansion with
`exact_sat.equivalent` and the decision checked against an independent Z3 oracle), `test_shared_unresolved_external_is_one_variable_across_concepts`,
`test_unresolved_externals_beyond_16_in_compiled_partial_concepts`, `test_incomplete_category_definitions_external_names`.
Gap (modelling, not a bug): an external name under a `remove` edit keeps the same single variable as the unedited external
(`test_shared_external_with_remove_edit_is_modelled_as_the_same_proposition`); correct under the paper's interpretation in which externals are
disjoint from leaves (proof of Prop. compile), should be stated.

**Def. val / Def. superval (completion and supervaluation value).** Implementation: `exact_sat.exact_value` (two SAT calls, `T iff sat(f∧δ) ∧ ¬sat(¬f∧δ)` etc.),
reached through `decide.eval3` and `decide.decide`. Answers YES/NO/UNKNOWN/REJECTED/ERROR as in the definition: `decide.decide` lines 93–100.
Match: yes. ERROR is produced by `decide` (catches `ExactSolverLimit`) and by `certificate.make_certificate`; see D-10 for the V5 entry points.

### 1.2 V3 theory (f04_theory.tex)

| Statement | Assumptions | Implementation (file:function) | Tests (existing + new) | Verdict / gap |
|---|---|---|---|---|
| Lemma kleene-sound: `K(f,δ) ∈ {T,F}` ⇒ every completion agrees | none | `semantics.AND2/OR2/NOT`, `decide.eval_formula` | existing `test_truth_tables_and_lemmas`, `test_P8_kleene_sound_exact_complete_and_unate_equivalence`; new `test_exact_is_total_and_kleene_sound_on_random_formulas` (400), `test_kleene_vs_exact_disagreement_count…` (1,500 non-unate pairs, 0 unsound) | holds |
| Lemma kleene-unate: unate `f` ⇒ `K = val` | syntactic unateness over `_miss_leaf(f)` (externals count as positive literals) | `decide.is_unate`, `eval3` line 72 shortcut | existing `test_unate_shortcut_matches_exact` (400), P8; new `test_repeated_variables_random_vs_bruteforce`, `test_nonunate_random_vs_bruteforce…` (both exercise the non-shortcut path), all random tests compare `eval3` with brute force on unate and non-unate inputs | holds (the lemma's proof is correct: for monotone `f`, `K=T iff f(σ⁻)=T`, `K=F iff f(σ⁺)=F`) |
| Prop. incomplete: Kleene and the V2 16-cap are incomplete | — | `eval3(…, "kleene")`, `eval3(…, "v2")` (kept for measurement only) | existing `test_tautology_17_variables`; new `test_tautology_x_or_not_x_over_leaves[1,2,16,17,25,40]`, `…_over_external_names[1,3,17,30]`, `test_contradiction_x_and_not_x[…]`, `test_more_than_16_unresolved_variables_vs_z3[17,20,24,32,48]` (v2 returns U where exact is determinate) | holds; measured: 15.2 % of random non-unate (formula, store) pairs have `K=U`, `val` determinate (by #undetermined: 1:37, 2:78, 3:57, 4:33, 5:19, 6:4 of 228) |
| Prop. v1: V1 Gödel threshold = banded Kleene | symmetric band `(t, 1−t)`, no ties, **pure** min/max (no Shannon expansion) | not in the V3 core (V1 code); V5 `Agg("godel")` differs, see D-9 | existing `test_P12_goedel_threshold_equals_banded_kleene` (3,000) | holds for pure min/max; the V5 "godel" member is not this rule on repeated-variable formulas (207/240 random such formulas differ) |
| Thm exact: Alg. exact returns `val` or ERROR, never U for a determinate value | correct Tseitin encoding; solver conflict budget `B` | `exact_sat._tseitin/_encode/_sat/exact_value` (default `budget=1_000_000`), `decide.eval3`, `decide.decide` | existing: brute force 1,500 (≤ 9 names), Z3 120 (17–40 und.), tautology/contradiction/nesting; new: brute force 600 repeated-variable + 500 non-unate (≤ 20 und.) + 4 at 17–20 und., Z3 125 formulas at 17–52 und. plus 120 timed formulas at 8–64 und., `test_sat_budget_exhaustion_is_error_not_unknown`, `test_decide_and_certificate_report_error_under_budget_exhaustion` (PHP(7→6) with budget 1 ⇒ `ExactSolverLimit`, `decide` ⇒ "ERROR", `make_certificate` ⇒ answer "ERROR", `verify` ⇒ False) | holds. Gaps D-10 (budget not exposed; `budget=0` means unlimited; V5 entry points raise instead of returning ERROR), D-5 (`"?"`-prefixed store keys read by Kleene but not SAT; never produced by the pipeline) |
| Lemma mono (information monotonicity) | refinement | property of `val`; used by `decide` and V5 | existing `test_P4_information_monotonicity` (500 ontologies) | holds |
| Thm acq (exact early stopping, every policy) | oracle answers are fixed per leaf | not in the core (acquisition loop lives in the experiment scripts; `ground_v5.decide.next_leaf` chooses the leaf) | existing `test_acquisition_early_stop_is_exact_and_proof_choice_exists` (400 × 3 policies) | holds; V5 `next_leaf` (EIG under product with externals at ½) is covered only by the Theorem (any order), no new test of the EIG choice itself |
| Lemma choice (proof-guided choice exists) | `val = U` | `exact_sat.exact_value(want_models=True)` | existing (same test, asserts the models differ on an undetermined variable) | holds |
| Prop. compile (exact compilation) | acyclic definitions; A0; fresh externals disjoint from leaves | `Compiler._object/_scene` | existing P1 (500 random ontologies vs reference); new deep-composition and external tests | holds for the fragment; see BUG-1 for non-total rejection |
| Prop. rename | bijection on user names | names are only dictionary keys | existing `test_P3_renaming_invariance` (300) | holds |
| Prop. incr (incremental = full) | topological recompilation of the reverse closure | `Compiler.apply`, `rdeps_closure` | existing `test_incremental_equals_full` (300 × 5 edits), `test_edits_introducing_new_dependencies` | holds |
| Prop. partial (partial concepts never NO) | `f_has(Q)` contains a free external | compiler emits `{"missing": m}`; SAT treats `?m` as free | existing `test_P7_unknown_semantics_cases`, `test_missing_external_operands_and_partial_definitions`; new `test_incomplete_category_definitions_external_names`, family `test_partial_concepts_never_no_under_any_member` | holds (also for every V5 member, Prop. partial of V5) |
| Thm conform / Cor. perceptual | leaf decisions equal the oracle store; gold defined as `val(f_Q, δ*)` | consequence of Prop. compile + Thm exact | existing `test_P2_P8_agreement_with_two_valued_logic_on_complete_decisions` (400) | holds as a conditional statement; the stress suite says nothing about how often the condition holds on data (section 3) |
| Thm cert (certificate soundness) | verifier receives raw definitions, decision store, optionally evidence store and band | `certificate.make_certificate` (producer), `certificate.verify` + `_expand` + `_v_closure_hash` + `verify_z3` (verifier) | existing 7 certificate tests; new `test_certificate_audit.py` (23 tests: valid YES/NO/UNKNOWN for 4 concepts incl. a > 16-undetermined UNKNOWN; score mismatch; band/threshold change; incorrect/withdrawn leaf decision; 13 tamperings incl. decision flip, score moved into band, record value flip, closure hash altered, concept re-pointed, variable set altered, status altered, witness truncated/emptied/removed, completion swap/truncation, known truncation, UNKNOWN relabelled YES; definition altered inside closure; REJECTED certificates for 6 invalid definitions, upgrade attempt refused, stale after fix; solver error on both sides) | holds for clauses (i)–(iii) with the documented optionality of (ii) (D-14) and the undefined-concept corner (D-3); verifier independence established, see 1.4 |
| Prop. closure (closure locality) | closure = concept + every name reachable through operands/has/scene, undefined names included | `certificate.closure_hash`, `_v_closure_hash` | existing `test_stale_certificate_after_edit_with_cached_evidence`, `test_verifier_closure_hash_is_independent_and_agrees` (200); new `test_changed_dependency_closure_invalidates_and_unrelated_update_keeps_valid` (edit / define-external / delete inside the closure ⇒ invalid; new concept, edit of an unrelated concept, deletion of an unrelated concept ⇒ valid), `test_producer_and_verifier_closure_hashes_agree_on_random_ontologies` (300) | holds; binding is syntactic (operand reordering invalidates), by design |
| Complexity paragraph | — | linear Kleene/unate; SAT exponential worst case | new `test_timing_vs_undetermined_variables` (section 2) | consistent: sub-millisecond on random formulas up to 64 undetermined variables; exponential growth on PHP |

### 1.3 V5 definitions (04_method.tex) and guarantees (05_guarantees.tex)

**Value bounds / Shannon expansion / aggregations / decisions.** Implementation: `ground_v5/decide.py:_tree` (bottom-up `A.AND`/`A.OR`, `1−x`),
`value` (Shannon expansion on every variable occurring more than once, recursively, before `_tree`), `bounds` (exact enumeration over all
assignments of the externals, min/max), `Agg` (product: `∏` / `1−∏(1−x)`; godel: min/max; frank: `frank_and` fold with `L ≤ 1e-9 → min`,
`|L−1| < 1e-9 → product`, `L > 1e6 → max(0, a+b−1)`; twolevel: max on flat disjunctions of atoms, product elsewhere), `three_state`
(`YES if lo > a`, `NO if hi ≤ b`, else UNKNOWN), `forced` (`(lo+hi)/2 > t`). Match with 04_method: yes.
Tests: new `test_bounds_equal_bruteforce_min_max_over_external_assignments` (11 aggregation settings × 200), `test_product_with_shannon_expansion_equals_weighted_model_counting`
(400 + 100 with externals at ½, vs an independent enumeration WMC), `test_product_without_shannon_expansion_would_be_wrong_on_repeated_variables`,
`test_godel_equals_fuzzy_min_max_on_repetition_free_formulas`, `test_three_state_never_yes_when_upper_le_b_nor_no_when_lower_gt_a` (20,000 draws
over the configured grids), existing `test_product_equals_wmc_and_externals_free`, `test_godel_is_min_max_and_frank_limits`.

| Statement | Assumptions | Implementation | Tests | Verdict / gap |
|---|---|---|---|---|
| Thm exact, Thm acq, Lemma mono (restated) | as in V3 | unchanged V3 code (hashes above) | as in 1.2 | carry over |
| Prop. reduce: `p_c ∈ {0,1}` ⇒ bounds are the supervaluation value for every aggregation; three-state with any `0 ≤ b ≤ a < 1` and forced with any `t ∈ (0,1)` equal the (forced) supervaluation answer | certain evidence; externals free | `bounds` + `three_state`/`forced`; crisp/band members = `Family.band_answers` → `eval3(…, "exact")`; hybrids = band-determinate else aggregation | new `test_prop_reduce_every_member_returns_supervaluation_under_certain_evidence` (11 settings × 400 formulas incl. non-unate with free externals, vs `eval3` and an independent brute force), `test_prop_reduce_crisp_band_and_hybrid_members_on_certain_evidence` (3 crisp τ, 3 bands, 11 aggregations as pure and as hybrid, 300 questions, all three gold states present), `test_prop_reduce_floating_point_residue…`; existing `test_degenerate_probabilities_reduce_to_exact_supervaluation` | holds for product, Gödel, two-level exactly and for Frank up to a residue ≤ 2.4e-15 (D-7): with `a = 0`, `b = 0` or the forced tie `t = 0.5` the Frank member can return YES where the value is F/U. Outside the configured grids (`a ≥ 0.1`, `b ≥ 0.02`); `t_grid` contains 0.5 but exact `p ∈ {0,1}` does not occur with the calibrators. Statement should read `0 < b ≤ a < 1`, `t ≠ ½`, or "up to floating point" |
| Prop. special (i) product + `a=b=t` = WMC rule; (ii) Gödel on a flat concept: lower = `max p_c`; (iii) band = member with `p` replaced by 1/0/free | (ii) flat, repetition-free | `value` (Shannon) / `Agg("godel")` / `band_answers` | WMC tests above; `test_godel_equals_fuzzy_min_max…` (flat case asserted); band test above | (i), (ii) hold; (iii) holds in the sense of Prop. reduce. D-9: "Gödel … the fuzzy rule of the first version" is only true for repetition-free formulas (207/240 random repeated-variable formulas differ because Shannon expansion applies to every aggregation) |
| Prop. partial (V5): `upper = 1` for `has(Q)` with an external, every aggregation | `A_∨(1, …) = 1` | `bounds` enumerates the external at 1 | new `test_partial_concepts_never_no_under_any_member` (11 settings × 50 × full `(a,b)` grid) | holds |
| Prop. mono (monotonicity in `p_c` for unate variables) | unate in `x_c`; all four aggregations | monotone connectives + Shannon convex combination | new `test_monotonicity_in_leaf_probability_for_unate_formulas` (11 settings × 150 random unate formulas incl. repeated variables, both polarities, lower and upper), `test_monotonicity_fails_on_non_unate_formulas_as_expected`; existing `test_monotone_in_evidence_for_unate_formulas` | holds |
| Thm bound: certified determinate answer wrong with probability ≤ `|leaves(f)|·α` | exchangeability of test leaf instances with calibration; per-leaf CRC at level α (Mondrian, pooled fallback) | `GROUND_V4/conformal/conformal.py:answer_risk_bound` = `min(1, n·α)`; `GroundV5.answer` uses `len(leaves_of(f))` (not the witness); `GroundV5.fit_crc`/`crc_decisions` | new `test_v5_certified_tier_certificates_and_threshold_binding` (risk bound value, certificate verification, threshold-version and per-leaf threshold tampering, evidence change, closure edits) | the arithmetic and the "leaves not witness" choice match. Not checked here (statistical, not formal): the CRC guarantee itself. Two precision points: (a) the bound is a marginal (joint) probability `P(certified ∧ wrong) ≤ nα`; conditional on being certified it need not hold, and under `tier_policy = credal_first` certification additionally requires agreement with the deployed answer, a data-dependent filter — the text should say "marginal"; (b) for leaves that fall back to the pooled thresholds, the per-leaf false-determinate rate is controlled only on average over leaves, so the union bound is exact only for Mondrian leaves |
| Prop. deffinal (definitional UNKNOWN is final) | crisp decisions at ½ | `GroundV5.answer`: `unknown_kind = "definitional" iff eval3(f, crisp) == U` | new test above asserts the label equals that condition | holds as a labelling statement |
| Frank family "interpolates from Gödel (L→0) through product (L=1) to Łukasiewicz (L→∞)" | limit statement | `frank_and` | new `test_frank_tends_to_godel_as_L_to_0_and_equals_product_at_L_1` (exact at `L=1`, t-norm axioms on the grid, monotone in `L`, limits) | holds as limits, but convergence is logarithmic: measured `max|T_L − min|` = 0.130 (L=0.01), 0.095 (1e-3), 0.074 (1e-4), 0.050 (1e-6), 0.038 (1e-8); `max|T_L − Łuk|` = 0.216 (L=3), 0.18 (10), 0.13 (100), 0.06 (1e5). The code's branch points introduce jumps of 0.033 at `L = 1e-9` and 0.050 at `L = 1e6` (D-8), both outside the configured grid {0.01, 0.1, 3, 10, 100} |
| Family selection (CV over DEV, ties to `family_order`) | — | `family.py:_cv_select/select_order` | not audited here (statistical protocol, not a formal statement); D-6 concerns `band_answers` on `None` formulas | — |

### 1.4 Verifier independence (precise statement)

`certificate.verify` (certificate.py lines 179–228) does the following and nothing else with the formula: it re-derives the leaf-level formula from the
**raw** `tbox` with `certificate._expand` (lines 127–166, a recursive expansion that reads `rules`/`formula` dictionaries directly and never
calls `Compiler`, `concept_formula`, `eval3`, `eval_formula` or `exact_value`), recomputes the closure hash with its own iterative traversal
`_v_closure_names/_v_closure_hash` (107–126), checks records with `_rec_consistent`, and decides entailment/refutation with
`verify_z3.entailed/refuted` (`from . import verify_z3 as Z`, line 183; calls at 208 and 219), which build a `z3.Solver` over one `z3.Bool` per
name (`verify_z3._z`) and share no Tseitin or PySAT code with `exact_sat`. Completions are checked with `verify_z3.evaluate` (line 227), a plain
recursive two-valued evaluator. Residual shared code: `certificate._formula_vars` (variable listing), `ontology_hash` (V2-style certificates
only), and the `T/F/U` constants. Established by (a) AST inspection of the call graph of `verify` and `_expand`
(`test_verifier_independence_by_source_inspection`) and (b) at run time: with `exact_sat.exact_value/_sat/_tseitin`, `certificate.exact_value/eval3/eval_formula/concept_formula/closure_hash/_closure_names`,
`decide.eval3/eval_formula` and `Compiler.__init__/_get` monkey-patched to raise, every valid certificate still verifies; with
`verify_z3.entailed` forced to `False` a valid YES certificate is refused and with it forced to `True` a bogus one is accepted
(`test_verifier_runs_with_producer_sat_and_compiler_disabled`); the certificate carries no formula, only variable names
(`test_verifier_formula_is_rederived_not_read_from_certificate`). The V5 `GroundV5.verify` adds the deployed per-leaf thresholds
(`thresholds_version` and per-record thresholds) and then calls the V3 verifier with the recomputed CRC decisions and the evidence store.

## 2. Stress-suite computational findings

`test_timing_vs_undetermined_variables` (random non-unate conjunctions of depth-3 formulas over exactly `k` undetermined variables, 20 formulas per
`k`, every value cross-checked against the independent Z3 oracle; one CPU core; wall clock of `eval3(f, δ, "exact")` including the Kleene pass,
the unate test, Tseitin encoding and both CaDiCaL calls):

| #undetermined variables | mean ms | max ms | values (T/F/U) |
|---|---|---|---|
| 8 | 0.17 | 0.24 | 0 / 12 / 8 |
| 16 | 0.27 | 0.36 | 0 / 10 / 10 |
| 24 | 0.35 | 0.52 | 0 / 16 / 4 |
| 32 | 0.43 | 0.52 | 0 / 16 / 4 |
| 48 | 0.70 | 1.02 | 0 / 19 / 1 |
| 64 | 1.40 | 2.24 | 0 / 19 / 1 |

Hard family (pigeonhole PHP(n+1 → n), unsatisfiable, non-unate, all variables undetermined; one `exact_value` call = two SAT calls):

| n | #variables | ms |
|---|---|---|
| 4 | 20 | 0.5 |
| 5 | 30 | 1.5 |
| 6 | 42 | 7.6 |
| 7 | 56 | 54.2 |
| 8 | 72 | 441.2 |

Reading: on random formulas the cost grows roughly linearly with the number of undetermined variables and stays in the sub-millisecond range far
beyond the former 16-variable cap; on resolution-hard instances it grows exponentially (× 7–8 per pigeon), as the complexity paragraph says. The
conflict budget (default 1,000,000) is the only safeguard; with `budget=1` PHP(7→6) raises `ExactSolverLimit`, which `decide` maps to "ERROR" and
`make_certificate` to `answer = "ERROR"` (rejected by the verifier). Note `budget=0` is treated by PySAT/CaDiCaL as *no limit*, not as zero conflicts.
Other measured quantities: Kleene vs exact disagreement 228/1,500 = 15.2 % on random non-unate (formula, store) pairs (0 unsound Kleene values);
Gödel-with-Shannon vs pure min/max 207/240 repeated-variable formulas differ; Frank residue at `p ∈ {0,1}` ≤ 2.4e-15; brute force covered up to 20
undetermined variables (2^20 completions) and Z3 up to 64.

## 3. What the stress suite does NOT show

* Nothing about accuracy, coverage, calibration or the selected operating points on PartialMix-V5, Bool-V5 or any earlier benchmark. Every input
  here is constructed; the suite establishes that the evaluator computes the defined value and that the certificates mean what the paper says,
  not that the leaf decisions are right or that the benchmark gold is right (the latter is `verify_v5_gold.py`'s job, not audited here).
* Nothing about the conformal guarantee of Theorem bound beyond its arithmetic: exchangeability, the Mondrian/pooled construction and the realised
  error rates are statistical claims checked (if at all) by the confirmatory analysis, not by these tests.
* Nothing about the DEV-selection procedure (`family.py` cross-validation, tie-breaking) or about the acquisition policies' cost; only the
  answer-preservation theorem is covered, and only through the existing V3 test.
* The timing table is for one CPU core on random and PHP formulas; the paper's per-question timing on real formulas (`\exMs`) is not reproduced here.
* Hybrids were exercised by composing the real `Family.band_answers` and `Family.agg_bounds` exactly as the one-line lambdas in `family.py` do, not by
  running `_select_three`/`_select_forced` (those need a DEV set with non-degenerate probabilities; with `p ∈ {0,1}` exactly the quantile grid becomes
  empty and `max()` would raise — a degenerate-input corner that does not arise with the calibrators).

## 4. Bugs and discrepancies (none fixed; all reproductions are in the new test files)

| ID | Severity | Where | Finding and minimal reproduction | Affects reported numbers? |
|---|---|---|---|---|
| BUG-1 | medium (robustness / fragment totality) | `compiler.py:_scene.comp` line 108 (`self.formula[p["scene"]]`), `_object` lines 73–83 (`r["type"]`, `r["of"]`, hashing operands) | `Compiler({"O": {"rules": [{"type": "union", "of": ["a"]}]}, "S": {"formula": {"scene": "O"}}}, ["a"])` raises `KeyError: 'O'`; likewise `{"scene": "a"}` (leaf), `{"scene": "Nowhere"}` (undefined), a rule without `type` or `of`, a list operand, `{"has": {"has": "a"}}` (TypeError). Expected: status `rejected` with a reason (Def. lang: "rejected with a reason, never guessed"). The verifier's `_expand` *does* reject "scene() applied to an object concept" (line 140), so producer and verifier disagree on this input. Tests: `test_BUG1_type_errors_should_be_rejected_not_crash[7]` (xfail strict), `test_BUG1_minimal_repro_records_exception_types` | No for the confirmatory benchmarks: both ontologies compile without exceptions (PartialMix-V5: 65 concepts, 29 ok / 36 partial; Bool-V5 file `user_ontology_boolv3.json`: 187 concepts, all ok; 0 question categories with a `None` formula). Would have to be checked for any pipeline that feeds LLM-translated definitions into `Compiler` (V3 B1-c-open rows); a crash there would have surfaced as a failed job, not as a silently wrong number |
| D-2 | low | `compiler.py:_get` line 69 | A definition with both `formula` and `rules` compiles as a scene concept, no rejection. `test_object_concept_with_both_formula_and_rules_is_silently_treated_as_scene` | No (benchmark definitions have one kind each, by construction of `tb()` in the scripts) |
| D-3 | low (statement precision) | `certificate.py:verify` lines 191–193 | A REJECTED certificate for an *undefined* concept (`compile_status = "undefined"`) is refused by the verifier because `_expand` returns a free variable instead of raising; Thm cert (iii) "a REJECTED reason is confirmed by independent re-derivation" does not cover undefined concepts. `test_undefined_concept_certificate_is_rejected_but_unverifiable` | No |
| D-4 | low | `certificate.py:verify`, `verify_z3._check` line 26 | A Z3 resource limit raises `RuntimeError` out of `verify()` instead of returning a verdict; callers must catch it (the existing `test_malformed_certificates_rejected` wraps in try/except). `test_solver_error_handling_producer_and_verifier` | No |
| D-5 | low | `decide.eval3` line 71 vs `exact_sat._encode` line 53 | A store key `"?ext"` is honoured by the Kleene pass but forced to U by the SAT pass. Never produced by the pipeline (stores are keyed by leaves in V). `test_decision_store_keys_for_external_names_are_inconsistently_read` | No |
| D-6 | low (V5 consistency) | `family.py:Family.band_answers` | Returns "NO" when `forms.get(category) is None`, while aggregation members return UNKNOWN (three-state) / False (forced); three-state hybrids inherit "NO". `test_family_band_answers_for_uncompiled_category_differ_from_aggregation_members` | No for the confirmatory runs (0 `None` formulas, see BUG-1). Reachable in the LLM-compiled post-hoc rows (`v5_posthoc_prior.py` reports `parsed` < total for some translators); those rows use forced mode, where both conventions give NO, so no effect there either. Any future three-state LLM-compiled row would have to be checked |
| D-7 | low (numerics / statement precision) | `ground_v5/decide.py:frank_and` | With `p ∈ {0,1}` the Frank member returns values within 2.4e-15 of 0/1 instead of exactly 0/1; Prop. reduce's "any `0 ≤ b ≤ a < 1`" and the forced tie `t = ½` fail at that corner (`three_state(4e-16, 4e-16, 0.0, 0.0) = "YES"`, `forced(4e-16, 1.0, 0.5) = True`). `test_prop_reduce_floating_point_residue_of_the_frank_member_at_the_boundary` | No (configured `a ≥ 0.1`, `b ≥ 0.02`; probabilities are never exactly 0/1 with the calibrators). Statement should exclude `a = 0`, `b = 0`, `t = ½` or say "up to floating point" |
| D-8 | doc | `frank_and` branches `L ≤ 1e-9`, `L > 1e6` | Logarithmic convergence to the limits (table in section 1.3) and jumps of 0.033 / 0.050 at the branch points; `frank:0.01` is up to 0.13 away from Gödel, `frank:100` up to 0.13 away from Łukasiewicz. `test_frank_tends_to_godel_as_L_to_0_and_equals_product_at_L_1` | No (grid points are what they are; the paper should not describe the grid endpoints as "Gödel-like"/"Łukasiewicz-like") |
| D-9 | doc | `ground_v5/decide.py:value` + `Agg("godel")` | Shannon expansion is applied to every aggregation, so the "godel" member is not the V1 fuzzy min/max rule on repeated-variable formulas (207/240 differ; e.g. `a ∧ ¬a` at `p = ½`: min/max 0.5, member 0.0). Consistent with 04_method's definition; Prop. special (ii) and the "fuzzy rule of the first version" phrase need the qualifier "repetition-free". `test_godel_with_repeated_variables_is_shannon_mixture_not_min_max` | No (definition, not a defect) |
| D-10 | doc / robustness | `exact_sat.exact_value(budget=1_000_000)`; `decide.eval3`, `decide.decide`, `make_certificate` have no budget parameter; `ground_v5/decide.py:GroundV5.answer`, `family.py:Family.band_answers` call `eval3` without catching `ExactSolverLimit` | The budget `B` of Alg. exact is a hard-coded default, reachable only by calling `exact_value` directly; `budget=0` means unlimited. In V5 a budget overrun propagates as an exception (crash), not as "ERROR" — never as UNKNOWN, so soundness is preserved but the paper's "reported as ERROR" is only true of the V3 entry points. `test_sat_budget_exhaustion_is_error_not_unknown`, `test_v5_entry_points_propagate_solver_limit_as_exception` | No (no budget overrun is plausible on the benchmark formulas: ≤ 2 ms observed at 64 variables) |
| D-12 | modelling note | `compiler._object` (`remove` acts on leaves only) | An external name combined with a `remove` edit keeps one variable shared with the unedited external (`has(ext \ {a})` ≡ `has(ext)`); correct under the fresh-external interpretation used in the proof of Prop. compile, which should be stated as the semantics of external variables | No |
| D-13 | statement precision | Thm bound | The bound is marginal (joint with the certification event), not conditional on certification; under `credal_first`, certification is additionally filtered by agreement with the deployed answer. Pooled-fallback leaves have only an average per-leaf guarantee | Not a numeric effect; wording |
| D-14 | statement precision | Thm cert (ii) | "follows from the stored score under `b`" is enforced only when an evidence store / band is passed to `verify`; without them, records without score/threshold verify (by design, "optionally"). `test_recorded_score_mismatch_rejected` documents the behaviour | No |

Claims verified as stated: 37 property tests pass; the exact evaluator agrees with brute force on every tested formula up to 20 undetermined
variables and with Z3 up to 64; Kleene is sound and incomplete exactly as Prop. incomplete says; the V2 cap reproduces the paper's counterexample;
certificates are sound and closure-local under every tested tampering; the verifier is independent in the precise sense of section 1.4; every V5
member reduces to the supervaluation value under certain evidence (Frank up to 2.4e-15); product = WMC; bounds = min/max over externals;
monotonicity holds for every aggregation on unate formulas; partial concepts are never NO under any member.
