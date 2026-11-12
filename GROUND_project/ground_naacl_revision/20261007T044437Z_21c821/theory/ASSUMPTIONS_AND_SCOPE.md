# GROUND — assumptions, definitions and scope of every formal statement

All statements below are checked against the released implementation (worktree branch `naacl-revision`,
`ground/`), not against the earlier manuscript prose. Where the manuscript text and the code disagree, the
code is described and the discrepancy is listed in `ISSUE_STATUS.csv`.

## 1. Definitions (§8.1)
- **T-Box** `T` (concepts `N_C`, roles `N_R`): axioms `C ⊑ D`, `C ⊓ D ⊑ ⊥`, `C ⊑ ∃r.D` (EL⊥ fragment with
  existential restrictions only on the right-hand side). `T_train` = `geometry_v23_s0/tbox_train_pruned.json`
  (30,146 / 3,302 / 9,608 axioms; sha in `audit/protocol_lock.json`); `T_held` is never read at generation
  time (`tests/test_leakage.py`).
- **Entailment**: `T ⊨ α`. The code uses an EL⊥ closure (`TBox.sub_closure`, `DisjointOracle`); E8 verified with
  HermiT (owlready2 0.50, JDK 21) that on `T_train` this closure agrees with the reasoner on consistency, on the
  satisfiability of all 30,000 named concepts (0 unsatisfiable) and on the entailment status of every held-out
  axiom (34 ⊑ / 1 ⊥ / 103 role entailed; identical counts).
- **Supported positive assertion** `C(e)`: a completed lexical span of a concept name in the supported fragment
  (`PhraseMatcher` over `T.concepts`, filtered by `physical_mask` in the strict checker), not negated/hypothetical
  (handled by the span tracker, see `ground/modules/scrd.py`), produced at generation time by the span CRD, and
  **linked** to an entity `e` of the image ABox.
- **Resolved entity (as implemented)**: `scrd.SpanCRD._entity_in_scope` returns the entity with maximal cached
  evidence for the current concept, with **no score or separation threshold and no abstention**; an assertion is
  unlinked only when the ABox has no entity. (The manuscript's description of a thresholded attention-scored
  link does not match the code: ISSUE I21.)
- **Role / negative evidence**: none. No role assertion `r(e,e')` is ever extracted; no negative assertion
  `¬C(e)` is ever extracted. Consequently the only contradictions the checkers can establish are (i) two
  assertions on one entity whose concepts are closed-disjoint, and (ii) an explicit is-a sentence `x is a y`
  with `y` closed-disjoint from an ancestor of `x`. A missing superclass mention or a missing existential witness
  is **never** a contradiction (open world; fixture suite `tests/naacl/test_checker_fixtures.py`).
- **Active ontology** at step `t`: the axioms of `T_train` incident to the routed concepts `K_t` (`AxiomIndex`).
- **Generation control vs certification**: AGCA/S-CRD/claim fusion change the token distribution; the
  certificate (Eq. 16/17) is computed after a span completes and never changes a token.

## 2. Geometry (§8.2)
- Euclidean boxes `B(C) = [c−o, c+o]`; `ℓ_⊑ = 0` ⇔ box inclusion exactly (hard predicate = inclusion with
  `atol = 1e-4`); `ℓ_⊥` is a smooth surrogate (`softplus(Σ log ω − log V_min)`), its zero is **not** strict
  separation; the hard predicate used for fidelity is strict separation in at least one coordinate.
- Role translation `B(C) + b_r ⊆ B(D)`: a single translation per role cannot realise two restrictions with
  disjoint fillers on the same subject; 230 (concept, role) pairs of `T_train` have disjoint fillers (E34b).
  Role fidelity is therefore a surrogate; it is reported separately and never used to infer instance-level role
  assertions.
- Hyperbolic factor: per-subtree curvature `c_s = softplus(γ_s)`, entailment cones (`cone_k = 0.1`). Transport
  across curvatures goes through the origin tangent space (`hyp.expmap0 / logmap0`). **Coupling fact (E7)**: the
  Stage-I loss is additive and the cone term depends only on `(u, γ)`; the Euclidean parameters receive identical
  gradients with or without it (unit test), and the full / no-cone / fixed-curvature fits are identical per seed.
  Fidelity numbers of the full geometry therefore say nothing about the hyperbolic factor.
- Tolerances: inclusion `atol = 1e-4` (fidelity, certificate uses margin `m = 0.05` on the half-width); low
  smooth loss ≠ exact satisfaction (Table 11: 95.5% sub, 100% disj, 93.5% role satisfied exactly).
- Satisfiable T-Box ≠ satisfiable retained concepts: both are checked (E8: both hold on `T_train`).

## 3. Entity locality (§8.3) — scope
Proposition 1 is about the function `conflict_t(C, e)` of `ground/modules/abox.py::entity_conflict_detail`
(Eq. 7: max over `D` closed-disjoint with `C` of `max(q(D|e)·1[q ≥ τ_dj], 1[D(e) ∈ S_t])`). It depends on the
evidence vector of `e`, the assertion history `S_t(e)` and the ontology only. It says nothing about the whole
model: AGCA attention is normalised jointly over visual and textual keys, the router reads all previous
tokens, and the claim-fusion margin `m_t` is a function of the full prefix. Whole-generation invariance under
edits to another entity is **not** claimed and is in fact false (E3 `coexist` claims measure the residual).

## 4. Relative-odds identity (§8.4) — scope
Holds for Eq. 13 as implemented (`SpanCRD.__call__` subtracts `U_t(w)` from the logits of the top-K lexical
candidates before the softmax). It controls odds ratios between tokens, not the truth of a token nor the absolute
probability of every penalised token (a penalised token's probability can rise if others are penalised more).
Shared prefixes: `U_t(w) = min_{C ∈ Γ_t(w)} d_t(C, e_t)` is the minimum over concept completions compatible with
the candidate token, so a token shared by a penalised and an unpenalised completion is **not** penalised.

## 5. Verification (§8.5) — scope
Soundness is relative to (i) the extracted, entity-linked assertion set `S_Y` (not to the natural-language
response), (ii) the reasoner (E8: closure = HermiT on `T_train`), (iii) the local tolerance `m`. It does not
cover unextracted claims, perception errors, or truth. Eligibility must be non-vacuous: Table 6 reports
`C_ext`, `C_link`, `C_elig` with numerators/denominators; `C_link = 100%` is a property of the no-abstention
linker (I21), not evidence of linking precision. `P_joint,all = 0` in every deployed run.

## 6. POES descent (§8.6) — scope
Deployed inference uses `η = 0` (ADR-007): no step is taken and nothing about descent applies to the deployed
numbers. The conditional statement (energy decrease for `0 < α < 2/L` on an `L`-smooth region) applies to the
training-time step and to the `η > 0` diagnostic rows only, and only where `E_t` is differentiable: `E_t` contains
hinges `[m_dj − E_box]_+`, absolute values in `E_box`, and the discrete routing support `K_t` — global smoothness
cannot be assumed; the proposition is stated on the region where the active hinge set and `K_t` are constant.
Energy decrease is not factual improvement (E21/E50: `η×1` worsens CHAIR by +1.9).

## 7. AGCA truncation (§8.7) — as implemented
Visual key `j` carries the **top-m = 4** concepts of its entity's lifted posterior `q(·|e)` with their raw
(unrenormalised) values (`ground_vlm.py` ~l.668); concepts outside the top-m are dropped (no renormalisation).
The routed text weights are `r_t(C)·p_t` (route_p multiplied into `w_t` **before** the compatibility model,
l.~648), the bias is the rank-64 signed model `tanh(⟨φ,φ⟩ − ⟨ψ,ψ⟩ + biases)` of the weighted signature sums (not an
exact weighted sum of pairwise κ̂), then **standardised over visual keys per text row and scaled by λ**
(`GROUND_AGCA_RAW != 1`). Because `p_t` enters before the standardisation, a per-row scalar is largely removed
by the standardisation (exactly the cancellation the manuscript says it avoids) — ISSUE I27. The bound of §8.7
applies to the unrenormalised dropping **before** the tanh and the standardisation; after standardisation the
error is not bounded by the dropped mass alone (division by the row standard deviation) and must be measured.
