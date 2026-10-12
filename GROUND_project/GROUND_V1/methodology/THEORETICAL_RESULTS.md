# Theoretical results (GROUND V1) — statements, assumptions, proofs

All statements concern the supported fragment F (FORMAL_DEFINITIONS.md). Unconditional statements are marked (U); statements that require
assumptions on visual evidence or coverage are marked (C).

**P1 (U) Exact compilation.** For acyclic definitions in F, the memoised closure `L(Q) = ⋃_i L(C_i)` for unions, with `L(c) = {c}` for `c ∈ V`,
followed by `L(Q) ← (L(Q) \ R) ∪ A` for edits, equals `{c ∈ V : T_u ⊨ c ⊑ Q}`.
*Proof.* Induction on definitional depth, using leaf disjointness (FORMAL_DEFINITIONS.md). Leaves: for distinct leaves `c, r`,
`T ⊨ c ⊑ ¬r` and `T ⊭ c ⊑ r`. Union: `c ∈ L(C_i)` gives `c ⊑ Q`; if `c ∉ L(C_i)` for all `i`, a model with one element only in `c` and user
concepts interpreted by their compiled leaves satisfies `T` and places the element outside `Q`. Edits: disjointness gives `r ⊑ ¬⊔R` for `r ∈ R`
and `c ⊑ ¬⊔R` for `c ∉ R`, so removal and addition are exactly `(L \ R) ∪ A` (with `A ∩ R = ∅`, otherwise INVALID). Acyclicity gives termination. ∎
(Correction 2026-10-12: the earlier proof silently used closed-world set semantics; the disjointness axiom makes the DL statement true.)
(Empirically: the implementation reproduces the stored compilations of both COCO ontologies exactly and compiles 10^5 categories in 0.79 s.)

**P2 (C) Conformance given leaf decisions.** Let `ŷ_c = 1[p(c,I) > τ]`. The max rule outputs `1[∃ c ∈ L(Q) : ŷ_c = 1]`, i.e. `y_T` with `ŷ` in place of `z`.
If `ŷ_c = z(c,I)` for all `c ∈ L(Q)` (accurate leaf decisions) and (A1)–(A3) hold, the answer equals `y_T(Q,I)`. *Proof.* Immediate from P1. ∎
Corollary: every error of the max rule is attributable to a leaf decision `ŷ_c ≠ z(c,I)` for some `c ∈ L(Q)`.

**P3 (U) Renaming invariance.** For any bijection `π` on user concept names applied consistently (query, rules, cross-references; leaves fixed),
`L_{π(T)}(π(Q)) = L_T(Q)`, hence the GROUND-ONTO answer is identical for every image and every evidence source.
*Proof.* Compilation (P1) depends only on the definitional graph, which `π` preserves as an isomorphism fixing V. ∎
This is a property of the interface; the experiments measure how much interfaces without it lose.

**P4 (U) Monotonicity.** Increasing any leaf score (or adding a member to `L(Q)`) can change the answer only from no to yes. *Proof.* `max` is non-decreasing in each argument and in the index set. ∎

**P5 (U) Safe early stopping.** The sequential rule (stop at the first leaf with `p > τ`, answer no after exhausting `L(Q)`) returns exactly the
max-rule answer for every visiting order. *Proof.* If some leaf exceeds `τ`, the max does too and the sequence stops with yes when it first reaches
such a leaf; otherwise no leaf exceeds `τ`, all are visited and both answer no. ∎ Its cost is `min(k, position of the first positive)` leaf queries;
worst case `k` (all absent). (Empirically identical predictions on all four benchmarks with 32–35% fewer leaf queries.)

**P6 (U) Set-size false-positive bound.** Let the query be truly negative and let `q_c = P(ŷ_c = 1 | z(c,I)=0)` be per-leaf false-positive rates.
Then `P(ŷ = 1) ≤ Σ_{c ∈ L(Q)} q_c` (union bound, no independence needed) and `P(ŷ = 1) ≥ max_c q_c`. Under independence `P(ŷ=1) = 1 − ∏(1 − q_c)`.
*Proof.* Boole and Fréchet inequalities. ∎ Empirically the per-image number of leaf false positives is over-dispersed relative to independence
(variance ratio 1.39 on o1 TEST), so independence-based formulas are not used for decisions; calibration lowers `q_c` and with it the bound.

**P7 (C) Necessity of UNKNOWN.** If some `c ∈ L(Q)` has no evidence (outside `V` or unscored) and all scored leaves are below `τ`, then both `y_T = 0`
and `y_T = 1` are consistent with the observations; any deterministic yes/no answer can be wrong. Hence a sound interface must output UNKNOWN
(or carry the uncertainty). *Proof.* Construct two worlds differing only in `z(c, I)` for the unscored leaf. ∎

**Not claimed.** No distribution-free guarantee on accuracy or calibration is claimed; the abstention band is chosen on DEV and its TEST risk is
an empirical estimate. No result extends to attributes, relations, counts or negation, which are outside F.
