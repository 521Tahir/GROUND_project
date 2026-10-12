# Formal definitions (GROUND V1)

## Objects
- `I`: an image. `V`: the groundable vocabulary (here the 80 COCO classes; 866 LVIS classes for OntoControl-LVIS).
- `z(c, I) ∈ {0,1}`: actual presence of leaf `c ∈ V` in `I` (gold: exhaustive COCO instances; LVIS: federated, see benchmark).
- `T_u`: a user T-Box over atomic concepts `V ∪ N_u` (`N_u`: user concept names). Supported class expressions (fragment F):
  - `Q ≡ C_1 ⊔ … ⊔ C_n` (union definition; each `C_i ∈ V ∪ N_u`),
  - membership edits of a defined concept: `remove(Q, R)` and `add(Q, A)` with `R, A ⊆ V`, interpreted as
    `Q ≡ (⊔ standard members) ⊓ ¬(⊔ R) ⊔ (⊔ A)` restricted to `V`.
  - Definitions are acyclic (no concept depends on itself). Leaves in `V` are pairwise disjoint classes (`c ⊓ c' ⊑ ⊥`; COCO/LVIS label every instance
    with exactly one class). Without this axiom a remove-edit is not entailed under open-world semantics (correction after the preliminary review).
- `L_T(Q) = { c ∈ V : T_u ⊨ c ⊑ Q }`: the compiled leaves of `Q`.

## Validity assumptions for the ontology-conditioned truth
(A1) every concept the user intends `Q` to cover is either in `V` or defined through concepts in `V` (vocabulary coverage);
(A2) membership is purely taxonomic: `Q` holds in `I` iff some instance of some compiled leaf is present (existential, no attributes, relations, counts);
(A3) gold presence `z` is complete for the leaves involved (true for exhaustive COCO labels; enforced per question on LVIS).
Under (A1)–(A3):
`y_T(Q, I) = 1[ ∃ c ∈ L_T(Q) : z(c, I) = 1 ]`.
If (A1) fails for a question (a member outside `V`), `y_T` is undefined and the correct system output is UNKNOWN, not `no`.

## Error notions (the V1 repair of DIH)
Let `f(I, Q, T)` be a model's binary answer when given the ontology `T` (in whatever form the interface uses).
1. **Ontology-conditioned grounding error** (descriptive, model-agnostic):
   `E_ont(I, Q, T) = 1[ f(I, Q, T) ≠ y_T(Q, I) ]`.
2. **Prior probe** (an empirical behaviour, not a label): `b(I, Q) = f(I, Q, ∅)`, the same model asked about the category *name* with no definition.
   A *conventional-category reference* `y_conv(Q, I)` is used only where a documented conventional extension exists (redefined real words: their
   standard COCO members; WordNet categories: unedited WordNet members); nonce names have no conventional reference.
3. **Prior-consistent ontology error**: `E_prior = E_ont · 1[ f(I, Q, T) = b(I, Q) ]` (probe version) or `E_ont · 1[ f = y_conv ]` (reference version).
   This is an observational association: the error agrees with what the model says without the definition. It does NOT establish that the prior caused the error.
4. **Prior-conflict question**: `y_T(Q, I) ≠ y_conv(Q, I)` (only where `y_conv` exists).
5. **Name-attributable definition-following error** (interventional): for a semantics-preserving renaming `π` (a bijection on `N_u` applied consistently to
   the query, every rule and every cross-reference; leaves untouched), the pair `(f(I,Q,T), f(I,π(Q),π(T)))` on the SAME image and the SAME compiled semantics.
   A change in prediction (or in correctness) under `π` is attributable to the name, because nothing else differs.
   Metrics: name-invariance rate `NI = P[f(I,Q,T) = f(I,π(Q),π(T))]`; error change `ΔE = E_ont(π) − E_ont`; transitions yes→no and no→yes; per family.
   Renamings used: *neutral* (nonce → fresh nonce), *misleading* (nonce → unrelated real object name that appears nowhere in the ontology).

## Decision rules (GROUND-ONTO)
- Leaf evidence `s(c, I)` (MLLM yes/no margin, optionally fused with the trained region lens), detector score `d(c, I)`.
- V0 (original): `ŷ = 1[ max_{c ∈ L_T(Q)} s(c, I) > τ ]`, one threshold fitted on DEV.
- V1 (selected on DEV): calibrated two-source leaf probability `p(c, I) = σ(w_c · [s, d, 1])` with per-leaf offsets shrunk to a pooled model,
  fitted on DEV leaf labels; `ŷ = 1[ max_{c ∈ L_T(Q)} p(c, I) > τ ]`; optional abstention band `[τ − δ, τ + δ]` → UNKNOWN.
- Sequential (adaptive) evaluation: visit `L_T(Q)` in decreasing DEV prevalence; stop at the first `c` with `p(c, I) > τ` (answer yes); answer no only after all leaves.
