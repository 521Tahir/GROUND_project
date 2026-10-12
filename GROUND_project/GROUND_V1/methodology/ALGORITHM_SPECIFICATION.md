# GROUND-ONTO V1 — algorithm specification

Reference implementation: `code/v1_fragment_compiler.py` (compiler and three-valued decision) and `code/v1_aggregation.py` (calibration,
aggregation and sequential evaluation). Benchmark-time GPU evidence extraction: `scripts/vnext/oc_*` in the vNext code tree (commit recorded in
`experiments/run_manifest.yaml`).

## Inputs
* User T-Box `T_u` in fragment F (union definitions; add/remove edits over leaves; acyclic). See FORMAL_DEFINITIONS.md.
* Leaf vocabulary `V` (the 80 COCO classes; the 866 LVIS classes for OntoControl-LVIS).
* Image `I`, query concept `Q`.
* Frozen artefacts fitted on DEV only: the pooled and per-leaf logistic calibrators `CAL2`, the threshold `τ`, the leaf visiting order `π_prev`
  (decreasing DEV prevalence) and, if abstention is on, the band `[τ_lo, τ_hi]`.

## Algorithm 1 — Compile (once per ontology version; symbolic; no model call)
```
compile(T_u, V):
  for each user concept Q (memoised DFS, cycle detection):
     if a rule type is not in {union, add, remove}             -> INVALID(Q)
     if add(Q) ∩ remove(Q) ≠ ∅                                 -> INVALID(Q)   (contradictory edit)
     if (add(Q) ∪ remove(Q)) ⊄ V                               -> INVALID(Q)
     L ← ⋃_{C in union operands} L(C);  missing ← ⋃ missing(C)  (an operand outside V ∪ N_u is "missing")
     L ← (L \ remove(Q)) ∪ add(Q)
     status(Q) ← PARTIAL if missing ≠ ∅ else OK
```
Cost: O(|T_u| + Σ|operands|). It compiles 10^5 categories in 0.79 s on CPU, and an edit recompiles only the edited concept and its dependants.

## Algorithm 2 — Leaf evidence (once per image; shared by all ontologies and questions)
```
evidence(I):
  prefill the image once (KV cache of the image prefix)
  for c in V (or only the union of leaves needed by the queried ontologies):
     m(c)  ← logit(yes) − logit(no) for "Is there a <c> in the image?"      (cached-prefix query, one forward pass)
     ê(c)  ← GROUND region-lens / ABox evidence for c (zero extra passes)
     d(c)  ← OWLv2 open-vocabulary box score for c (optional second source)
  s(c) ← a·m(c) + b·ê(c) + c0                                              ((a,b,c0) fitted on DEV; original A0 score)
  p(c) ← CAL2_c([s(c), d(c), 1])                                           (V1 calibrated two-source probability, A4)
```

## Algorithm 3 — Decide (per question; CPU)
```
decide(Q, I):
  if status(Q) = INVALID: return INVALID (with reason)
  for c in L(Q) ordered by π_prev:                     # sequential / adaptive
     if p(c) is unavailable: mark unknown_leaf; continue
     if p(c) > τ_hi (or > τ without abstention): return YES   (certified by leaf c; witness = c)
  if status(Q) = OK and no unknown_leaf and max p ≤ τ_lo (or ≤ τ): return NO
  return UNKNOWN
```
Without abstention, `τ_lo = τ_hi = τ`. The output is a decision, a witness leaf (for YES) or the full list of scored leaves (for NO), and the
compiled leaf set. Every answer is therefore auditable against `T_u`.

## Properties (THEORETICAL_RESULTS.md)
P1 exact compilation; P2 conformance given leaf decisions; P3 renaming invariance; P4 monotonicity; P5 sequential = exhaustive answer;
P6 set-size false-positive bound; P7 necessity of UNKNOWN under missing coverage.

## What is selected on DEV and how
| Choice | Candidates | Rule | Selected |
|---|---|---|---|
| Aggregation | A0 max fused score, A1 per-leaf Platt, A2 noisy-OR, A3 set-size-aware threshold, A4 two-source calibrated max | max mean DEV accuracy over o1, o2, WordNet | A4 |
| τ | all DEV score cut points | DEV accuracy per benchmark | stored in aggregation.json |
| Visiting order | DEV prevalence | fixed | – |
| Abstention band | DEV risk–coverage points | reported as a curve; no single point is claimed | – |
Open Images, LVIS, the renamed and style variants and every W6 stress test were **not** used for any selection.

## Extension F_B — scene-level Boolean concepts (V1.1)
```
compile_scene(φ):  has(C) -> OR{ leaf c : c ∈ L(C) };  scene(S') -> compile_scene(φ_S');  ¬, ∧, ∨ unchanged      (acyclic scene refs)
score(φ, I):       leaf -> p(c,I);  OR -> max;  AND -> min;  NOT -> 1 - x                                 (DEV threshold τ_B)
decide3(φ, I):     Kleene logic over leaf decisions {1, 0, unknown} (unknown = no evidence)  -> YES / NO / UNKNOWN
```
Short-circuit evaluation is exact. Monotonicity does not hold under ¬, so a leaf false negative can become a concept false positive.

## Selective second source (V1.1)
```
for query Q on image I:  if any c ∈ L(Q) has |p1(c,I) - τ1| ≤ δ:  run OWLv2 on I (once per image), answer with A4 (τ4)
                         else answer with A1 (τ1)
```
δ is the smallest grid value whose DEV accuracy is within 0.1 points of always using A4.
