# GROUND-ONTO V2 — Algorithms

Each algorithm names the function that implements it. Complexity bounds are in MATHEMATICAL_PROOFS_V2 §Complexity.

## Alg. 1 — Validating, memoised compilation (`compiler.py: Compiler._get / _object / _scene`)

```
COMPILE(Q, stack):
  if Q in V:            return ok, {Q}
  if Q not defined:     return partial, ∅, missing={Q}            # external name
  if Q in memo:         return memo[Q]
  if Q in stack:        return rejected("cycle")
  if object concept:
     check: ≥1 union axiom; known rule types; A ∩ R = ∅; A ∪ R ⊆ V   else rejected(reason)
     L ← ∪_{axioms} ∪_i COMPILE(C_i).leaves ; missing ← ∪ missing_i
     if any operand rejected: rejected("depends on rejected <name>")
     L ← (L \ R) ∪ A ; status ← partial if missing else ok
  if scene concept:
     formula ← map has(C) ↦ OR(leaf(c) for c in L(C)) ∨ OR(missing(x) for x in missing(C));
               scene(S') ↦ formula(S'); has(scene) or empty connective ↦ rejected
  memo[Q] ← result ; return result
```

## Alg. 2 — Incremental recompilation (`Compiler.apply`)

```
APPLY(edit = {op ∈ {set, delete}, concept Q, definition}):
  affected ← RDEPS*(Q) if Q defined else {Q}          # reverse-dependency closure (Q included)
  apply op to the TBox
  affected ← affected ∪ RDEPS*(Q)                     # new dependents if Q became defined
  drop memo entries of affected ; recompile each affected concept
  return changed = {K ∈ affected : result or formula differs}, affected
```

Leaf evidence is keyed by (image, leaf, source, calibrator) and is never invalidated by APPLY. New evidence is needed only for leaves outside the cache.

## Alg. 3 — Leaf decisions (`decide.leaf_decision`)

```
δ(c) = T if p(c) > τ_hi ; F if p(c) ≤ τ_lo ; U otherwise ; U if no evidence
```

## Alg. 4 — Exact three-valued value (`decide.eval3`, `decide.decide`)

```
VAL(f, δ):
  k ← KLEENE(f, δ)                         # one pass, strong-Kleene tables
  if k ∈ {T, F} or UNATE(f): return k      # sound (L3); exact on unate formulas (P8c)
  u ← leaves of f with δ = U (missing operands counted as leaves)
  if |u| > 16: return k                    # sound fallback
  vals ← { BOOL(f, δ ⊕ a) : a ∈ {T,F}^u }
  return T if vals = {T} ; F if vals = {F} ; U otherwise
DECIDE(Q, δ): REJECTED if status(Q) = rejected else {T:YES, F:NO, U:UNKNOWN}[VAL(formula(Q), δ)]
```

Sequential variant (`eval_formula(..., sequential=True, order=prevalence)`): visit operands in order; OR stops at the first T and AND at the first F; then apply the exact check as above. The result equals VAL (P5).

## Alg. 5 — Certificates (`certificate.make_certificate`, `certificate.verify`)

```
MAKE(Q, δ):
  ans ← DECIDE(Q, δ) ; cert ← {Q, ontology_hash, status, ans}
  if ans ∈ {YES, NO}:
     W ← determinate leaves of formula(Q)
     for c in W (fixed order): if VAL(f, W \ {c}) = ans: W ← W \ {c}      # greedy minimisation
     cert.witness ← [(c, δ(c), score, source, threshold) for c in W]
  if ans = UNKNOWN:
     g ← f with missing operands as fresh leaves ; u ← undetermined leaves of g
     find completions a_T, a_F ∈ {T,F}^u with BOOL(g, δ⊕a_T)=T and BOOL(g, δ⊕a_F)=F
  if ans = REJECTED: cert.reason ← compiler reason

VERIFY(cert, TBox, V, δ):
  reject if hash(TBox) ≠ cert.ontology_hash
  f ← EXPAND(TBox, Q)                       # independent re-derivation from the raw definitions, no compiler
  YES/NO:  every witness decision equals δ, and VAL(f, witness) = answer
  UNKNOWN: VAL(f, δ) = U, completions fill only U leaves, BOOL gives T and F respectively
  REJECTED: EXPAND fails
```

## Alg. 6 — DEV selection of the band and the U-policy (`v2_m3_semantics.py`, `v2_heldout.py`)

```
for τ_lo in 25 quantiles (0.80..0.99) of DEV leaf probabilities:
  for τ_hi in {0.5,0.6,0.7,0.8,0.9,0.95, 1−τ_lo}, τ_hi > τ_lo:
    for policy in {YES, NO}: score DEV accuracy with UNKNOWN ↦ policy
select the first maximiser ; evaluate TEST once
```
