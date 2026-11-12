# E8/E1 reasoner check — COMPLETE (HermiT (owlready2 0.50), wall 39s)

| type | held n | entailed (HermiT) | entailed (closure E34) | T_new genuinely unseen |
|---|---|---|---|---|
| sub | 909 | 34 | 34 | 875 |
| disj | 829 | 1 | 1 | 828 |
| role | 2526 | 103 | 103 | 2423 |

Unsatisfiable named concepts in T_train: 0; T_train consistent: True
## Activation of genuinely unseen axioms (link to Table 7 / E36b)
The activated-constraint analysis (E36/E36b; Table 7) already excludes the 34 ⊑ and 1 ⊥ held axioms entailed by T_train, so
its opportunity-normalised violation rates are computed on T_new (875 ⊑ / 828 ⊥). Held-out role axioms (2,423 unseen) are not
evaluable from text (no role assertions are extracted) — reported as not applicable, not as 0 violations. Empirical transfer
to unseen constraints (lower violation rate per opportunity) is distinct from deductive entailment under available rules; the
deployed model never sees T_held and cannot deduce these axioms — the measured rate is a property of its generations.
