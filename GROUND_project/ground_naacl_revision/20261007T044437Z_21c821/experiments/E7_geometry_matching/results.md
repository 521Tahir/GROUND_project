# E7 — matched geometry: coupling test and per-seed fidelity

Per seed, the full product geometry, the single-space (no cone loss) and the fixed-curvature fits have IDENTICAL box fidelity, identical pruning counts and identical final loss; tests/naacl/test_geometry_coupling.py shows why: the cone term touches only (u, gamma) and the Euclidean parameters receive identical gradients, and the same seed draws the same batches. The hyperbolic factor therefore cannot change box fidelity; it enters generation only through the hierarchical term of the AGCA compatibility target (ang) and the POES cone energy (lambda_h = 0.1, inactive at the deployed eta = 0). Downstream differences between these variants (Table 10) are Stage-II retraining noise on an identical Euclidean geometry.

| seed | full overall | single-space overall | fixed-curvature overall | identical (fid, pruning, loss)? |
|---|---|---|---|---|
| 0 | 0.953990 | 0.953990 | 0.953990 | True |
| 1 | 0.959550 | 0.959550 | 0.959550 | True |
| 2 | 0.956081 | 0.956081 | 0.956081 | True |

- box predicates undefined for a representation without boxes -> fidelity 0.310 reported in Table 10 is the fraction of axioms whose UNTRAINED boxes happen to satisfy the predicate; mark as not applicable rather than as a measured fidelity
- Unit test: tests/naacl/test_geometry_coupling.py: 3 passed