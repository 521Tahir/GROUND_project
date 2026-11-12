# E2 — DEV-level fusion fits (selection data, not test results)

| DEV fusion fit (presence_dev, n=600, 2-fold) | LM-only acc | evidence-only acc | fused acc | fit (a,b,c) |
|---|---|---|---|---|
| deployed GROUND (lens + ⊑-lift + Eq.7 conflict, entity_strict) | 92.67 | 84.00 | 94.00 | 0.680, 1.328, 0.714 |
| evidence-only (no lift, λ_c=0) seed 0 | 92.67 | 79.33 | 93.83 | 0.705, 0.770, 1.019 |
| evidence-only (no lift, λ_c=0) seed 1 | 92.67 | 79.33 | 93.83 | 0.706, 0.760, 1.025 |
| evidence-only (no lift, λ_c=0) seed 2 | 92.83 | 79.33 | 94.00 | 0.704, 0.776, 1.021 |
| evidence-only (no lift, λ_c=0) seed 3 | 92.83 | 79.33 | 93.83 | 0.705, 0.778, 1.017 |
| evidence-only (no lift, λ_c=0) seed 4 | 92.83 | 79.33 | 93.67 | 0.704, 0.774, 1.019 |
| write-back ckpt seed 0 | 93.17 | 80.33 | 93.50 | 0.814, 1.062, 0.449 |
| write-back ckpt seed 1 | 93.17 | 83.33 | 93.50 | 0.756, 1.919, 0.301 |
| write-back ckpt seed 2 | 92.83 | 79.67 | 93.67 | 0.812, 2.134, 0.281 |

Reading: the ontology (hierarchy lift + entity conflict) raises evidence-only DEV accuracy (84.0 vs 79.3) but, once fused with the LM margin, the DEV gain over the evidence-only control is ≈0.2 pp (94.0 vs 93.8). Test comparison in results.md when E2 evals land.
