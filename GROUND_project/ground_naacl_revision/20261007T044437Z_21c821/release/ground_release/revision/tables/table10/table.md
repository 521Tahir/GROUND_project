**Table 10.** Geometric variants (downstream cells; Stage-II retrained per variant at seed 0). Stage-I fidelity and n_geo in table10/fidelity.json.

| Method | POPE-A F1↑ | GQA↑ | MuSLR↑ | OCR-held↑ |
|---|---|---|---|---|
| full product geometry, seed 0 (v4.2.5 runtime) | 85.6 (1) | 58.2 (1) | 59.0 (1) | **100.0 (1)** |
| full product geometry, 5-seed (v4.2.5 runtime) | **87.7±2.3 (5)** | **60.1±1.1 (5)** | 58.8±0.3 (5) | 99.1±0.8 (5) |
| single space (no cones), seed 0 | 85.6 (1) | 58.0 (1) | **59.2 (1)** | 99.4 (1) |
| fixed curvature, seed 0 | 85.9 (1) | 57.8 (1) | **59.2 (1)** | 99.6 (1) |

- box-only / cone-only / v1 product-form disjointness fail the 0.95 gate (3/3 fits) and have no downstream runs.