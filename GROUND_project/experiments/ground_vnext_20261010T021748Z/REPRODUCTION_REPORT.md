# REPRODUCTION_REPORT — current deployed GROUND (v4.2.7)

| Metric (minimum set) | Paper | Reproduced (runs) | Status |
|---|---|---|---|
| POPE-A F1 | 88.3 | 88.26 ± 2.2 (E55, 5 seeds); re-run 2026-10-08 with fixes: 0/1000 answers differ (R2VAL s0) | REPRODUCED |
| CHAIR_s | 24.4 | 32.76 ± 1.7 (E54, 5 seeds); no run ever produced 24.4 (chair_audit) | PAPER VALUE IS DUMMY |
| CHAIR_i | 12.9 | 17.84 ± 0.9 | PAPER VALUE IS DUMMY |
| GQA | 61.4 | 60.08 ± 1.1 deployed (61.38 = legacy random-router identity) | CONFLICTED (identity mix) |
| MMMU | 53.0 | 52.99 ± 0.3 | REPRODUCED |
| OCR-in (strict) | 68.4 | 70.16 ± 2.2 (deployed gx23c8); 68.4 = earlier identity | CONFLICTED |
| AMBER-d F1 | 88.3 | 87.12 ± 0.6 | CONFLICTED |
| MMHal | 4.1 | 3.90 ± 0.1 deployed (4.12 = legacy) | CONFLICTED |

Determinism: the caption path was order-dependent (CRD state carry-over): repeat 21/24, reversed order 10/24 identical; fixed (24/24). Binary path deterministic and restorable.
Cause of mismatches: paper tables mixed model identities (v4.2.5 legacy rows, random-router rows) and contained values with no run (CHAIR). Repair: tables regenerated from runs (/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/*), registry in results/result_registry.*.
Full registry: 276 paper cells — 192 VERIFIED_CURRENT, 80 CONFLICTED, 3 DUMMY, 1 MISSING (MR-MKG row omitted from the reasoning table).
