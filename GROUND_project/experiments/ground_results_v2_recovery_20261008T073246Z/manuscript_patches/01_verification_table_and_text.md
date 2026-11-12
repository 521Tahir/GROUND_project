# Patch 01 — Verification-and-coverage table (Table 6 / §III-E-b, §V) — REPORT REPAIR (no new performance)
Anchor: Table "Verification coverage" with columns C_ext, C_link, C_elig, P_local, P_joint (reviewed manuscript; MASTER_RESULTS 2026-10-07 Table 6).
Evidence: verification_audit.json, verification_counts_per_run.csv (E57_ground_gx23s_certify_n200_s0-4).

Replace the table with per-run counts (N=200 captions per seed, 5 seeds):
| seed | assertions (model-completed) | local passes | P_local = CCR_assert | captions with ALL assertions locally certified | same-entity symbolic consistency (captions) | joint passes |
| 0 | 4,065 | 78 | 1.92% | 0 | 165/200 = 82.5% | 0 |
| 1 | 3,972 | 84 | 2.11% | 0 | 170/200 = 85.0% | 0 |
| 2 | 4,097 | 44 | 1.07% | 0 | 155/200 = 77.5% | 0 |
| 3 | 4,095 | 109 | 2.66% | 0 | 176/200 = 88.0% | 0 |
| 4 | 4,209 | 67 | 1.59% | 0 | 163/200 = 81.5% | 0 |
Pooled: 20,438 assertions, 382 local passes (1.87%), 0/1000 joint passes, symbolic consistency 829/1000 (82.9%; per-run mean 82.9 ± 3.9).

Text changes:
- Delete "extraction, linking and eligibility are 100%": extraction = the model's own completed routed concept names (no independent extractor was run); "linked" = a non-null integer mention counter that cannot be null (crd.py:103), so C_link=100% is by construction, not a linking-accuracy result; eligibility follows from the two.
- State that P_local and CCR_assert are the same measurement (one column), and that P_joint = 0 is the executed outcome of requiring every one of ~20 assertions per caption to pass the box-margin certificate, not a failure of the symbolic reasoner (which, alone, accepts 82.9% of captions' accumulated same-entity assertion sets).
- Open-world semantics paragraph: missing superclass mention / absent existential witness are not contradictions; role assertions are never extracted (unsupported construct, N/A).
- Limitation: the certificate's coverage is bounded by the model-internal extractor; an independent extraction-completeness audit requires human annotation (annotations/ packets from the 2026-10-07 run remain unreturned).
