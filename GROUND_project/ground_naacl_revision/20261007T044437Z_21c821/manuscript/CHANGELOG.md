# Manuscript CHANGELOG (revision of GROUND_Tahir (6).pdf) — what changes and why (evidence-backed)

| # | Location | Change | Reason / evidence |
|---|---|---|---|
| 1 | Abstract, §I, §VI | Remove "highest mean on all seven hallucination measures" and "on six reasoning benchmarks"; claim: best POPE F1 on all three partitions among same-backbone methods; CHAIR/AMBER/MMHal not led; reasoning = backbone, non-inferior | tables/table2, table3, table13; audit/evidence_map |
| 2 | Table 2 | All cells regenerated with the deployed v4.2.7 identities; GROUND CHAIR 24.4/12.9 (no run) → 32.8/17.8; AMBER 88.3 → 87.1; MMHal 4.1 → 3.9; stale baseline cells (SPIN old port, OPERA CHAIR 25.6 → 17.6, InternVL, mPLUG…) replaced | tables/table2; chair_audit; E54/E55 |
| 3 | Table 3 | MR-MKG row added (was omitted); GROUND row no longer mixes identities (GQA 61.4 → 60.1, SciQA 88.6 → 88.2, MuSLR 59.0 → 58.8); backbone row corrected (A-OKVQA 86.5 → 88.5, OK-VQA 69.5 → 71.7, SciQA 87.1 → 88.2); caption states supervised same-dataset training | tables/table3 |
| 4 | Table 1 | NR → counts from the instrumented ledger; note: automated filters, no human review (HUMAN_REVIEW_REQUIRED); HermiT check | tables/table1; E8 |
| 5 | §IV-E-b | Placeholder paragraph replaced | manuscript/RESULTS_TEXT_DRAFT.md |
| 6 | Table 5 | GROUND strict OCR-in 68.4 → 70.2 (deployed gx23c8), OPERA OVC 0.9 → 0.5; N = 500 per run stated | tables/table5 |
| 7 | Table 6 | NR → E57 values with per-run numerators/denominators and the no-abstention linker disclosure | tables/table6; I21 |
| 8 | Table 7 | Recomputed from JSON under both conventions; transcription errors fixed (OPERA V⊥ 28.4 → 24.4 etc.); deployed row added (R⊥ 1.14%); "Table ??" fixed | tables/table7; E36b |
| 9 | Table 8 | Identities separated (v4.2.7 vs v4.2.5 rows); n per cell; retrained vs inference-only labelled; E2 controls under v4.2.7 added when complete | tables/table8; E2 |
| 10 | Table 9 | Learned row = matched seeds 0-2 (86.9/59.8/32.7, not the main-table 88.3/61.4/24.4); oracle rows marked inert; replaced by E6 defined oracles | tables/table9; I24; E6 |
| 11 | Table 10 | n_geo = 5/3 filled; 0.957 = five-fit mean; single-space/fixed-curvature cells 85.6/85.9 (not 84.6/84.9); full seed-0 GQA 58.2 (not 60.2); cone-only fidelity n/a; identical-fit finding | tables/table10, fidelity.json; E7 |
| 12 | Table 11 | NR → N_j/P_j/F_j | tables/table11 |
| 13 | Table 12 | β0 = 4 row replaced by DEV values (40.8/1.1/33.3); text corrected (flat sweeps) | tables/table12b |
| 14 | Table 13 | Replaced by paired image-clustered bootstrap CIs with Holm; deployed identity | tables/table13 |
| 15 | Table 14 | Backbone and post-hoc columns added; GROUND = backbone at most depths (depth 9 +1.3) | tables/table14 |
| 16 | Table 4 | Medical rows do not match runs (Δ −0.2 / +0.1 vs best same-backbone baseline); moved to appendix with the zero-shot-lens/general-T-Box rows or removed from conclusions | Table XVII; I17 |
| 17 | §III-E-b, Eq. 12 text | Implemented linker (no thresholds, no abstention) and gate-before-standardisation order described | I21, I27 |
| 18 | §II, refs | "oss-modal" sentence fixed; duplicate MR-MKG refs merged; ODL-TempLLM citation to be verified or removed; duplicate "Scaling" heading removed | Part A |
| 19 | Figures 1-6 | Regenerated (figures/): Fig 1 deployed path incl. η=0 and binary-only fusion; Fig 2/5/6 internal labels removed; Fig 3 support split; Fig 4 fit dispersion; Fig 6 benchmark shapes disclosed | figures/ |
| 20 | New results | E2 matched controls (v4.2.7), E3 interventions, E4 factorial, E5 coverage, E6 oracle diagnosis, E7 coupling, E8 T_new, E9 LLaVA (pending) | experiments/ |
| 21 | Limitations | Add: S-CRD not selective for support and lowers recall; linker never abstains; certificate P_joint = 0; hyperbolic factor inert for boxes; oracle rows retracted; POES deployed at η = 0 | ISSUE_STATUS |
