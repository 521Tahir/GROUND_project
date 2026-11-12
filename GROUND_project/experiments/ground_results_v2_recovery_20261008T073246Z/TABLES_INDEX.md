# Results tables index (manuscript tables + V2 recovery tables)

## A. Manuscript tables (regenerated from results JSON on 2026-10-07/08; md/csv/json/tex per folder)

- **table2** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table2/table.{md,csv,json,tex}` — **Table 2.** Hallucination results (mean ± sample SD over 5 Stage-II seeds for GROUND; 5 harness seeds for deterministic baselines; n in parentheses). Block A = — 15 data rows — V2 status: binary rows unchanged (identity check); caption rows: add v4.2.8-rc1 row from R2VAL_DELTAS.csv
- **table3** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table3/table.{md,csv,json,tex}` — **Table 3.** Reasoning accuracy (benchmark-specific scoring; mean ± SD, n runs). Stage-II mixture includes the TRAIN splits of A-OKVQA, OK-VQA, GQA, ScienceQA-I — 16 data rows — V2 status: unchanged
- **table4** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table4/table.{md,csv,json,tex}` — ``` — -1 data rows — V2 status: unchanged
- **table5** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table5/table.{md,csv,json,tex}` — **Table 5.** Ontology consistency on the saved captions (N = 500 responses per run; 5 runs). Strict = E44 assertion extractor on the deployed v23c T-Box split;  — 11 data rows — V2 status: add v4.2.8-rc1 caption row; LLaVA rows relabelled (port defect)
- **table8** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table8/table.{md,csv,json,tex}` — **Table 8.** Component ablations and matched controls. Rows marked v4.2.5 were evaluated under the legacy conflict/claim runtime and are comparable to the legac — 14 data rows — V2 status: unchanged
- **table9** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table9/table.{md,csv,json,tex}` — **Table 9.** Routing comparisons on matched seeds 0-2 (inference-time GROUND_ROUTER_MODE on the deployed checkpoints; v4.2.5 runtime). — 3 data rows — V2 status: unchanged
- **table10** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table10/table.{md,csv,json,tex}` — **Table 10.** Geometric variants (downstream cells; Stage-II retrained per variant at seed 0). Stage-I fidelity and n_geo in table10/fidelity.json. — 4 data rows — V2 status: narrow claim (patch 05; e7_validated_variant_results.csv)
- **table12a** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table12a/table.{md,csv,json,tex}` — **Table 12a.** DEV sweeps (GQA-dev n=500; GROUND-X v2.3 checkpoints seeds 0-2). Asterisk = deployed. — 10 data rows — V2 status: unchanged
- **table12b** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table12b/table.{md,csv,json,tex}` — **Table 12b.** DEV sweep of the CRD strength (captions dev n=200; seeds 0-2). The reviewed PDF's beta0=4 row (68.4/0.4/24.4) was the TEST main-result row pasted — 4 data rows — V2 status: unchanged (d=128 run)
- **table13** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table13/table.{md,csv,json,tex}` — **Table 13.** Paired differences, ground_gx23s (deployed v4.2.7) minus comparator; image-clustered paired bootstrap (B=10000), matched seeds; Holm over 70 compa — 70 data rows — V2 status: unchanged
- **tableE5** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/tableE5/table.{md,csv,json,tex}` — ``` — -1 data rows — V2 status: superseded by results/CONF_captions + R2VAL_DELTAS (recall/F1 recovered)
- **table_runtime** — `/home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821/tables/table_runtime/table.{md,csv,json,tex}` — ``` — -1 data rows — V2 status: config B runtime still unmeasured (V2-19)

## B. V2 recovery tables (2026-10-08/09)

- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/FINAL_COMPARISON.csv` (691 rows) — locked comparisons, old vs new version, 691 rows
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/ALL_BASELINE_DELTAS.csv` (290 rows) — released model vs every baseline (val2014 captions x5 seeds, POPE x5), 290 rows
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/R2VAL_DELTAS.csv` (70 rows) — NEW locked variant vs every baseline, val2014 captions 3 seeds
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/CONF_captions/CONF_CAPTION_DELTAS.csv` (35 rows) — untouched-pool captions: variant/released vs backbone/no-S-CRD
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/CONF_presence/CONF_PRESENCE_DELTAS.csv` (15 rows) — untouched-pool binary: config A vs backbone / evidence-only (+adversarial)
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/E9v2_llava/LLAVA_DELTAS.csv` (61 rows) — LLaVA corrected port: captions + POPE vs backbone / released / fix-only
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/R1_fulldev/FULLDEV_DELTAS.csv` (49 rows) — finalists vs references, DEV 200 x 3 seeds
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/R1_pilot/ROUND_TABLE.json` — Round-1 pilot table (8 configs, 120 DEV images)
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/ALL_NEW_RESULTS.csv` (59 rows) — every V2 run (59) with metrics and paths
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/verification_counts_per_run.csv` (5 rows) — Table 6 replacement: per-run numerators/denominators
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/verification_audit.json` — T06 audit verdicts
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/e3_full_precision_claim_effects.csv` (845 rows) — E3 suite per-claim full-precision effects
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/e3_activation_counts.csv` (24 rows) — E3 activation counts per condition/kind
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/e3_run_alignment.csv` (6 rows) — E3 run identities / row convention
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/e3_restoration_audit.json` — E3 restoration + rerun summaries (s0, s1, captions)
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/E3_rerun_claims_s0_summary.json` — corrected E3 claims s0 with CIs
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/E3_rerun_claims_s1_summary.json` — corrected E3 claims s1 with CIs
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/results/E3_rerun_captions_s0_summary.json` — corrected E3 captions with CIs
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/geometry_dependency_audit.json` — E7/P4 geometry audit
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/e7_validated_variant_results.csv` (12 rows) — E7 fits + P4 ablation identity rows
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/ontology_partition_reconciliation.csv` (3 rows) — Table 1 partitions by axiom identity
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/e8_activation_and_outcomes.csv` (53 rows) — unseen-axiom activation per run, role status
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/diagnosis/suppression_summary.json` — S-CRD suppression error classification
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/issue_status.csv` (19 rows) — 19 issues by category
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/final_locked_config.json` — locked variant, hashes, confirmation numbers
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/DIRECT_ANSWERS.md` — final answers
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/MASTER_RESULTS_REPORT.md` — master report (also .txt)
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/figures/` — fig_dev_tradeoff, fig_e3_selective, fig_suppression_accounting (pdf+png)
- `/home/tahirahmad/GROUND_project/experiments/ground_results_v2_recovery_20261008T073246Z/manuscript_patches/` — patches 01-07