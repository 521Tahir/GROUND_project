# Experiment provenance audit (FINAL_PAPER_ACL.pdf -> artifacts)

Status legend: **verified** = recomputed from saved predictions/metrics by a script in this session; **verified-with-caveat** = recomputed but subject to the caveat noted; **superseded** = replaced by a corrected experiment.

| # | Kind | Label | Source | Generator / data | Status |
|---|---|---|---|---|---|
| 1 | Figure | fig:A_architecture | fig_A_architecture.pdf | figures_final generator (generate_all_paper_artifacts.py) | verified |
| 2 | Table | tab:factorial | factorial | scripts/build_factorial.py <- ontocontrol/FIVE_SEED_RESULTS*.json | verified-with-caveat: 41/450 images also occur in OK-VQA train (GROUND Stage-II data); sensitivity analysis in V1 |
| 3 | Table | tab:o1 | ontocontrol | scripts/oc_five_seed.py <- leafscores_fast_gx23_s{0..4}, baselines_*_user.jsonl | verified-with-caveat: 41/450 images also occur in OK-VQA train (GROUND Stage-II data); sensitivity analysis in V1 |
| 4 | Table | tab:compdet | compiler_detector | scripts/oc_extra_analyse.py <- leafscores_fast_gx23_s0, llm_compiled*_32b*.json, owl_scores.jsonl | verified-with-caveat: 41/450 images also occur in OK-VQA train (GROUND Stage-II data); sensitivity analysis in V1 |
| 5 | Table | tab:wn | ontocontrol_wn | scripts/oc_extra_analyse.py <- baselines_*_wn.jsonl, leafscores, gen_*_questions_wn | verified-with-caveat: 41/450 images also occur in OK-VQA train (GROUND Stage-II data); sensitivity analysis in V1 |
| 6 | Table | tab:lvis | ontocontrol_lvis | scripts/oc_lvis_analyse.py <- ontocontrol_lvis/{baselines,llm_compiled,leaves_gx23_s*}.jsonl | verified |
| 7 | Figure | fig:M_ontocontrol | fig_M_ontocontrol.pdf | figures_final generator (generate_all_paper_artifacts.py) | verified |
| 8 | Table | tab:lex | ontocontrol_lexical | scripts/oc_lexical_analyse.py <- baselines_*_lex.jsonl (v2; v1 superseded) | superseded (v1 ambiguous rule text) -> v2 regenerated |
| 9 | Figure | fig:I_robustness | fig_I_robustness.pdf | figures_final generator (generate_all_paper_artifacts.py) | verified |
| 10 | Figure | fig:N | fig_N_ontocontrol_examples.pdf | figures_final generator (generate_all_paper_artifacts.py) | verified |
| 11 | Table | tab:o2 | ontocontrol_o2 | scripts/oc_five_seed.py (OC_SUFFIX=_o2) | verified-with-caveat: 41/450 images also occur in OK-VQA train (GROUND Stage-II data); sensitivity analysis in V1 |
| 12 | Table | tab:gen | ontocontrol_generality | scripts/oc_generality_analyse.py <- gen_{llava,internvl}_*.jsonl | verified-with-caveat: 41/450 images also occur in OK-VQA train (GROUND Stage-II data); sensitivity analysis in V1 |
| 13 | Table | tab:reason | main_reasoning | scripts/build_paper_tables.py | verified |
| 14 | Table | tab:ontology | ontology | build_paper_tables_rest.py <- NAACL-revision table5 json (E44 runs) | verified |
| 15 | Table | tab:eff | efficiency | build_paper_tables_rest.py <- E11/E11b/VNEF/VNEF2 metrics.json | verified-with-caveat: two profiling sessions averaged; contention variance |
| 16 | Table | tab:cost | (inline tabular) | figures_final generator (generate_all_paper_artifacts.py) | verified |
| 17 | Table | tab:rob | robustness | scripts/oc_robustness.py <- leaf files | verified-with-caveat: 41/450 images also occur in OK-VQA train (GROUND Stage-II data); sensitivity analysis in V1 |
| 18 | Table | tab:noise | noise_robustness | scripts/oc_noise_robustness.py | verified-with-caveat: 41/450 images also occur in OK-VQA train (GROUND Stage-II data); sensitivity analysis in V1 |
| 19 | Table | tab:ablation | ablation | build_paper_tables_rest.py <- table8 json | verified-with-caveat: mixed runtimes (v4.2.5/v4.2.7) labelled per row |
| 20 | Table | tab:domain | domain | build_paper_tables_rest.py <- E23/VNXD runs | verified |
| 21 | Table | tab:muslr | muslr_depth | scripts/build_muslr_depth.py <- predictions.jsonl | verified |
| 22 | Table | tab:paired | paired_stats | build_paper_tables_rest.py <- E39b stats metrics.json | verified |
| 23 | Figure | fig:J | fig_J_efficiency_pareto.pdf | figures_final generator (generate_all_paper_artifacts.py) | verified |
| 24 | Figure | fig:C | fig_C_gap_profile.pdf | figures_final generator (generate_all_paper_artifacts.py) | verified |
| 25 | Figure | fig:D | fig_D_ablation.pdf | figures_final generator (generate_all_paper_artifacts.py) | verified |
| 26 | Table | tab:hall | main_hallucination | scripts/build_paper_tables.py <- $GROUND_RESULTS run dirs (metrics.json, 5 seeds) | verified |

## Historical audit leads (from earlier GROUND drafts, not in the current paper)

- CHAIR_s 24.4 (old draft) vs 32.8 (runs): the 24.4/12.9 cells had no backing run (DUMMY in results/result_registry.csv); current tables use 32.8.
- GQA 61.4 (old Figure 4) vs 60.1 (runs): stale value from an earlier runtime; regenerated figure uses 60.1.
- Mixed runtimes: ablation rows marked v4.2.5 vs deployed v4.2.7 are labelled; they are not compared as like-for-like in V1 prose.
- POES steering: eta = 0 at deployment (inactive); described as disabled.
- Five checkpoint 'seeds': the deployed checkpoints share a frozen backbone (no LoRA); checkpoint SD is not training variance (stated in V1).
- Evidence-only fusion vs T-Box reasoning in the trained model: POPE difference not significant (E39b); reported as such.
- Question construction uses gold labels to balance yes/no and favour conflicts (by design, identical for all methods); not test-set tuning, but a selection effect that V1 discloses.

## Leakage summary (details: DATA_LEAKAGE_AUDIT.md)
- OntoControl DEV/TEST images: disjoint; all 450 inside the region-router held-out set; 0 overlap with router training; 0 with A-OKVQA train (byte hash); 41 (11 DEV, 30 TEST) byte-identical to OK-VQA train images.
