# Original (ACL draft) → V1 table and figure mapping

The ACL draft is at `experiments/ground_vnext_20261010T021748Z/paper/main.tex` (FINAL_PAPER_ACL.pdf); V1 is at `GROUND_V1/paper/`.
All ACL tables were regenerated after the 2026-10-12 parser fix, so where V1 reuses an ACL table it uses the corrected version.

| ACL item | V1 item | Change |
|---|---|---|
| fig:A_architecture | fig:method (`fig_v1_method`) | Redrawn for V1: validating compiler, cached evidence, calibration, three-valued sequential decision. The GROUND in-network path is removed from the method figure (W8). |
| tab:factorial (7B compiler × decision) | tab:main + tab:conflict | Replaced by one table from a single code path over six benchmark variants, with every compiler scored with both A0 and V1 evidence. |
| tab:o1 / tab:o2 (5 seeds, per family) | tab:main, tab:conflict, tab:seeds | Per-family numbers are in `main_results.json` (by_family). The 5-checkpoint spread is now computed with calibrators refitted per checkpoint. |
| tab:compdet (compilers, detector) | tab:main (B2 rows, OWLv2 row), tab:paired | Paired analysis vs B2-32B-CoT added (cells, McNemar, error attribution). Parser fix applied. |
| tab:wn | tab:main / tab:conflict (WordNet column) | Same data, single code path. |
| tab:lvis | tab:lvis (reused) | Unchanged (A0 rule). The caption states that V1 calibration was not applied on LVIS. |
| tab:lex (misleading names) | tab:names (neutral + misleading), fig:names | Neutral-renaming control added; original-DEV thresholds; NI, Δerr with CI, flips, prior-consistent share. |
| fig:M_ontocontrol (backbones) | fig:backbones (reused) | Unchanged. |
| fig:I_robustness, tab:rob, tab:noise | fig:robust, tab:noise (reused) | Unchanged. |
| fig:N examples | fig:examples (reused) | Unchanged. |
| tab:cost (inline) | tab:cost (scenarios), fig:cost | Replaced by a measured-unit cost model with cold/warm/on-demand workloads, edits, 32B-CoT compile cost and break-even points. |
| tab:gen | (merged into fig:backbones discussion) | Values in reused figure. |
| tab:hall, tab:reason, tab:ontology, tab:eff, tab:ablation, tab:domain, tab:muslr, tab:paired (GROUND MLLM) | Same tables in §8.3 / §10 (reused) | Moved from the appendix to the main paper (no appendix in V1). |
| fig:J, fig:C, fig:D | fig:pareto, fig:gap, fig:gabl (reused) | Moved to the main paper. |
| — | tab:aggregation (new) | A0–A4 on DEV and TEST, plus sequential evaluation. |
| — | tab:compute (new) | Direct multimodal CoT and VL-32B on pre-registered subsets (pending runs show TBD). |
| — | tab:style (new) | Rule-wording variants (W10). |
| — | tab:w6sym, tab:w6cov, tab:w6unions, tab:w6corr, fig:w6 (new) | Fragment boundary tests (W6). |
| — | tab:leakage (new) | OK-VQA overlap sensitivity (W9). |
| — | fig:risk (new) | Abstention risk–coverage. |
