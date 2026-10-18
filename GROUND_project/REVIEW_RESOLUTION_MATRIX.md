# REVIEW_RESOLUTION_MATRIX (GROUND-V4)

Status legend: DONE (evidence exists and is in the paper) · PARTIAL (done with a stated gap) · NOT DONE (gap stated in the paper's limitations) · BLOCKED (needs the authors).
All numbers live in `GROUND_V4/results/*.json` and reach the paper only through `paper_v4/generated/macros.tex` (checker PASS). Updated 2026-10-18 after the single confirmatory run.

| Item | Resolution | Evidence / where | Status |
|---|---|---|---|
| W1 circularity (gold = own rule; no human validation; baselines not told the semantics) | Every baseline prompt carries the three-state semantics with 3 worked examples; 900-item validation set judged by a three-family VLM panel (Qwen-32B, InternVL2.5-8B, Llama-3.2-11B) as a labelled stand-in; all methods also scored against the panel-majority gold (T1 panel column); human study prepared (interface + items) but not collected | T8, H5 in `v4_confirmatory.json`, `v4_posthoc.json` (T8, T1_panel_gold); `benchmarks_v4/annotation/` | PARTIAL — humans BLOCKED (authors) |
| W2 thin novelty | C1 credal supervaluation · C2 counting/attribute/intersection fragment by two SMT queries · C3 conformal risk-certified answers · C4 CEGTR | `GROUND_V4/{credal,fragment_v4,conformal,cegtr}`, tests; §4–5 | DONE |
| W3 fair baseline nearly ties | CEGTR vs B2 / B2-CoT / Logic-LM-style / ViperGPT-style translators with Qwen2.5-32B and Qwen3-32B (T3); H3 supported (Holm p = see `holm.H3`); TOST: CEGTR not equivalent to the exact compiler within 1 pt (reported as a loss) | T3, `H3` | DONE |
| W4 weak baselines + prompt confound | Qwen3-VL-8B, Qwen2.5-VL-7B, Qwen2.5-VL-32B (B1/B1f/CoT), Qwen3-32B thinking, R1-Distill-32B, Qwen2.5-32B; original and corrected evidence prompts as separate rows; self-consistency ×5; oracle-evidence upper bound; noisy-OR, top-k, conformal selective, trained three-way head, confidence abstention; H1 against the CAL-CONF-selected strongest reasoning row | T1, T2, `baselines`, `extra_baselines`, H1 | DONE (noisy-OR beats GROUND-V4 on Bool-V4 — reported); exploratory Qwen2.5-32B CoT row added post-lock (DEVIATIONS.md) |
| W5 operating point dominated | Certified tier + credal tier as the system; crisp, band, WMC, strong Kleene, certified-only, ρ = 1, Fréchet, α sweep as ablations (T4); operating point by the pre-registered rule on CAL-CONF | T4, `ablations`, TA_operating_points | DONE |
| W6 certificates certify the easy part | Certificate carries α and the per-answer bound \|leaves(f)\|·α; H2 supported (conditional rate below the bound); joint form reported; bound conservative | T5, `H2`, `H2_joint` | DONE |
| W7 ecological validity | Residual openness ρ̂ from LVIS; PartialMix-LVIS; GPT-COCO real "other" nodes; policies; renaming (T9). **H4 (ρ̂ beats ρ = 1) not supported — effect in the opposite direction**, reported | `rho_hat`, `H4`, T9, TA_rho_hat | DONE (hypothesis failed, stated) |
| W8 pre-registration unverifiable | `PREREGISTRATION.md` + hash lock before outputs; `preregistration_v4.pdf`; every post-lock change in `GROUND_V4/prereg/DEVIATIONS.md` | prereg/ | PARTIAL — registry upload/URL BLOCKED (authors) |
| W9 fit and focus | Self-contained `paper_v4/` without version history | paper_v4 | DONE |
| Minor: "no training" vs trained calibrator | §4: "No component of the reasoner is trained. A logistic calibrator, conformal thresholds and two operating thresholds are fitted on development images." | 04_method.tex | DONE |
| Minor: tau grid vs selected values | CRC thresholds; selected values and rule in TA_operating_points | appendix | DONE |
| Minor: A0 not checked | A0 stated as an assumption; empirical co-labelling audit not run | 03_problem.tex, limitations | NOT DONE |
| Minor: two-image cost table | Exclusive-GPU cost run on 100 TEST images + 3 warm-up, W1–W4, p50/p95 (T7, TA_cost_extended) | `v4_cost.json` | DONE |
| Minor: related work | open-world KBQA, LLM DL/OWL reasoners, credal networks, conformal VQA, CEGIS | 11_related.tex | DONE |
| Minor: 7B translator unparseable | 32B translators; parse failures reported separately (T3 "parsed"); constrained-decoding grammar not implemented | T3 | PARTIAL |
