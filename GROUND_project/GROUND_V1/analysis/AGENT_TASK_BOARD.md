# GROUND V1 — Agent task board

Agents are defined in `.claude/agents/ground-*.md` (A–H). Compute is limited to GPUs 8 and 9 through a single queue
(`/ceph_data/tahirahmad/GROUND_v2/queue_vn89`, tmux session `vn89_queue`). Status: TODO / RUNNING / DONE / BLOCKED / NOT PURSUED.

| ID | Agent | Task | Weakness | Depends | Status | Evidence / output |
|---|---|---|---|---|---|---|
| T01 | A Director | Repository discovery, V1 workspace, agent definitions | all | – | DONE | GROUND_V1/ tree, `.claude/agents/` |
| T02 | C Auditor | Provenance audit of the 26 tables/figures of the ACL draft | W9 | T01 | DONE | analysis/EXPERIMENT_PROVENANCE_AUDIT.md |
| T03 | F Stats | Leakage audit (ids + image bytes) and sensitivity | W9 | T01 | DONE | analysis/DATA_LEAKAGE_AUDIT.md, leakage_sensitivity.json |
| T04 | B Formal | Formal definitions: fragment F, y_T, E_ont, prior probe, name-attributable error | W1, W6 | T01 | DONE | methodology/FORMAL_DEFINITIONS.md |
| T05 | B Formal | Propositions P1–P7 with proofs | W2, W6 | T04 | DONE | methodology/THEORETICAL_RESULTS.md |
| T06 | E Onto | Aggregation study A0–A5, adaptive verification, FP dependence | W2 | T04 | DONE | aggregation.json (A4 DEV-selected) |
| T07 | E Onto | Open Images external hierarchy benchmark (build + leaves + B2 compiles) | W3 | T01 | DONE | ontocontrol/*_oi*, V1Gxoi/V1Cxoi/V1Txoi |
| T08 | E Onto | Open Images B0/B1/B1-c baselines | W3 | T07 | DONE | V1Bxoi |
| T09 | F Stats | Paired GROUND-ONTO vs B2-32B-CoT (cells, McNemar, error attribution) | W7 | T06 | DONE (OI rerun pending T07 CoT) | paired_vs_compiler.json |
| T10 | E Onto | Neutral renaming benchmark (_neu, _o2_neu): build | W1 | T01 | DONE | build_lexical.py OC_LEX_MODE=neutral |
| T11 | C Auditor | Neutral renaming: B0/B1/B1-c, 7B / 32B / 32B-CoT compiles | W1 | T10 | DONE | V1Bxneu, V1Bxo2neu, V1Cxneu(done), V1Gx*neu, V1Tx*neu |
| T12 | C Auditor | Rule-style suite (para, shuf, verbose, neg): B1/B1-c, 7B, 32B-CoT | W10 | T01 | DONE | V1S*, V1SC*, V1ST* |
| T13 | C Auditor | Direct multimodal CoT (7B) on the pre-registered 800 subsets: o1, o1-misleading, OI | W4 | T01 | DONE (truncation retry for lex pending) | V1Dx, V1Dxlex, V1Dxoi, V1DRx |
| T14 | C Auditor | Qwen2.5-VL-32B in-context (B1-c, subset) and VL-32B direct CoT | W4 | T01 | PARTIAL: o1/lex done; OI and 32B direct-CoT retry BLOCKED (GPUs 8/9 occupied by another user) | V1Vx*, V1VDx*, V1VDR* |
| T15 | F Stats | W1 name-intervention analysis (NI, transitions, prior-consistent errors, paired CIs) | W1 | T11 | DONE | name_intervention.json, rename_draws.json |
| T16 | F Stats | W10 style-robustness analysis | W10 | T12 | DONE | style_robustness.json |
| T17 | C Auditor | W4 compute-matched table (accuracy × seconds × tokens) | W4 | T13, T14 | PARTIAL | compute_matched.json |
| T18 | E Onto | W5 measured cost model: cold/warm cache, amortisation curve, 32B-CoT compile cost | W5 | logs | DONE | cost_model.json |
| T19 | E Onto | W6 reference fragment compiler + boundary tests (S1–S7, E1–E4) | W6 | T05 | DONE | code/v1_fragment_compiler.py, difficult_cases.json |
| T20 | D Model | Trained GROUND improvement track | W8 | – | NOT PURSUED (no DEV ablation identified a remedy; see W8) | – |
| T21 | A Director | Human-authored user ontologies | W3 | – | BLOCKED (needs human participants; none available) | – |
| T22 | G Writer | V1 LaTeX, sections 01–15, no appendix, FINAL_GROUND_V1.pdf | all | T15–T18 | DONE | paper/FINAL_GROUND_V1.pdf |
| T23 | H Reviewer | Independent NAACL review of V1 | all | T22 | DONE | reviews/V1_NAACL_REVIEW.md (2.5/5) |
| T24 | E Onto | Scene-level Boolean fragment + o1-Bool benchmark | W2/W6 | T05 | DONE | bool.json |
| T25 | C Auditor | Compiler stress set | W2/W6 | – | DONE | stress.json |
| T26 | F Stats | Two-way bootstrap / TOST equivalence | W7/W9 | – | DONE | equivalence.json |
| T27 | C Auditor | Renaming draws (neutral, misleading-absent, misleading-present) and strong prompt | W1/W4 | – | DONE | rename_draws.json, strong_prompt.json |
| T28 | E Onto | Selective second-source verification | W2 | – | DONE | selective.json |
