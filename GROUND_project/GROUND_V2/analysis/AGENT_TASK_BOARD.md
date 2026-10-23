# GROUND V2 — Agent Task Board

Agent definitions live in `.claude/agents/` and were reused from V1, with updated responsibilities:

| Agent | Role | Definition file |
|---|---|---|
| A | Research Director | `ground-research-director.md` |
| B | Formal Methods (new in V2) | `ground-formal-methods.md` |
| C | Novelty Researcher | `ground-novelty-formal.md` |
| D | GROUND Model Engineer | `ground-model-engineer.md` |
| E | GROUND-ONTO Engineer | `ground-onto-engineer.md` |
| F | Benchmark & Baseline Scientist | `ground-experiment-auditor.md` |
| G | Statistician | `ground-stats-auditor.md` |
| H | LaTeX/Writing | `ground-latex-writer.md` |
| I | Independent NAACL Reviewer | `ground-naacl-reviewer.md` |

**Rules**

- Each owner writes only its own deliverables. Others read them and do not edit them.
- Numbers come only from JSON written by programs (CLAUDE.md R1).

**Hardware (verified 2026-10-12 with `nvidia-smi` and the process list).** "8" and "9" are physical GPU indices on this one host. Another user's processes take about 14–24 GB on each.

- All V2 GPU work runs through the `vn89` queue (`scripts/vnext/submit89.sh`), which pins one job per card.
- 32B jobs use the exclusive-card marker.
- No process belonging to another user was touched.

Status values: TODO / RUNNING / DONE / BLOCKED (with reason).

| ID | Owner | Task | Deliverables | Depends on | Evidence required | Status |
|---|---|---|---|---|---|---|
| T01 | A | Full V1 audit and rerun | `analysis/V1_FULL_AUDIT.md`, `analysis/v1_rerun_hashes.txt` | – | Rerun hash comparison | DONE |
| T02 | B | Correct the propositions to match the code (M2) | `methodology/MATHEMATICAL_PROOFS_V2.md`, `code/ground_onto/*`, `code/tests/test_ground_onto_v2.py` | T01 | 15 property tests pass | DONE |
| T03 | B | One decision semantics (M3) | `methodology/FORMAL_SEMANTICS_V2.md`, `code/ground_onto/decide.py`, `results/TABLE_DATA/m3_semantics.json` | T02 | Fuzzy = banded Kleene on 1974/1974; sequential = exhaustive | DONE |
| T04 | C | Novelty audit; candidates A–D (M1) | `methodology/NOVELTY_AUDIT.md` | T02 | Prior-work table; each candidate validated or dropped | DONE (A, C kept; B narrowed; D dropped, see audit) |
| T05 | E | Certificates and verifier (candidate A) | `code/ground_onto/certificate.py`, tests | T02 | Soundness and tamper tests | DONE |
| T06 | E | Incremental compilation and evidence reuse (candidate C) | `code/ground_onto/compiler.py::apply`, `code/evaluation/v2_edits.py`, `results/TABLE_DATA/edits.json` | T02, V2E | Incremental = full on all versions; LLM recompilation cost | DONE (symbolic + fair incremental 32B-CoT, 4 bases) |
| T07 | F | Build the fresh confirmatory data | `scripts/vnext/build_v2_heldout.py`, `ontocontrol/v2/*`, `experiments/manifests/CONFIRMATORY_PROTOCOL.md` | – | Protocol frozen before any output (commit efd908f) | DONE |
| T08 | F | Fresh evidence (leaves and OWLv2) | `ontocontrol/v2/leaves_qwen7b.jsonl`, `owl_scores.jsonl` | T07 | Queue manifests V2L, V2W | DONE |
| T09 | F | Fresh baselines B0/B1/B1-c, compilers, direct CoT | `ontocontrol/v2/baselines_*`, `llm_compiled_*`, `direct_cot_*` | T07 | Jobs V2Br/Bb/Cr/Cb/Gr/Gb/Tr/Tb/Dr/Db | DONE (+ VL-32B subsets after review) |
| T10 | F | VL-32B direct CoT without truncation (M4) | `direct_cot*_vl32b_retry.jsonl` | – | Jobs V1VDRx, V1VDRxlex | DONE (no output truncated) |
| T11 | F | VL-32B on Open Images (M4) | `baselines_*_oi_vl32b`, `direct_cot_oi_vl32b` | – | Job V1Vxoi | DONE (sharded across GPUs 8/9) |
| T12 | F | CHiLS-style baseline (M4) | `scripts/vnext/oc_chils_subclasses.py`, `code/evaluation/v2_chils.py`, CHiLS rows in `v2_heldout.py` | V2CH | Same evidence, DEV thresholds | DONE (historical + Retail) |
| T13 | F | Baseline fairness audit | `analysis/BASELINE_FAIRNESS_AUDIT.md` | T09–T12 | Table of budgets, prompts and thresholds per method | DONE |
| T14 | G | Calibration analysis (M7) | `code/evaluation/v2_m7_calibration.py`, `results/CALIBRATION_ANALYSIS.md` | T03 | Class-conditional ECE, AUROC, reliability, recall framing, shift | DONE (incl. fresh-image shift) |
| T15 | G | Confirmatory statistics (M6, M9) | `code/evaluation/v2_heldout.py`, `results/STATISTICAL_RESULTS.md` | T08–T12 | Two-way bootstrap, TOST ±1.0, Holm H1–H3 | DONE (H2 corrected to the pre-registered tests after review) |
| T16 | E | Measured cost (M8) | `scripts/vnext/oc_v2_cost_measure.py`, `results/COST_ANALYSIS.md` | – | W1–W9 wall-clock including prefill | DONE |
| T17 | D | Diagnose the trained-GROUND gaps (M10) | `results/GROUND_BASELINE_GAP_ANALYSIS.md` | T01 | Existing controlled runs G06, G07, R2VAL, E29, E35, E37; length-matched CHAIR | DONE (scope revision; no win claimed) |
| T18 | F | Leakage and evaluation history | `analysis/DATA_LEAKAGE_AUDIT.md` | T07 | Exclusion lists and history of TEST use | DONE |
| T19 | A | Artifact package and verifier (M11) | `artifact/`, `scripts/verify_v2_numbers.py`, `analysis/REPRODUCIBILITY_AUDIT.md` | all results | Verifier exits 0 | DONE locally (self-tested); public anonymous link BLOCKED: needs owner account |
| T20 | H | Full-length paper | `paper/main.tex`, `paper/FINAL_GROUND_V2.pdf` | all | Every number macro-generated from JSON | DONE (FINAL_GROUND_V2.pdf) |
| T21 | H | NAACL submission build | `paper/FINAL_GROUND_V2_NAACL_SUBMISSION.pdf` | T20 | 8 pages + Limitations, anonymous | DONE (FINAL_GROUND_V2_NAACL_SUBMISSION.pdf) |
| T22 | I | Two reviews and a meta-review | `reviews/NAACL_REVIEWER_{1,2}.md`, `reviews/NAACL_META_REVIEW.md` | T20, T21 | Independent agent runs | DONE (2 reviews + response + meta-review) |
| T23 | A | Weakness tracker and final report | `analysis/REVIEWER_WEAKNESS_V2.md`, `V2_FINAL_REPORT.md` | all | One status per M-issue | DONE |
| T24 | H | V5 paper: post-hoc sections 09 (analysis) and 10 (what did not improve) | `paper_v5/sections/09_analysis.tex`, `paper_v5/sections/10_no_improvement.tex`, `GROUND_V5/evaluation/v5_tables.py` (T14_ahead, split T7, Ahead/Ev*Pct macros) | GROUND_V5/results/v5_{confirmatory_v3,posthoc_v2,posthoc_hist,acquisition_study,evidence_*,rule_study*}.json | Build: no undefined/TBD macro, no typed number, no overfull box from 09/10 (checker 2026-10-20); confirmatory paragraph left as TODO-CONFIRMATORY | DONE (post-hoc part; confirmatory pending run) |

| 2026-10-23 | Fable (main session) | ACL revision formal audit: stress suite, certificate audit, decision-family audit under GROUND_V5_ACL_Revision/tests (125 pass, 7 xfail documenting BUG-1 malformed-input KeyError) | done |
