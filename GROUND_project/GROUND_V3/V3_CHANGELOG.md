# GROUND V3 changelog (relative to V2, tag `v2-final` = 149a1bd)

## Method (GROUND-ONTO V3)
- **Exact evaluator.** `eval3(..., "exact")`: strong Kleene → unate shortcut → two SAT calls (Tseitin, CaDiCaL via PySAT). The V2 16-leaf enumeration cap and the Kleene fallback are removed. Solver budget overrun → `ERROR` (never UNKNOWN). Files: `code/ground_onto/exact_sat.py`, `decide.py`.
- **Proof-guided evidence acquisition.** Next leaf = most prevalent observable leaf on which the SAT models of f and ¬f differ; stopping as soon as the exact value is determinate. Theorem 2 / Lemma 3.
- **Certificates.** Binding to the dependency-closure hash (`closure_hash`) instead of the whole ontology; deployed band is a verifier input; each decision recomputed from score + band; independent Z3 verifier (`verify_z3.py`) re-deriving the formula from raw definitions; REJECTED verified for every reason; malformed certificates rejected; UNKNOWN completions from SAT models.
- Unchanged: compiler, evidence layer (Qwen2.5-VL-7B margin + OWLv2, A4-plain calibrator fitted on historical DEV), banded decisions, band grid.

## Evaluation harness
- Formula equivalence for compiler correctness: exact SAT equivalence (`exact_sat.equivalent`) replaces 50,000-sample checking above 16 variables. Found after V2's results; it lowers baseline formula-correctness counts (Bool-V2 CoT 32/40 → 31/40, 32B 24/40 → 20/40) and changes no accuracy. Logged in `docs/HARNESS_CHANGELOG.md`.
- Compiler comparisons reported in two settings: controlled (V3 band + evaluator) and independently tuned (own DEV band).

## Data
- New: 600 COCO val2014 images (200 DEV / 400 TEST); PartialMix (three-state gold) and Bool-V3 (held-out templates T4–T10). Built by `scripts/vnext/build_v3_heldout.py`, gold verified for every question.
- New: 11 official Google Product Taxonomy releases (Web Archive) for real version history.

## Experiments (V3 GPU runs, queue vn89, GPUs 8–9)
V3Psmoke, V3L, V3W, V3P, V3Bb, V3Tb, V3Db, V3COSTsmoke, V3COSTc (V3COST cancelled before start because the exclusive-card rule could not be met under another user's resident job; resubmitted as V3COSTc). Commands and logs: `V3_EXECUTION_RUNBOOK.md`.

## Analyses
`v3_exact_compat.py`, `v3_certificates.py`, `v3_acquisition.py`, `v3_compiler_matched.py`, `v3_open_and_failures.py`, `v3_real_versions.py`, `v3_heldout.py` (confirmatory, run once), `v3_posthoc.py` (exploratory), `v3_results_registry.py`, `v3_stat_report.py`, `v3_build_numbers.py`, `v3_make_figures.py`, `verify_v3_numbers.py`.

## Manuscript
Rewritten from scratch as an 8-page ACL long paper (`GROUND_V3/paper/main.tex`, `FINAL_GROUND_V3.pdf`): prose organised by research question, new architecture figure, acquisition figure, PartialMix and Bool-V3 tables, proofs and extended results in a double-column appendix. All numbers are macros generated from result JSON.

## After two internal independent reviews
- Verifier: UNKNOWN certificates are self-contained (certified determined decisions must equal the store); verifier-side closure hash with its own traversal; docstring updated. +2 tests.
- New exploratory baselines/analyses: WMC, information-gain acquisition, reasoning-only (7B, 32B, 32B CoT), VL-32B in context, unrestricted band, determinacy + WMC hybrid, tampering on V3 TEST, misleading real names (see `V3_EXPERIMENT_PLAN.md`, X1–X8).
- Manuscript: claims narrowed (gains from symbolic evaluation; exactness/band/order give guarantees, not accuracy); losses to WMC and information gain reported in the abstract; nonce names and gold derivation disclosed; full-pipeline cost section; proofs for all statements in the appendix; related work extended (thorough semantics, OWA, WMC, DeepProbLog, Scallop, SBFE, VQA abstention).

## Tests
37 passing (17 V2 tests updated for closure semantics + 20 new).
