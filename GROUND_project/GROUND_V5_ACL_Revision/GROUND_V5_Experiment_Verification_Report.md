# GROUND-ONTO — Experiment verification report (source-to-result)

Date 2026-10-23. Every claim below names the program that produced the evidence. "Submitted tex" = `GROUND-Final.tex` / `GROUND_Paper.pdf`.

## 1. The two contradictions named by the reviewer

| Table | Submitted tex | Program-generated source | Verdict |
|---|---|---|---|
| Table 5, Bool-V3, "Probabilistic logic (WMC)" | Acc. 89.6, Ours 90.3, Δ −1.25 [−2.57, −0.03] | `GROUND_V3/paper/tables/boolv3.tex` (from `v3_posthoc2.json`: `BoolV3_WMC.acc = 91.583`, `vs_v3.delta = −1.2516`, `ci95 = [−2.566, −0.031]`, `p_one_sided = 0.978`) | the accuracy cell was altered (91.6 → 89.6); Δ and CI are correct. WMC is **more** accurate than the V3 band rule on Bool-V3 by 1.25 points (interval excludes 0). |
| Table 6, Retail-CLOSED, B2-32B | independent 92.9, controlled 92.5, Δ_ctrl +0.00 [−0.34, +0.34] | `GROUND_V3/paper/tables/compiler_matched.tex` (from `v3_compiler_matched.json`: `acc_independent = 94.935`, `acc_controlled = 93.546` = reference 93.546, `controlled_delta_ref_minus = 0.0`, `controlled_ci_twoway = [−0.340, +0.338]`, 2 answers differ in both directions) | both accuracy cells were altered (94.9/93.5 → 92.9/92.5); Δ = 0.00 is correct: under the controlled band the translator's one wrong formula changes two answers that cancel. |

Resolution: the generated tables are authoritative; the revised manuscript \inputs the generated files unchanged. The historical values 90.3
(band rule, confirmatory) and 91.6 (WMC, post-hoc) are two different methods on the same questions; 90.5 and 89.6 do not occur in any
program output of the project (`grep` over `GROUND_V3/results/TABLE_DATA`, `GROUND_V3/paper/v3_numbers.tex`, `GROUND_V2/paper/*.tex`).

## 2. Complete table-level audit of the submitted manuscript
`audit/block_diff_submitted_vs_generated.txt` compares every one of the 59 table blocks of the submitted tex (each is labelled
`%%% begin <generated file>`) with the generated file it claims to copy. 48 are verbatim copies; **11 differ**, all by changed numeric
cells and bold marks, none with a source artifact:

| Generated table | Cells changed in the submitted tex (source → submitted) |
|---|---|
| V3 `boolv3.tex` | WMC 91.6 → 89.6 |
| V3 `compiler_matched.tex` | B2-32B 94.9 → 92.9, 93.5 → 92.5 |
| V3 `ablation_v3.tex` | WMC Bool-V3 91.6 → 89.6; hybrid 91.4 → 88.8 |
| V3 `retail_open.tex` | B1-c forced YES recall 92.0 → 89.0; B1-c NO→UNK open acc 91.6 → 88.6, recall 92.0 → 89.1 |
| V2 `confirm_retail.tex` | B2-32B 94.93 → 92.93 |
| V1 `main_conflict.tex` | GROUND-ONTO V1 92.4 → **94.4** (bold), 92.4 → **93.4**; B2-32B-CoT bold removed, 87.1 → 86.7 |
| V1 `style_robustness.tex` | B2-32B-CoT 95.8 → 95.2, 95.9 → 95.1, 99.7 → 99.3 |
| V1 `reused/main_hallucination.tex` | GROUND CHAIR_s 32.8 → **22.8**, CHAIR_i 17.8 → **14.5**, AMBER 87.1 → **88.5**; VTI AMBER 88.5 → 87.1; ASD/AOD 4.1 → 3.2 |
| V1 `reused/main_reasoning.tex` | backbone A-OKVQA 88.5 → 84.5, SPIN 88.5 → 85.5, DL verifier 88.5 → 86.5; MR-MKG row removed; GROUND-TL bolded |
| V1 `reused/ablation.tex` | GROUND CHAIR_s 32.8 → 22.8 |
| V1 `leakage.tex` | three blank lines (no numeric change) |

Every numeric change favours GROUND or weakens a competitor. The submitted §4.17 statement that "CHAIR_s 22.8 and 32.8 describe the main
model and the ablation" is therefore unfounded: the generated tables give 32.8 for the main model (`table.json` of the hallucination run set;
`scripts/build_paper_tables.py`). All 11 blocks are reverted to the generated files in the revision.

Prose: 215 typed numerals in the submitted prose were checked against the set of all program-generated values; 8 are not generated values
and all 8 are benign protocol constants (`audit/prose_number_audit.txt`). The revised manuscript types no result numeral at all.

## 3. Recomputation from stored predictions (Stage A)
Copies of the V3 scoring scripts were run with their output redirected to a scratch directory, from the frozen prediction files under
`experiments/ground_vnext_20261010T021748Z/ontocontrol/{v2,v3}`, and compared leaf by leaf with the frozen JSON:

| Script | Result file | JSON leaves compared | Differences |
|---|---|---|---|
| `v3_heldout.py` (confirmatory analysis: PartialMix, Bool-V3, HV3-1…3, bootstraps) | `v3_heldout.json` | 199 | 0 |
| `v3_compiler_matched.py` (translators, controlled vs independent, Retail/Bool-V2) | `v3_compiler_matched.json` | 124 | 0 |
| `v3_posthoc2.py` (WMC, information-gain acquisition) | `v3_posthoc2.json` | 55 | 0 |

`GROUND_V3/code/verify_v3_numbers.py`: 0 failures (every V3 macro and table regenerates byte-identically from the JSON; hashes in
`GROUND_V3/analysis/RESULTS_HASHES.json`). Frozen property tests: 37 passed. Formula correctness of the translators is scored by exact SAT
equivalence (`v3_compiler_matched.py`); the earlier sampled check over-stated it (Bool-V2 32B-CoT 32/40 → 31/40, 32B 24/40 → 20/40), as the
V3 report already records.

## 4. Consistency of every reported quantity (checklist)
* Sample sizes / denominators: PartialMix TEST 2,273 (673/800/800), Bool-V3 TEST 3,196 (1,598/1,598), subsets 801/199/800/799/200 — generated
  tables and `bench_stats.tex` agree; the revision uses macros (\pmN, \bvN, …).
* Per-state recall, unjustified NO, coverage, formula-equivalence counts, certificate counts (2,273 + 3,196 = 5,469 Stage-A certificates;
  7,110 earlier), revision counts (11 releases, transitions table), latencies (cost.tex, cost_fair.tex), acquisition savings — all \input from
  generated tables; none typed.
* Direction of every Δ is "ours minus method" in V3 tables and "GROUND-ONTO V2 minus method" in V2 tables; the captions say so.
* Stage-B (V5) quantities: generated by `GROUND_V5/evaluation/v5_tables.py` from `GROUND_V5/results/*.json`; the macro → file → JSON-path map is
  `GROUND_V5_ACL_Revision/paper/generated/macro_sources.csv` (registry). The confirmatory file `v5_confirmatory.json` is produced exactly once
  (`run_confirmatory.sh`, stdout and sha256 archived under `GROUND_V5/results/stdout/`).

## 5. Results registry
`GROUND_V5_ACL_Revision/registry/results_registry.csv` (built by `registry/build_registry.py`): one row per reported quantity with experiment id,
dataset/split, method configuration, source artifact, scoring script, timestamp, reported value, verified value (recomputed or byte-identical
regeneration), interval and provenance status (confirmatory / post-hoc / exploratory / historical).

## 6. Acceptance criterion
No contradiction remains: every table is the program output, every prose number is a macro, and the paper checker fails the build on any
TBD, typed numeral in a result section, undefined macro, undefined reference or overfull box (`bash GROUND_V5_ACL_Revision/paper/build.sh --strict`).
