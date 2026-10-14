# V3 experiment plan

Each experiment lists its hypothesis, data, controls, acceptance criterion and status (DONE / RUNNING / PENDING). The order follows the V3 scientific-priority order. Results are reported in `V3_RESULTS_REGISTRY.csv` and `V3_STATISTICAL_REPORT.md`.

| ID | Question / hypothesis | Data (status) | Controls | Acceptance criterion | Script | Status |
|---|---|---|---|---|---|---|
| E1 | The exact evaluator equals supervaluation for any number of undetermined leaves | random formulas; reference brute force or Z3 | V2 evaluator | 100% agreement; the reviewer's 17-tautology example returns T | `tests/test_v3_exact_and_certificates.py` | DONE |
| E2 | Correcting the evaluator changes no V2 answer (or every change is explained) | o1-Bool, Bool-V2, Retail, DEV and TEST (historical / inspected) | V2 `eval3` | every V3 answer equals the reference; list every V3≠V2 case | `v3_exact_compat.py` | DONE (0 changes) |
| E3 | Certificates are sound under an independent verifier and detect tampering | random ontologies; four benchmarks at scale | V2 verifier | 100% valid certificates verify; 100% of tampers rejected; timing and memory reported | tests; `v3_certificates.py` | DONE |
| E4 | V2 reproduces | every V2 analysis | — | identical JSON apart from timing fields | isolated re-run (`v2_reproduction_compare.json`) | DONE (2 benign differences explained) |
| E5 | Compilation vs operating point: controlled (same band and evaluator) vs independently tuned compilers | Retail, Bool-V2 (inspected; post-review) | B2-7B, B2-32B, B2-32B-CoT | report both settings, bands recorded, exact formula correctness | `v3_compiler_matched.py` | DONE |
| E6 | Proof-guided acquisition needs fewer evidence queries than DEV-prevalence order, with identical answers (exploratory) | o1-Bool, Bool-V2, Retail (inspected) | exhaustive, prevalence, random, uncertainty | 100% agreement; question-level bootstrap CI of the saving | `v3_acquisition.py` | DONE (exploratory) |
| **HV3-1** | Confirmatory form of E6 | **Bool-V3 TEST (new, frozen)** | as E6 | one-sided image-clustered bootstrap, Holm over HV3-1…HV3-3; 100% agreement | `v3_heldout.py` | DONE — supported (Holm p = 0.0005) |
| **HV3-2a/b/c** | Semantic three-state answers beat trivial conversions, a three-way prompt, and confidence abstention | **PartialMix TEST (new, frozen; YES/NO/UNKNOWN gold)** | (b) NO→UNKNOWN, (c) three-way prompt, (d) coverage-matched abstention | one-sided two-way bootstrap of three-state accuracy, Holm | `oc_v3_partial.py`, `v3_heldout.py` | DONE — supported (Holm p = 0.0005 each) |
| **HV3-3** | Replication of H1: V3 beats in-context B1-c on Boolean definitions | **Bool-V3 TEST** | B1-c 7B | one-sided two-way bootstrap, Holm | `v3_heldout.py` | DONE — supported (Holm p = 0.0005) |
| E7 | Bool-V3 descriptive: B2-32B-CoT controlled vs independent, formula correctness, direct CoT 7B | Bool-V3 TEST | — | no claim; report | `v3_heldout.py` | DONE (descriptive) |
| E8 | Open-reading controls and risk–coverage (Retail-OPEN) | Retail (inspected; post-review) | always-abstain-NO, forced→UNKNOWN, confidence abstention | report; no claim of superiority | `v3_open_and_failures.py` | DONE |
| E9 | Real ontology changes: incremental equals full, answer changes, evidence reuse, stale-certificate detection | 11 official Google Product Taxonomy versions (2011–2021) on V2 fresh images | synthetic edit streams (kept as stress tests) | incremental = full; stale certificates rejected; unchanged ones remain valid | `v3_real_versions.py` | DONE |
| E10 | Complete primary-pipeline cost (two-source evidence, exact reasoning, certificates) | 20 V2 fresh DEV images | B1-c, direct CoT, B2-32B-CoT compilation | measured medians and p95; baseline-favourable workloads disclosed | `oc_v3_cost.py` | RUNNING (V3COSTc; smoke passed) |
| E11 | Error taxonomy and ablations (exact vs Kleene, banded vs crisp, evidence sources) | Retail, Bool-V2 (post-review); PartialMix, Bool-V3 (after HV3) | — | categories reported separately | `v3_open_and_failures.py`, `v3_posthoc.py` | DONE (V3 TEST taxonomy + ablations post-hoc) |
| E12 | Additional independent ontology source | real taxonomy history (E9) | — | evaluated domain and coverage stated | E9 | DONE (same publisher, real versions); another publisher NOT FOUND, see W5 |
| E13 | Natural-language-to-ontology translation | — | — | — | — | NOT RUN (out of scope; stated as a limitation) |

## Exploratory analyses added after the confirmatory run (two internal review rounds)
| ID | Question | Script | Result file | Status |
|---|---|---|---|---|
| X1 | Probabilistic logic (WMC) on the same evidence | `v3_posthoc2.py` | `v3_posthoc2.json` | DONE — slightly more accurate than the band (reported as a loss) |
| X2 | Information-gain and prior-uncertainty acquisition orders; proof-guided fallback rate | `v3_posthoc2.py` | `v3_posthoc2.json` | DONE — information gain better than proof-guided (reported) |
| X3 | Reasoning-only baselines (our leaf decisions as text), 7B / 32B / 32B CoT | `oc_v3_reason.py`, `oc_v3_reason_cot.py`, `v3_posthoc3.py`, `v3_posthoc5.py` | `v3_posthoc3.json`, `v3_posthoc5.json` | DONE |
| X4 | Qwen2.5-VL-32B in context on V3 subsets | `oc_bool_gpu.py`, `oc_v3_partial.py` (OC_VLM32) | `v3_posthoc3.json` | DONE |
| X5 | Unrestricted band grid; determinacy + WMC hybrid | `v3_posthoc4.py` | `v3_posthoc4.json` | DONE |
| X6 | Certificate tampering on V3 TEST (incl. UNKNOWN certificates) | `v3_posthoc4.py` | `v3_posthoc4.json` | DONE — all rejected |
| X7 | Misleading real names on Bool-V3 | `v3_build_misleading.py`, `oc_bool_gpu.py`, `v3_posthoc5.py` | `v3_posthoc5.json` | DONE |
| X8 | B2 compilers on PartialMix; non-Qwen MLLM | — | — | NOT RUN (limitation) |
