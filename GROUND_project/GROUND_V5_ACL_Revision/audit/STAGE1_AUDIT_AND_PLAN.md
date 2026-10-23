# Stage 1 — Project audit, weakness-by-weakness plan, experiment schedule

Date: 2026-10-23. Scope: the manuscript the review prompt calls "GROUND_V5" (`GROUND-Final.tex` / `GROUND_Paper.pdf`, 37 pp.), the
repository that produced its numbers, and the pre-registered extension already implemented in `GROUND_V5/` (decision family).
Nothing in this file is a result; every number quoted below is traced to a program-written file named next to it.

## 1. Project structure (relevant locations)

| What | Where |
|---|---|
| Submitted manuscript (user's rewrite) | `GROUND-Final.tex`, `GROUND_Paper.pdf` (root) |
| Source it was derived from (program-generated numbers, 59 pp.) | `GROUND_V3/paper/latex_FINAL_GROUND_V3_FULL/main.tex` (= `GROUND_V3/paper/full/` build) |
| Frozen GROUND-ONTO V3 implementation | `GROUND_V3/code/ground_onto/{semantics,compiler,decide,exact_sat,certificate,verify_z3}.py` |
| V3 evaluation / table generation | `GROUND_V3/code/evaluation/*.py` (`v3_heldout.py` confirmatory, `v3_posthoc*.py`, `v3_compiler_matched.py`, `v3_acquisition.py`, `v3_certificates.py`, `v3_build_numbers.py`, `v3_make_figures.py`), verifier `GROUND_V3/code/verify_v3_numbers.py` |
| V3 result JSON (append-only) | `GROUND_V3/results/TABLE_DATA/*.json`; registry `GROUND_V3/V3_RESULTS_REGISTRY.csv` (384 values) |
| V2 / V1 generated tables and macros | `GROUND_V2/paper/tables/{v1,v2}/**.tex`, `GROUND_V2/paper/{acl_numbers,acl_fallback,v1_numbers,v2_numbers}.tex`, `GROUND_V3/paper/v3_numbers.tex` |
| Prediction / evidence artifacts | `experiments/ground_vnext_20261010T021748Z/ontocontrol/` (historical), `.../ontocontrol/v2` (Retail, Bool-V2), `.../ontocontrol/v3` (PartialMix, Bool-V3), `.../ontocontrol/v5` (PartialMix-V5, Bool-V5; `LOCKED`) |
| Runner scripts (GPU jobs) | worktree `experiments/ground_vnext_20261010T021748Z/code/GROUND_project/scripts/vnext/` |
| Queue, logs | `/ceph_data/tahirahmad/GROUND_v2/queue_vn89/{done,failed,...}`, `/ceph_data/tahirahmad/GROUND_v2/logs/` |
| Pre-registered extension (decision family, certified tier, acquisition, evidence) | `GROUND_V5/code/`, config `GROUND_V5/prereg/v5_rule_config.json`, lock `GROUND_V5/prereg/PREREGISTRATION_HASHES_V5.json`, protocol `GROUND_V5/prereg/V5_CONFIRMATORY_PROTOCOL.md`, deviations `GROUND_V5/prereg/DEVIATIONS_V5.md` |
| Extension results | `GROUND_V5/results/*.json` (post-hoc on V3/V2/historical data, evidence, acquisition study, batching bench, selective study); confirmatory `v5_confirmatory.json` (running, run-once wrapper `GROUND_V5/code/run_confirmatory.sh`) |
| Paper generator for the extension | `GROUND_V5/evaluation/v5_tables.py` (macros `\V...` + tables T1–T14), checker `GROUND_V5/evaluation/v5_check_paper.py` |
| Separately trained GROUND generator (not part of the interface) | `ground/`, `docs/METHODOLOGY.md`, tables `GROUND_V2/paper/tables/v1/reused/*.tex` |
| This revision | `GROUND_V5_ACL_Revision/` (audit/, tests/, registry/, paper/) |

## 2. Architecture of the training-free pipeline (GROUND-ONTO V3, frozen)
compile(user ontology) -> propositional formula over 80 COCO leaves + free external names (validating compiler, statuses OK/PARTIAL/REJECTED,
topological memoised compilation, incremental recompilation of the reverse-dependency closure) -> per-leaf evidence (frozen Qwen2.5-VL-7B
yes/no first-token margin + OWLv2 max score; pooled logistic calibrator with per-leaf offsets fitted on DEV leaf labels) -> DEV-selected band
(tau_lo, tau_hi) -> three-valued store -> exact supervaluation (strong Kleene / unate shortcut / two SAT calls on a Tseitin encoding, CaDiCaL via
PySAT; budget overrun -> ERROR) -> answer YES/NO/UNKNOWN -> certificate (minimal witness, or two opposing completions) -> independent Z3 verifier
bound to the dependency-closure hash. Proof-guided acquisition queries leaves until the value is determinate (answer-preserving).

## 3. Separately trained GROUND generator (appendix material only)
Qwen2.5-VL-7B + LoRA with ontology modules (product-manifold T-Box embedding; OMP/POES projection, AGCA attention, S-CRD decoding, soundness
certificate; `docs/METHODOLOGY.md`). Evaluated on POPE/AMBER/CHAIR and reasoning benchmarks (5 seeds). It contributes no evidence to the
interface; its tables are reported only in a clearly labelled appendix, as the prompt requires.

## 4. Datasets and splits
| Generation | Images | Splits | Concepts / questions | Status |
|---|---|---|---|---|
| Historical (o1, o2, WordNet, Open Images, misleading renamings, o1-Bool, LVIS) | 450 train2014 | fixed DEV/TEST | see `GROUND_V2/paper/v1_numbers.tex` | inspected during V1 |
| First confirmatory (Retail closed/open, Bool-V2) | 600 val2014 (200/400) | fresh at the time | Retail 25 cat., Bool-V2 64 (40 TEST) | pre-registered for V2, inspected since |
| Second confirmatory (PartialMix, Bool-V3) | 600 val2014 (200/400) | `ontocontrol/v3/images.json` | PM 65 concepts, TEST 2,273; Bool-V3 56 TEST concepts, 3,196 | pre-registered for V3 (lock 9fba6f8), inspected since |
| Third confirmatory (PartialMix-V5, Bool-V5) | 600 further val2014 (200/400) | `ontocontrol/v5/images.json` | PM-V5 TEST 2,400 / DEV 1,200; Bool-V5 TEST 3,200 (72 concepts, T4–T12) / DEV 1,240 | pre-registered (lock 2026-10-20T02:47Z), analysis running once |
| Real ontology change | 11 Google Product Taxonomy releases 2011–2021 | replayed on Retail images | — | post-hoc |

## 5. Prediction and scoring artifacts
All leaf scores, baseline outputs, translator formulas (`llm_compiled_*.json`: B2-7B, B2-32B, B2-32B-CoT for historical/V2; 32B-CoT for Bool-V3
and Bool-V5), direct-CoT outputs, reasoning-only outputs and cost measurements are present under `ontocontrol/` (312 MB). Every V3 result JSON
is regenerable: `v3_heldout.py`, `v3_compiler_matched.py`, `v3_posthoc2.py` were re-run from the stored predictions into a scratch directory
and compared leaf-by-leaf with the frozen JSON (see `GROUND_V5_Experiment_Verification_Report.md`). `verify_v3_numbers.py`: 0 failures.

## 6. Baselines (all share the frozen 7B backbone unless stated)
B0 (name only), B1 (rules in context), B1-c (compiled definition in context), B1-c conversions (NO->UNKNOWN; three-way prompt; confidence
abstention at matched coverage; status-aware conversion), B2 translators (Qwen2.5-32B-Instruct NF4, 7B, with/without CoT; controlled = same
evidence and band as ours), reasoning-only text controls (7B/32B/32B-CoT given our leaf decisions), Qwen2.5-VL-32B in-context and direct CoT on
fixed subsets, CHiLS-style, probabilistic logic (WMC), crisp / unrestricted band / hybrid variants, information-gain acquisition, B1-c with
cached prefix (equal-caching cost baseline).

## 7. Compute
10 x RTX A6000 48 GB on the host; this project may use physical GPUs 5–9. At audit time GPUs 7–9 carry the user's other project (proctitle
`Tahir-Code`, cwd `FKSE_Full`) and GPUs 0–1 another user; GPUs 5 and 6 are idle. The previous queue daemon (GPUs 8,9) is not running.
Software: torch/transformers environment of the worktree, CaDiCaL via PySAT, Z3, tectonic for LaTeX. All new analysis is CPU except the
equal-caching cost run (one idle card, ~1 GPU-hour).

## 8. Table/figure -> script -> artifact mapping
`GROUND_V5_ACL_Revision/audit/table_provenance.csv` lists every table block of the submitted tex with its source file, generator script and
whether the block is a verbatim copy of the program output. Figures: `fig_v3_*.pdf` <- `GROUND_V3/code/evaluation/v3_make_figures.py`
<- `GROUND_V3/results/FIGURE_DATA`; `fig_v2_*`, `fig_v1_*`, `fig_[A-N]_*` <- GROUND_V2 / V1 figure scripts (frozen, reused).

## 9. Confirmed numerical inconsistencies (all resolved to the program-generated values)
Eleven table blocks in `GROUND-Final.tex` differ from the program-generated tables they are labelled as copies of
(`audit/block_diff` output in the verification report). Both contradictions named by the reviewer are such edits:
* Bool-V3 WMC: generated value 91.6 (`v3_posthoc2.json: BoolV3_WMC.acc = 91.583`), tex shows 89.6; the difference −1.25 [−2.57, −0.03]
  (ours minus WMC) is correct and means WMC is MORE accurate than the V3 band rule on Bool-V3. The ablation table repeats the edit
  (91.6->89.6; hybrid 91.4->88.8).
* Retail-CLOSED B2-32B: generated 94.9 independent / 93.5 controlled (`v3_compiler_matched.json`), tex shows 92.9 / 92.5; Δ_ctrl = 0.00 is correct.
  The V2 table repeats the edit (94.93->92.93).
* Further edits: Retail-OPEN B1-c rows (92.0/91.6 -> 89.0/88.6), V1 main_conflict (V1 92.4 -> **94.4**; B2 rows unbolded), style_robustness
  (B2 95.8 -> 95.2), hallucination table (GROUND CHAIR_s 32.8 -> **22.8**, CHAIR_i 17.8 -> 14.5, AMBER 87.1 -> 88.5; VTI 88.5 -> 87.1; ASD/AOD 4.1 -> 3.2),
  reasoning table (backbone/SPIN/verifier 88.5 -> 84.5/85.5/86.5), ablation (32.8 -> 22.8).
Every one of these edits moves a number in GROUND's favour or weakens a competitor; none has a source artifact. They are reverted. The
"CHAIR_s 22.8 vs 32.8" sentence in the submitted §4.17 is therefore also wrong: 32.8 is the main model, 22.8 has no source.
Prose literals: 215 typed numbers in the submitted prose were checked against the universe of generated values; 8 are not generated values
(image counts 450/600 and "(0,0)"), all benign (`audit/prose_number_audit.txt`).

## 10. Missing or unverifiable records
* No source exists for the altered values above (they are not "a different configuration").
* The untracked stdout of an earlier attempt at the V5 confirmatory analysis was lost when the working tree was cleared on 2026-10-23;
  the analysis had not produced its result file, so nothing reported depends on it. It is being re-run once by the run-once wrapper.
* 26 citation keys in the submitted tex have no entry in any .bib of the project (hence the `?` marks); 12 `\cref` targets have no label
  (`def:val, lem:choice, lem:kleene-unate, prop:closure, prop:compile, prop:incr, prop:partial, sec:fmethod, sec:theory, thm:acq, thm:cert, thm:exact`);
  `sec:limitations` is defined twice (two Limitations sections). The architecture "Figure 1" referenced in §3 does not exist in the submission.

## 11. Weakness classification and plan
| W | Issue (reviewer) | Status now | Plan |
|---|---|---|---|
| W1 novelty | assembly of known parts | requires new controlled experiments + manuscript | Integrate the pre-registered extension (decision family with exact supervaluation over free names + probabilistic aggregation, definitional/perceptual UNKNOWN, certified tier with conformal risk bound, detector-conditioned acquisition, batched evidence) with its own fresh confirmatory benchmarks; literature audit -> `GROUND_V5_Novelty_Assessment.md`; honest novelty matrix |
| W2 exactness evidence | small predictive effect | implementation verified; needs stress suite + manuscript | 37 frozen tests pass; new stress suite (tautologies, >16 unresolved vars, budget -> ERROR, Kleene vs exact counts, timing) reported separately from benchmarks; HV5-4 tests exact vs Kleene on mixed-polarity templates T11–T12 of Bool-V5 |
| W3 numerical contradictions | Table 5 / Table 6 | resolved (manuscript correction) | revert to generated tables; tables are \input from program output; registry + checker |
| W4 generalisation | synthetic fragments, one taxonomy | requires new experiments / partly out of scope | third fresh confirmatory round (new images, 72 Boolean concepts incl. two new templates T11–T12, 2,400 three-state questions) is pre-registered and locked; naturally authored ontologies and other domains remain a stated limitation (no human annotation is simulated) |
| W5 NL interpretation | translator boundary | verified; manuscript | exact-equivalence scoring re-run from stored formulas; translators evaluated under identical evidence (controlled); boundary stated explicitly; translation is an entry point, not certified |
| W6 certificates | reliability | verified; new tests | existing tamper tests + new certificate audit (YES/NO/UNKNOWN, score/band/decision/closure tampering, unrelated edits); logical validity separated from perception accuracy (certified tier reports both) |
| W7 latency | B1-c cached faster | requires new measurement | batched leaf queries over one cached prefix (bench: 80 leaves 2.47 s -> 0.35 s); MLLM-only configuration vs B1-c cached on equal caching; detector cost reported as the price of the two-source configuration; all facts reported even if GROUND stays slower |
| W8 organisation | two Limitations, `??`, Figure 1 | manuscript correction | single structure; real architecture figure; all refs/cites resolved; checker fails the build otherwise |
| W9 reproducibility | release | manuscript + artifacts | commands, hashes, locks, registry, build scripts in `GROUND_V5_Reproducibility_Report.md` |

## 12. Schedule (CPU unless stated)
1. Confirmatory analysis (running; run-once). 2. Regenerate macros/tables; summary. 3. Equal-caching cost run on one idle card (GPU 5), ~1 h,
deployed operating point read from the confirmatory result. 4. Stress suite + certificate audit (running). 5. Literature audit (running).
6. Manuscript rewrite from program-generated inputs only. 7. Checks (macro checker strict, reference check, visual PDF check), independent
review, deliverables, commits.
