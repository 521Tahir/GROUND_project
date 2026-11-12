# FINAL REPORT — GROUND NAACL revision (2026-10-08T07:30:54Z)
RUN_ROOT: /home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821

## 1. Experiment / issue status
| experiment | status |
|---|---|
| AUDIT_EVIDENCE_MAP | COMPLETE |
| T01 | COMPLETE (HUMAN_REVIEW_REQUIRED for semantic audit) |
| T06 | COMPLETE |
| T07 | COMPLETE |
| T11 | COMPLETE |
| T12 | COMPLETE |
| T02_T03_T05_T08_T09_T10_T13_T14 | COMPLETE |
| E1 | PARTIAL (reasoner + fixtures + ledger COMPLETE; HUMAN_REVIEW_REQUIRED for 3 packets) |
| E2 | COMPLETE |
| E3 | COMPLETE (claims s0-1, captions s0, recompilation arms) |
| E4 | COMPLETE (3 train-off retrainings; DEV sweep 15; 24 test evals + 3 movement analyses) |
| E5 | COMPLETE (automated metrics; human audit pending) |
| E6 | COMPLETE (POPE + caption oracles + abstention audit) |
| E7 | COMPLETE (identical fits per seed; coupling test 3/3) |
| E8 | COMPLETE (HermiT = closure: T_new 875/828/2423) |
| E9 | COMPLETE (POPE, AMBER-d, captions, cost; GQA/MMMU reused) |
| FIG | COMPLETE (figures/) |
| THEORY | COMPLETE (draft tex + scope doc) |
| MANUSCRIPT | COMPLETE as patches (no LaTeX source): REPLACEMENT_PATCHES.md Parts A-C, RESULTS_TEXT_DRAFT.md, CHANGELOG.md, WORKED_EXAMPLES.md |
| RELEASE | COMPLETE (release/ground_release.tar.gz, anonymised, local only) |
| E3b | COMPLETE (null; control nil) |
| E6b | COMPLETE |
| E9b | COMPLETE |
| FW | COMPLETE (no inference-time dependence) |
| T04b | COMPLETE |
| E12b | COMPLETE (shared card) |
| T14b | COMPLETE |
| AUDIT_OVERLAP | COMPLETE (0 overlap; E40 reused for mixture) |
| ARR_CHECK | COMPLETE |

Issues: 41 — PATCH: 13, PARTIAL: 4, RESOLVED: 22, UNRESOLVED: 1, CONFIRMED: 1

## 2. Key tables (regenerated from results JSON)
### table1
| Axiom type | Proposed | Accepted | Rejected: semantic (automated) | Rejected: coherence | Unresolved |
|---|---|---|---|---|---|
| Subsumption C ⊑ D | 35,648 | 31,130 | 4,518 | 0 | 0 |
| Disjointness C ⊓ D ⊑ ⊥ | 165,842 | 4,147 | 161,675 | 20 | 0 |
| Existential C ⊑ ∃r.D | 18,594 | 12,639 | 5,955 | 0 | 0 |
| Total | 220,084 | 47,916 | 172,148 | 20 | 0 |

- All 'semantic' decisions are AUTOMATED admission filters (sense-mapping, WordNet relatedness, person-role exclusion, VG min-count >= 5, VG within-image co-occurrence <= theta_dj=0.02, ConceptNet weight >= 2, curated NON_DISJOINT root list). NO human semantic review was performed: HUMAN_REVIEW_REQUIRED (blinded packets prepared under annotations/).
- Coherence rejections = TBox.validate(): 1 declared pair inconsistent with the hierarchy + 19 pairs that made a retained concept unsatisfiable; the validator is the project's own EL⊥ closure checker, not an external reasoner (E1 re-checks with HermiT via owlready2).
- Candidates 'proposed' = unique unordered pairs/triples emitted by any generator BEFORE filtering; sibling pairs under parents with > 60 children (54 parents, 726,800 pairs) were never proposed by the generator (scope exclusion, not a rejection).
- Frozen artifact check: concepts, subsumption and role axioms are reproduced exactly by the instrumented rebuild; disjointness reproduced exactly as an unordered set (frozen file stores 4,148 entries = 4,147 unique pairs; (animal, plant) appears in both orientations). The curvature-subtree label assignment (subtree_of) of the frozen file is NOT reproduced by the current builder (different partition) — provenance of that field is UNVERIFIED; it affects only which concepts share a learned curvature, not the axioms.
- Unresolved = 0 because the pipeline has no pending-review state; this is a statement about the automated pipeline, not evidence of exhaustive validation.

### table6
| Diagnostic | Rate (%) mean ± SD | n runs | n n/a | numerator / denominator (per run) |
|---|---|---|---|---|
| Nonempty extraction C_ext | 100.0 ± 0.0 | 5 | 0 | 200/200 ; 200/200 ; 200/200 ; 200/200 ; 200/200 |
| Assertion linking C_link | 100.0 ± 0.0 | 5 | 0 | 4065/4065 ; 3972/3972 ; 4097/4097 ; 4095/4095 ; 4209/4209 |
| Response eligibility C_elig | 100.0 ± 0.0 | 5 | 0 | 200/200 ; 200/200 ; 200/200 ; 200/200 ; 200/200 |
| Local pass P_local | 1.9 ± 0.6 | 5 | 0 | 78/4065 ; 84/3972 ; 44/4097 ; 109/4095 ; 67/4209 |
| Eligible joint pass P_joint|elig | 0.0 ± 0.0 | 5 | 0 | 0/200 ; 0/200 ; 0/200 ; 0/200 ; 0/200 |
| All-response joint pass P_joint,all | 0.0 ± 0.0 | 5 | 0 | 0/200 ; 0/200 ; 0/200 ; 0/200 ; 0/200 |

- Aggregation rule: per-run rates (each run = 200 COCO val2014 captions, max 256 new tokens, seed = Stage-II training seed 0-4, config A env gx23s_frozen_config_A), then mean ± sample SD over the 5 runs; zero-denominator runs would be excluded and counted as n/a (none here).
- LINKING RULE DISCLOSURE: the deployed certificate path links every completed assertion to the entity with maximal cached evidence for the current concept (ground/modules/scrd.py::_entity_in_scope; no score or separation threshold, no abstention). Hence R = A whenever the image ABox is non-empty and C_link = 100% is a property of the deployed linker, not evidence of linking precision. The manuscript's §III-E-b description (attention-scored link with development-selected score/separation thresholds) is NOT what the released code implements; see ISSUE I21.
- P_local = N_local / R (per-assertion local checks passed over linked assertions; equals the certified-assertion rate CCR_assert at margin m=0.05). P_joint,all = 0 in every run: joint verification additionally requires ALL local checks of a response to pass (Eq. 17), which never happens at CCR ≈ 2%; N_symbolic_fail counts responses whose accumulated per-entity assertion sets are jointly unsatisfiable under T_train (24-45 of 200).
- Per-run numerators/denominators are preserved in metrics.csv.

### table11
| Axiom type | Checked N_j | Passed P_j | Fidelity F_j |
|---|---|---|---|
| sub | 30146 | 28787 | 0.9549 |
| disj | 3302 | 3302 | 1.0000 |
| role | 9608 | 8986 | 0.9353 |
| overall | 43056 | 41075 | 0.9540 |

Deployed geometry = seed 0 (geometry_v23_s0); tolerance atol=0.0001 for inclusion predicates; disjointness = strict separation. Five-fit mean overall fidelity = 0.9572 (the manuscript's 0.957); seed-0 deployed = 0.9540. Hyperbolic cone diagnostics are NOT counted (reported separately: E46).

### table7
```
Method                                                       Elig%              Opp.            V⊥   R⊥ mean-of-ratios %   R⊥ ratio-of-means %     C⊥|elig %          A⊥          A⊑    Opp/output
Qwen2.5-VL-7B (frozen backbone)                       100.0±0.0(5)    2982.2±96.3(5)   42.0±4.8(5)          1.41±0.17(5)                 1.408   92.6±0.9(5)  4.8±1.5(5)  0.4±0.5(5)  5.96±0.19(5)
VCD                                                   100.0±0.0(5)   3297.2±112.6(5)   41.4±5.7(5)          1.25±0.14(5)                 1.256   92.2±0.8(5)  6.6±1.8(5)  0.6±0.9(5)  6.59±0.23(5)
OPERA                                                  97.7±0.5(5)    1662.8±88.5(5)   24.4±5.8(5)          1.48±0.39(5)                 1.467   95.8±1.1(5)  4.8±1.1(5)  0.2±0.4(5)  3.33±0.18(5)
SPIN                                                   99.4±0.3(5)   2167.6±140.1(5)   30.0±5.5(5)          1.38±0.19(5)                 1.384   94.4±1.1(5)  3.8±1.5(5)  0.0±0.0(5)  4.34±0.28(5)
MR-MKG                                                100.0±0.0(5)   2654.8±159.2(5)   37.0±4.2(5)          1.40±0.18(5)                 1.394   93.4±0.9(5)  5.4±1.1(5)  0.2±0.4(5)  5.31±0.32(5)
KG/Ontology-RAG                                       100.0±0.0(5)    2488.0±86.6(5)   30.6±4.7(5)          1.23±0.17(5)                 1.230   94.4±0.8(5)  4.6±1.1(5)  0.0±0.0(5)  4.98±0.17(5)
Post-hoc DL verifier                                  100.0±0.0(5)    2123.4±22.5(5)   24.8±5.3(5)          1.17±0.26(5)                 1.168   95.7±0.7(5)  4.0±1.6(5)  0.2±0.4(5)  4.25±0.05(5)
ASD/AOD (DEV direction)                               100.0±0.1(5)   2945.0±103.5(5)   38.2±7.3(5)          1.29±0.22(5)                 1.297   93.1±1.3(5)  5.0±1.9(5)  0.8±0.8(5)  5.89±0.21(5)
VTI (port)                                            100.0±0.1(5)   3671.8±122.7(5)   50.0±4.7(5)          1.36±0.10(5)                 1.362   90.9±0.9(5)  5.6±1.5(5)  0.2±0.4(5)  7.34±0.25(5)
GROUND-X v2.3 legacy conflict (v4.2.5, ground_gx23)   100.0±0.0(5)    1858.2±43.8(5)   27.0±6.2(5)          1.45±0.32(5)                 1.453   95.1±1.0(5)  6.4±1.7(5)  0.2±0.4(5)  3.72±0.09(5)
GROUND-X v2.3 deployed v4.2.7 config B (ground_gx23c8)   99.9±0.1(5)    1712.2±53.8(5)   19.6±4.6(5)          1.14±0.24(5)                 1.145   96.5±0.9(5)  5.0±1.7(5)  0.2±0.4(5)  3.42±0.11(5)
  shuffled ontology (control)                         100.0±0.0(5)   2782.4±114.0(5)   38.0±4.1(5)          1.37±0.15(5)                 1.366   93.2±0.9(5)  5.2±0.4(5)  0.2±0.4(5)  5.56±0.23(5)
  random geometry (control)                           100.0±0.0(5)    1858.2±43.8(5)   27.0±6.2(5)          1.45±0.32(5)                 1.453   95.1±1.0(5)  6.4±1.7(5)  0.2±0.4(5)  3.72±0.09(5)
  w/o S-CRD                                           100.0±0.0(3)    2854.0±72.3(3)   42.3±3.5(3)          1.48±0.09(3)                 1.483   92.3±0.6(3)  6.3±1.2(3)  0.3±0.6(3)  5.71±0.14(3)
  no T-Box reasoning (E29)                            100.0±0.0(3)    2649.0±35.0(3)   33.0±3.5(3)          1.25±0.13(3)                 1.246   93.9±0.5(3)  5.7±2.1(3)  0.7±1.2(3)  5.30±0.07(3)
  LoRA-only (E35)                                     100.0±0.0(3)   2984.7±131.3(3)   36.3±9.0(3)          1.21±0.25(3)                 1.217   93.1±1.9(3)  5.3±0.6(3)  0.0±0.0(3)  5.97±0.26(3)
  write-back (E35)                                     99.9±0.1(3)   2237.3±138.0(3)   29.3±7.6(3)          1.31±0.33(3)                 1.311   94.6±1.4(3)  4.3±3.2(3)  0.3±0.6(3)  4.47±0.28(3)
```


### table2
**Table 2.** Hallucination results (mean ± sample SD over 5 Stage-II seeds for GROUND; 5 harness seeds for deterministic baselines; n in parentheses). Block A = same backbone Qwen2.5-VL-7B, same files and harness. Bold = best mean in block A.

| Method | POPE-R F1↑ | POPE-P F1↑ | POPE-A F1↑ | CHAIR_s↓ | CHAIR_i↓ | AMBER-d F1↑ | MMHal↑ |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (frozen backbone) | 87.0±1.4 (5) | 85.8±1.5 (5) | 86.3±2.8 (5) | 33.4±2.1 (5) | 16.8±0.7 (5) | 87.4±0.5 (5) | 3.8±0.0 (5) |
| VCD | 87.9±2.3 (5) | 86.7±3.0 (5) | 87.6±2.7 (5) | 37.6±2.1 (5) | 18.5±0.7 (5) | 87.3±0.4 (5) | 3.8±0.1 (5) |
| OPERA | 87.7±1.4 (5) | 86.0±1.7 (5) | 86.9±2.4 (5) | **17.6±1.6 (5)** | **12.3±1.0 (5)** | 85.2±0.8 (5) | 3.2±0.0 (5) |
| SPIN | 86.9±1.5 (5) | 85.7±1.5 (5) | 86.4±2.7 (5) | 23.6±1.7 (5) | 14.7±0.3 (5) | 86.7±0.6 (5) | 3.2±0.0 (5) |
| MR-MKG | 88.8±0.8 (5) | 87.1±1.3 (5) | 86.8±2.5 (5) | 33.0±2.0 (5) | 16.5±1.0 (5) | 88.2±0.3 (5) | 2.8±0.5 (5) |
| KG/Ontology-RAG | 90.0±2.0 (5) | 85.4±1.3 (5) | 85.6±1.3 (5) | 29.3±2.3 (5) | 14.9±1.1 (5) | 84.2±0.5 (5) | 3.9±0.0 (5) |
| Post-hoc DL verifier | 87.0±1.4 (5) | 85.8±1.5 (5) | 86.3±2.8 (5) | 28.3±2.4 (5) | 15.2±0.9 (5) | 87.4±0.5 (5) | 3.8±0.1 (5) |
| ASD/AOD (DEV direction) | 85.2±2.0 (5) | 83.9±1.9 (5) | 85.3±3.3 (5) | 33.8±1.7 (5) | 16.9±1.0 (5) | 87.2±0.6 (5) | **4.1±0.0 (5)** |
| VTI (port, DEV directions) | 87.3±1.6 (5) | 86.4±1.4 (5) | 86.5±2.4 (5) | 35.0±2.5 (5) | 17.8±0.8 (5) | **88.5±0.6 (5)** | 3.9±0.0 (5) |
| GROUND (deployed v4.2.7: A=gx23s, B=gx23c8) | **91.1±1.5 (5)** | **89.5±1.3 (5)** | **88.3±2.2 (5)** | 32.8±1.7 (5) | 17.8±0.9 (5) | 87.1±0.6 (5) | 3.9±0.1 (5) |
| GROUND-X v2.3 legacy runtime (v4.2.5, ground_gx23) | 89.4±1.7 (5) | 88.2±1.1 (5) | 87.7±2.3 (5) | 32.4±2.6 (5) | 16.6±1.1 (5) | 87.4±0.7 (5) | 4.0±0.1 (5) |
| LLaVA-1.5-7B [other backbone, reference] | 86.1±2.6 (5) | 85.0±1.1 (5) | 81.9±4.2 (5) | 49.1±1.3 (5) | 25.3±0.6 (5) | 76.3±1.0 (5) | 2.5±0.0 (5) |
| LLaVA-NeXT-7B [other backbone, reference] | 88.2±1.9 (5) | 86.9±1.0 (5) | 86.9±1.9 (5) | 30.8±1.0 (5) | 16.0±0.9 (5) | 73.8±0.7 (5) | 3.4±0.0 (5) |
| InternVL2.5-8B [other backbone, reference] | 93.6±1.3 (5) | 90.1±0.7 (5) | 87.2±2.0 (5) | 31.1±2.9 (5) | 15.4±0.5 (5) | 82.8±0.8 (5) | 3.5±0.0 (5) |
| mPLUG-Owl3-7B [other backbone, reference] | 86.9±1.9 (5) | 86.6±1.2 (5) | 86.8±3.2 (5) | 24.1±1.3 (5) | 12.9±0.6 (5) | 90.0±0.4 (5) | 1.6±0.0 (5) |

- GROUND deployed = METHODOLOGY 4.2.7: POPE/AMBER-d from config A (ground_gx23s), CHAIR/MMHal from config B (ground_gx23c8, gamma_O = 8).
- Baseline rows are deterministic decoders: their '(5)' are five harness seeds (example order/subsample), not independent training runs.
- Other-backbone rows are reference only (ADR-006) and excluded from 'best'.

### table3
**Table 3.** Reasoning accuracy (benchmark-specific scoring; mean ± SD, n runs). Stage-II mixture includes the TRAIN splits of A-OKVQA, OK-VQA, GQA, ScienceQA-IMG and MuSLR (supervised, same-dataset); MMMU is unseen. MR-MKG retrieves external knowledge.

| Method | A-OKVQA | OK-VQA | GQA | ScienceQA-IMG | MMMU | MuSLR |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (frozen backbone) | 88.5±0.3 (5) | 71.7±2.7 (5) | 60.2±1.4 (5) | 88.2±1.4 (5) | 52.7±0.0 (5) | 58.9±0.4 (5) |
| VCD | 86.6±0.4 (5) | 64.7±2.6 (5) | 58.4±0.8 (5) | 86.6±1.2 (5) | 49.8±1.7 (5) | 53.9±3.0 (5) |
| OPERA | 83.6±0.5 (5) | 61.5±2.3 (5) | 59.7±1.5 (5) | 84.3±1.7 (5) | 49.9±0.0 (5) | 55.5±0.5 (5) |
| SPIN | **88.5±0.3 (5)** | 61.8±3.1 (5) | 58.8±1.0 (5) | 88.1±1.4 (5) | 52.7±0.0 (5) | 59.0±0.4 (5) |
| MR-MKG | 88.3±0.4 (5) | **75.3±2.0 (5)** | **63.5±0.6 (5)** | **93.7±0.7 (5)** | **54.2±0.2 (5)** | **65.9±3.0 (5)** |
| KG/Ontology-RAG | 82.8±0.4 (5) | 48.5±1.7 (5) | 50.8±1.1 (5) | 85.9±1.6 (5) | 46.3±0.0 (5) | 62.7±0.3 (5) |
| Post-hoc DL verifier | 88.5±0.3 (5) | 71.7±2.7 (5) | 60.2±1.4 (5) | 88.2±1.4 (5) | 52.7±0.0 (5) | 58.9±0.4 (5) |
| ASD/AOD (DEV direction) | 88.1±1.8 (5) | 71.3±2.5 (5) | 59.9±1.1 (5) | 86.9±1.7 (5) | 53.1±0.0 (5) | 58.1±1.0 (5) |
| VTI (port, DEV directions) | 87.4±0.4 (5) | 64.8±2.7 (5) | 58.3±1.2 (5) | 87.5±0.8 (5) | 52.4±0.0 (5) | 58.2±0.3 (5) |
| GROUND (deployed v4.2.7, ground_gx23s) | 88.4±0.3 (5) | 71.6±2.9 (5) | 60.1±1.1 (5) | 88.2±1.4 (5) | 53.0±0.3 (5) | 58.8±0.3 (5) |
| GROUND-X v2.3 legacy runtime (ground_gx23) | 88.4±0.3 (5) | 71.6±2.9 (5) | 60.1±1.1 (5) | 88.2±1.4 (5) | 53.0±0.3 (5) | 58.8±0.3 (5) |
| GROUND-TL (task-LoRA → modules, ablation) | 87.6±0.5 (5) | 75.1±1.3 (5) | 63.5±0.8 (5) | 93.6±0.9 (5) | 54.5±0.4 (5) | 66.6±2.2 (5) |
| LLaVA-1.5-7B [other backbone, reference] | 79.8±0.5 (5) | 64.1±0.8 (5) | 59.0±0.9 (5) | 65.7±1.1 (5) | 36.1±0.0 (5) | 59.4±0.3 (5) |
| LLaVA-NeXT-7B [other backbone, reference] | 82.8±0.3 (5) | 68.0±0.6 (5) | 63.3±0.9 (5) | 72.0±1.0 (5) | 37.9±0.0 (5) | 58.1±0.4 (5) |
| InternVL2.5-8B [other backbone, reference] | 87.2±0.4 (5) | 77.1±0.7 (5) | 62.0±0.5 (5) | 98.2±0.3 (5) | 56.4±0.0 (5) | 58.8±0.2 (5) |
| mPLUG-Owl3-7B [other backbone, reference] | 88.7±0.3 (5) | 78.5±1.7 (5) | 63.6±0.7 (5) | 95.5±0.4 (5) | 50.1±0.0 (5) | 62.4±0.4 (5) |

- Supervised same-dataset evaluation (all but MMMU) is NOT zero-shot transfer.
- Bold = best mean among same-backbone rows incl. MR-MKG (which leads 5/6).

### table13
**Table 13.** Paired differences, ground_gx23s (deployed v4.2.7) minus comparator; image-clustered paired bootstrap (B=10000), matched seeds; Holm over 70 comparisons; seed dispersion is reported separately in Tables 2/3 (mean ± SD over Stage-II seeds).

| Comparison | Δ (pp) | 95% CI | p (raw) | p (Holm) | n questions | n images | seeds |
|---|---|---|---|---|---|---|---|
| POPE accuracy vs qwen2_5_vl_7b | +2.38 | [+1.42, +3.33] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs qwen2_5_vl_7b | +4.18 | [+2.78, +5.74] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs qwen2_5_vl_7b | +3.71 | [+2.32, +5.19] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs qwen2_5_vl_7b | +1.91 | [+0.44, +3.42] | 0.0140 | 0.4092 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs vcd | +1.50 | [+0.66, +2.38] | 0.0002 | 0.0084 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs vcd | +3.22 | [+2.02, +4.54] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs vcd | +2.76 | [+1.42, +4.15] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs vcd | +0.52 | [-0.81, +1.85] | 0.4284 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs opera | +2.00 | [+1.11, +2.93] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs opera | +3.46 | [+2.18, +4.86] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs opera | +3.51 | [+2.14, +4.95] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs opera | +1.37 | [-0.15, +2.91] | 0.0780 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs spin | +2.42 | [+1.48, +3.41] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs spin | +4.24 | [+2.80, +5.82] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs spin | +3.83 | [+2.42, +5.37] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs spin | +1.82 | [+0.34, +3.34] | 0.0162 | 0.4536 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs mrmkg | +1.56 | [+0.67, +2.49] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs mrmkg | +2.32 | [+1.01, +3.66] | 0.0006 | 0.0234 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs mrmkg | +2.42 | [+1.19, +3.73] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs mrmkg | +1.42 | [+0.12, +2.74] | 0.0306 | 0.7956 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs kg_rag | +2.54 | [+1.40, +3.70] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs kg_rag | +1.13 | [-0.42, +2.70] | 0.1542 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs kg_rag | +4.05 | [+2.34, +5.83] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs kg_rag | +2.69 | [+0.96, +4.43] | 0.0030 | 0.1020 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs posthoc_verifier | +2.38 | [+1.45, +3.34] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs posthoc_verifier | +4.18 | [+2.76, +5.73] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs posthoc_verifier | +3.71 | [+2.31, +5.18] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs posthoc_verifier | +1.91 | [+0.43, +3.44] | 0.0080 | 0.2560 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs aod | +4.60 | [+3.52, +5.71] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs aod | +6.02 | [+4.39, +7.81] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs aod | +5.56 | [+3.95, +7.24] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs aod | +2.88 | [+1.25, +4.55] | 0.0006 | 0.0234 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs vti | +2.12 | [+1.20, +3.06] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs vti | +3.84 | [+2.44, +5.39] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs vti | +3.07 | [+1.75, +4.45] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs vti | +1.71 | [+0.18, +3.26] | 0.0282 | 0.7614 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs ground_gx23 | +0.84 | [+0.18, +1.54] | 0.0132 | 0.4092 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs ground_gx23 | +1.72 | [+0.75, +2.85] | 0.0004 | 0.0160 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs ground_gx23 | +1.32 | [+0.41, +2.25] | 0.0044 | 0.1452 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs ground_gx23 | +0.54 | [-0.52, +1.62] | 0.3154 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs ground_gx23s_nofusion | +2.37 | [+1.28, +3.45] | 0.0002 | 0.0084 | 3000 | 499 | [0, 1, 2] |
| POPE f1_random vs ground_gx23s_nofusion | +4.37 | [+2.80, +6.02] | 0.0000 | 0.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_popular vs ground_gx23s_nofusion | +3.72 | [+1.94, +5.61] | 0.0000 | 0.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_adversarial vs ground_gx23s_nofusion | +1.95 | [+0.05, +3.89] | 0.0460 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE accuracy vs ground_gx23s_notbox | +0.14 | [-0.26, +0.56] | 0.5044 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs ground_gx23s_notbox | +0.43 | [-0.07, +1.18] | 0.2080 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs ground_gx23s_notbox | +0.13 | [-0.42, +0.67] | 0.6216 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs ground_gx23s_notbox | +0.07 | [-0.50, +0.62] | 0.8074 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs ground_e35_writeback_v427 | +0.00 | [-0.66, +0.68] | 1.0000 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_random vs ground_e35_writeback_v427 | +0.02 | [-1.10, +1.11] | 0.9782 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_popular vs ground_e35_writeback_v427 | +0.62 | [-0.29, +1.55] | 0.1866 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_adversarial vs ground_e35_writeback_v427 | -0.35 | [-1.39, +0.70] | 0.5200 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE accuracy vs ground_gx23_notbox | +0.80 | [+0.16, +1.47] | 0.0132 | 0.4092 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs ground_gx23_notbox | +1.70 | [+0.73, +2.81] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs ground_gx23_notbox | +1.46 | [+0.56, +2.43] | 0.0008 | 0.0280 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs ground_gx23_notbox | +0.30 | [-0.73, +1.40] | 0.5796 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs ground_e35_lora_only | +1.97 | [+0.89, +3.08] | 0.0006 | 0.0234 | 3000 | 499 | [0, 1, 2] |
| POPE f1_random vs ground_e35_lora_only | +3.17 | [+1.76, +4.70] | 0.0000 | 0.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_popular vs ground_e35_lora_only | +1.51 | [-0.10, +3.17] | 0.0678 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_adversarial vs ground_e35_lora_only | +3.33 | [+1.40, +5.34] | 0.0006 | 0.0234 | 3000 | 499 | [0, 1, 2] |
| POPE accuracy vs ground_e35_writeback | +0.50 | [-0.23, +1.25] | 0.2162 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_random vs ground_e35_writeback | +0.93 | [-0.26, +2.17] | 0.1268 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_popular vs ground_e35_writeback | +1.13 | [-0.03, +2.33] | 0.0594 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_adversarial vs ground_e35_writeback | +0.05 | [-1.00, +1.15] | 0.9244 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| gqa vs qwen2_5_vl_7b | -0.14 | [-0.34, +0.06] | 0.1890 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |
| scienceqa vs qwen2_5_vl_7b | +0.08 | [-0.02, +0.20] | 0.2082 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |
| mmmu vs qwen2_5_vl_7b | +0.33 | [+0.00, +0.68] | 0.0644 | 1.0000 | 4235 |  | [0, 1, 2, 3, 4] |
| aokvqa vs qwen2_5_vl_7b | -0.06 | [-0.14, +0.00] | 0.0942 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |
| okvqa vs qwen2_5_vl_7b | -0.09 | [-0.31, +0.12] | 0.3774 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |
| muslr vs qwen2_5_vl_7b | -0.06 | [-0.28, +0.14] | 0.6262 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |

### tableE5
```
Method                                            CHAIR_s↓      CHAIR_i↓         words  obj mentions   correct/cap        obj P↑        obj R↑        obj F1    refusal%
Qwen2.5-VL-7B (frozen)                         33.4±2.1(5)   16.8±0.7(5)  152.7±1.8(5)  2.62±0.12(5)  2.18±0.10(5)   83.2±0.7(5)   68.5±0.6(5)   75.1±0.4(5)  0.0±0.0(5)
VCD                                            37.6±2.1(5)   18.5±0.7(5)  152.2±2.2(5)  2.68±0.12(5)  2.18±0.10(5)   81.5±0.7(5)   68.6±0.8(5)   74.5±0.7(5)  0.0±0.0(5)
OPERA                                          17.6±1.6(5)   12.3±1.0(5)   80.9±2.3(5)  1.71±0.08(5)  1.50±0.07(5)   87.7±1.0(5)   47.1±1.1(5)   61.3±0.9(5)  0.0±0.0(5)
SPIN                                           23.6±1.7(5)   14.7±0.3(5)  115.2±2.8(5)  2.06±0.13(5)  1.76±0.12(5)   85.3±0.3(5)   55.2±1.8(5)   67.0±1.4(5)  0.0±0.0(5)
MR-MKG                                         33.0±2.0(5)   16.5±1.0(5)  129.3±4.9(5)  2.60±0.12(5)  2.17±0.11(5)   83.5±1.0(5)   68.2±0.9(5)   75.1±0.9(5)  0.0±0.0(5)
KG/Ontology-RAG                                29.3±2.3(5)   14.9±1.1(5)  135.0±1.9(5)  2.48±0.11(5)  2.11±0.09(5)   85.1±1.1(5)   66.2±0.9(5)   74.5±0.9(5)  0.0±0.0(5)
Post-hoc DL verifier                           28.3±2.4(5)   15.2±0.9(5)  127.2±1.2(5)  2.33±0.11(5)  1.97±0.10(5)   84.8±0.9(5)   62.0±0.8(5)   71.6±0.6(5)  0.0±0.0(5)
ASD/AOD                                        33.8±1.7(5)   16.9±1.0(5)  152.0±2.6(5)  2.60±0.11(5)  2.16±0.09(5)   83.1±1.0(5)   67.9±0.6(5)   74.7±0.6(5)  0.0±0.1(5)
VTI                                            35.0±2.5(5)   17.8±0.8(5)  156.6±1.2(5)  2.62±0.10(5)  2.15±0.08(5)   82.2±0.8(5)   67.7±1.1(5)   74.2±0.8(5)  0.0±0.0(5)
GROUND deployed v4.2.7 config B (gx23c8)       32.8±1.7(5)   17.8±0.9(5)  153.9±1.1(5)  2.36±0.08(5)  1.94±0.08(5)   82.2±0.9(5)   60.8±0.4(5)   69.9±0.6(5)  0.0±0.0(5)
  oracle concept support (E6, captions)        32.7±0.3(3)   18.6±0.4(3)  153.8±1.0(3)  2.33±0.09(3)  1.90±0.08(3)   81.4±0.4(3)   60.6±1.1(3)   69.4±0.7(3)  0.0±0.0(3)
  oracle ABox (E6, captions)                   30.8±2.9(3)   17.1±2.2(3)  158.6±1.1(3)  2.31±0.09(3)  1.92±0.07(3)   82.9±2.2(3)   61.2±0.7(3)   70.4±0.6(3)  0.0±0.0(3)
  oracle concepts + ABox (E6)                  32.0±2.8(3)   17.3±2.2(3)  158.3±1.3(3)  2.32±0.11(3)  1.92±0.10(3)   82.7±2.2(3)   61.4±1.3(3)   70.5±1.2(3)  0.0±0.0(3)
LLaVA-1.5-7B frozen                            49.1±1.3(5)   25.3±0.6(5)   82.6±1.1(5)  3.30±0.12(5)  2.47±0.10(5)   74.7±0.6(5)   77.5±0.9(5)   76.1±0.7(5)  0.0±0.0(5)
LLaVA-1.5 + GROUND legacy (E06)                48.9±0.9(5)   25.6±0.3(5)   83.0±1.1(5)  3.32±0.15(5)  2.48±0.11(5)   74.4±0.3(5)   77.8±1.2(5)   76.1±0.7(5)  0.0±0.0(5)
LLaVA-1.5 + GROUND config B v4.2.7 (E9)        48.9±0.9(5)   25.6±0.3(5)   83.0±1.1(5)  3.32±0.15(5)  2.48±0.11(5)   74.4±0.3(5)   77.8±1.2(5)   76.1±0.7(5)  0.0±0.0(5)
GROUND-X v2.3 legacy (gx23)                    32.4±2.6(5)   16.6±1.1(5)  152.1±1.5(5)  2.44±0.10(5)  2.04±0.09(5)   83.4±1.1(5)   64.0±0.6(5)   72.5±0.7(5)  0.0±0.0(5)
  w/o S-CRD (v4.2.5)                           33.9±0.4(3)   16.7±0.7(3)  151.7±2.2(3)  2.56±0.11(3)  2.13±0.11(3)   83.3±0.7(3)   68.1±1.1(3)   74.9±0.9(3)  0.0±0.0(3)
  shuffled ontology                            33.3±2.3(5)   16.7±0.8(5)  152.1±2.0(5)  2.60±0.13(5)  2.17±0.12(5)   83.3±0.8(5)   68.1±1.0(5)   74.9±0.8(5)  0.0±0.0(5)
  no T-Box (E29)                               33.3±0.8(3)   16.9±0.8(3)  151.0±2.1(3)  2.57±0.10(3)  2.13±0.09(3)   83.1±0.8(3)   68.1±0.7(3)   74.9±0.5(3)  0.0±0.0(3)
  LoRA-only (E35)                              34.7±1.1(3)   17.6±1.5(3)  155.5±4.4(3)  2.59±0.06(3)  2.14±0.08(3)   82.4±1.5(3)   68.3±0.1(3)   74.7±0.7(3)  0.0±0.0(3)
  write-back (E35)                             33.8±3.7(3)   18.0±1.1(3)  164.6±3.2(3)  2.43±0.12(3)  1.99±0.09(3)   82.0±1.1(3)   63.7±0.6(3)   71.7±0.3(3)  0.1±0.1(3)
  oracle ABox (E37)                            31.1±2.1(3)   16.4±0.5(3)  155.6±2.6(3)  2.43±0.11(3)  2.03±0.10(3)   83.6±0.5(3)   64.9±1.3(3)   73.1±0.9(3)  0.0±0.0(3)
```


### table_runtime
```
Method                                                          ms/token ↓      tokens/s ↑    prefill ms ↓       peak GB ↓        GPUs
Qwen2.5-VL-7B (backbone)                                       25.1±0.0(3)     38.2±0.1(3)    197.4±1.0(3)     15.6±0.0(3)       8,6,8
GROUND deployed (η=0 fast path, v4.2.5 run)                    37.9±0.0(3)     25.2±0.0(3)    337.9±0.7(3)     17.0±0.0(3)       8,8,8
GROUND earlier implementation (zero step computed)            120.5±0.0(1)      8.1±0.0(1)    443.1±0.0(1)     17.0±0.0(1)           6
VCD                                                            50.0±0.2(3)     19.1±0.1(3)    465.8±2.3(3)     15.8±0.0(3)       9,9,9
OPERA                                                          66.1±0.0(3)     13.3±0.0(3)    852.1±0.4(3)     16.4±0.0(3)       9,9,9
SPIN                                                           28.9±0.1(3)     33.2±0.1(3)    201.1±0.7(3)     15.6±0.0(3)       9,9,9
Post-hoc verifier                                              36.4±0.0(3)     26.4±0.0(3)    194.3±0.1(3)     15.6±0.0(3)       9,9,9
GROUND deployed v4.2.7 config A, η=0 (E11b)                    29.4±0.1(3)     32.1±0.1(3)    340.7±1.5(3)     17.0±0.0(3)       7,7,7
GROUND v4.2.7 config A, POES η×1 (E11b)                       111.5±2.1(3)      8.8±0.2(3)    469.5±5.4(3)     17.0±0.0(3)       8,7,8
LLaVA-1.5-7B backbone (E11b)                                   25.5±0.1(3)     37.8±0.2(3)    114.2±1.0(3)     13.6±0.0(3)       6,9,6
LLaVA-1.5 + GROUND config A, η=0 (E11b)                        31.3±0.1(3)     29.6±0.1(3)    297.5±2.2(3)     15.3±0.0(3)       5,7,9
```

Batch 1, 20 COCO images, 256 new tokens, bf16 backbone, fp32 geometry, GPU-synchronised timing; E11 on an idle A6000; E11b cards may be shared with other users' processes (upper bounds).


## 3. New experiments
### E11b_cost
# E11b — inference cost of the deployed v4.2.7 path (η = 0) vs nonzero POES (η×1)

```
Method                                                          ms/token ↓      tokens/s ↑    prefill ms ↓       peak GB ↓        GPUs
Qwen2.5-VL-7B (backbone)                                       25.1±0.0(3)     38.2±0.1(3)    197.4±1.0(3)     15.6±0.0(3)       8,6,8
GROUND deployed (η=0 fast path, v4.2.5 run)                    37.9±0.0(3)     25.2±0.0(3)    337.9±0.7(3)     17.0±0.0(3)       8,8,8
GROUND earlier implementation (zero step computed)            120.5±0.0(1)      8.1±0.0(1)    443.1±0.0(1)     17.0±0.0(1)           6
VCD                                                            50.0±0.2(3)     19.1±0.1(3)    465.8±2.3(3)     15.8±0.0(3)       9,9,9
OPERA                                                          66.1±0.0(3)     13.3±0.0(3)    852.1±0.4(3)     16.4±0.0(3)       9,9,9
SPIN                                                           28.9±0.1(3)     33.2±0.1(3)    201.1±0.7(3)     15.6±0.0(3)       9,9,9
Post-hoc verifier                                              36.4±0.0(3)     26.4±0.0(3)    194.3±0.1(3)     15.6±0.0(3)       9,9,9
GROUND deployed v4.2.7 config A, η=0 (E11b)                    29.4±0.1(3)     32.1±0.1(3)    340.7±1.5(3)     17.0±0.0(3)       7,7,7
GROUND v4.2.7 config A, POES η×1 (E11b)                       111.5±2.1(3)      8.8±0.2(3)    469.5±5.4(3)     17.0±0.0(3)       8,7,8
```

Batch 1, 20 COCO images, 256 new tokens, bf16 backbone, fp32 geometry, GPU-synchronised timing; E11 on an idle A6000; E11b cards may be shared with other users' processes (upper bounds).

Config A (no S-CRD) at η = 0: 29.4 ms/token, 32.1 tokens/s, prefill 341 ms, 17.0 GB (3 repeats, GPU 7 shared with another user's process → upper bound). POES η×1: 111.5 ± 2.1 ms/token, 8.8 tokens/s, prefill 470 ms — the gradient pullback costs ≈ 3.8× decode latency; the deployed path pays prefill (+73%) for the ABox lens and ≈ 17% decode overhead over the backbone (25.1 ms/token, idle card).


### E12b_agca_scaling_d128
# E12b — AGCA attention-bias scaling benchmark at the deployed dimension (d_E = d_H = 128)

Source JSON: `/ceph_data/tahirahmad/GROUND_v2/results/E12b/E12b_agca_scaling_s0/metrics.json` (run `E12bd128_b83203f4b5_s0`, GPU 6, shared card at run time; kernel microbenchmark, single process, bf16). Manifest: {"run_id": "E12b_agca_scaling_s0", "exp": "E12b", "model": "agca_bench"}

Resolves I28: the reviewed Figure 6 was produced at d=64 / 4 subtrees; this run uses the deployed d=128. `figures/fig_scaling.pdf` now reads this file (fig_results.py prefers E12b when present).

| |N_C| | dense N×N (ms / peak GB) | sparse top-k gather | rank-r signature |
|---|---|---|---|
| 1,000 | 177.93 ms / 11.21 GB | 80.05 ms / 5.88 GB | 0.55 ms / 0.01 GB |
| 10,000 | OOM | 81.96 ms / 5.90 GB | 0.32 ms / 0.03 GB |
| 30,000 | OOM | 81.29 ms / 5.94 GB | 0.32 ms / 0.07 GB |
| 100,000 | OOM | 81.19 ms / 6.07 GB | 0.55 ms / 0.20 GB |

Finding (as measured): the dense form runs only at 1k concepts and is OOM at 10k and above on a 48 GB A6000; the sparse gather is flat at roughly 80-82 ms and about 6 GB regardless of |N_C|; the rank-r signature is 0.3-0.55 ms with memory growing linearly (0.01 → 0.20 GB at 100k). The card was shared with another tenant's job during the run (exclusive marker removed), so absolute latencies carry an unquantified interference term; the ordering and the OOM boundary do not depend on it. Caption must disclose: d=128, kernel-only (not end-to-end decode), bf16, k_v/k_c as in the manifest, single seed (microbenchmark).


### E1_ontology_ledger
# E1/T01 — Table 1 candidate ledger (instrumented rebuild)

| Axiom type | Proposed | Accepted | Rejected: semantic (automated) | Rejected: coherence | Unresolved |
|---|---|---|---|---|---|
| Subsumption C ⊑ D | 35,648 | 31,130 | 4,518 | 0 | 0 |
| Disjointness C ⊓ D ⊑ ⊥ | 165,842 | 4,147 | 161,675 | 20 | 0 |
| Existential C ⊑ ∃r.D | 18,594 | 12,639 | 5,955 | 0 | 0 |
| Total | 220,084 | 47,916 | 172,148 | 20 | 0 |

- All 'semantic' decisions are AUTOMATED admission filters (sense-mapping, WordNet relatedness, person-role exclusion, VG min-count >= 5, VG within-image co-occurrence <= theta_dj=0.02, ConceptNet weight >= 2, curated NON_DISJOINT root list). NO human semantic review was performed: HUMAN_REVIEW_REQUIRED (blinded packets prepared under annotations/).
- Coherence rejections = TBox.validate(): 1 declared pair inconsistent with the hierarchy + 19 pairs that made a retained concept unsatisfiable; the validator is the project's own EL⊥ closure checker, not an external reasoner (E1 re-checks with HermiT via owlready2).
- Candidates 'proposed' = unique unordered pairs/triples emitted by any generator BEFORE filtering; sibling pairs under parents with > 60 children (54 parents, 726,800 pairs) were never proposed by the generator (scope exclusion, not a rejection).
- Frozen artifact check: concepts, subsumption and role axioms are reproduced exactly by the instrumented rebuild; disjointness reproduced exactly as an unordered set (frozen file stores 4,148 entries = 4,147 unique pairs; (animal, plant) appears in both orientations). The curvature-subtree label assignment (subtree_of) of the frozen file is NOT reproduced by the current builder (different partition) — provenance of that field is UNVERIFIED; it affects only which concepts share a learned curvature, not the axioms.
- Unresolved = 0 because the pipeline has no pending-review state; this is a statement about the automated pipeline, not evidence of exhaustive validation.


### E2_matched_controls
# E2 — matched controls under the v4.2.7 claim rule

```
Control                                                                               POPE acc       POPE-R F1       POPE-P F1       POPE-A F1     POPE-A prec      POPE-A rec        yes-rate      AMBER-d F1
Frozen backbone Qwen2.5-VL-7B (no training)                                        87.6±0.8(5)     87.0±1.4(5)     85.8±1.5(5)     86.3±2.8(5)     93.1±2.7(5)     80.5±4.0(5)     41.0±1.6(5)     87.4±0.5(5)
Evidence-only binary fusion, no T-Box closure/conflict (lens + DEV-refit fusion; v4.2.7)     89.8±0.9(5)     90.7±1.5(5)     89.4±1.6(5)     88.2±2.2(5)     88.6±3.4(5)     87.9±1.9(5)     46.1±1.4(5)     87.2±0.7(5)
Generic learned write-back correction (E35 ckpts; DEV-refit fusion; v4.2.7)        89.9±0.6(3)     91.4±2.0(3)     88.3±1.4(3)     88.0±3.4(3)     89.3±5.3(3)     86.8±1.9(3)     45.2±2.0(3)     87.2±1.2(3)
LoRA-only, same data/budget (E35; no claim branch)                                 87.9±0.8(3)     88.3±1.8(3)     87.4±1.4(3)     84.4±2.6(3)     90.2±3.0(3)     79.4±4.6(3)     41.9±1.8(3)     85.8±0.9(3)
GROUND deployed (v4.2.7, config A)                                                 90.0±0.7(5)     91.1±1.5(5)     89.5±1.3(5)     88.3±2.2(5)     88.1±3.2(5)     88.5±2.1(5)     46.6±1.5(5)     87.1±0.6(5)
  GROUND w/o claim fusion (inference-only)                                         87.5±1.2(3)     87.2±0.9(3)     85.2±0.9(3)     85.7±3.5(3)     93.3±3.6(3)     79.3±4.6(3)     40.0±1.0(3)     87.2±0.5(3)
GROUND legacy runtime (v4.2.5)                                                     89.1±0.6(5)     89.4±1.7(5)     88.2±1.1(5)     87.7±2.3(5)     90.7±3.6(5)     84.9±2.6(5)     44.0±1.6(5)     87.4±0.7(5)
  no T-Box, legacy runtime (E29, v4.2.5)                                           89.2±0.6(5)     89.4±1.9(5)     88.0±1.1(5)     88.0±2.1(5)     91.1±3.5(5)     85.1±2.0(5)     43.9±1.6(5)     87.4±0.6(3)
  write-back, legacy claim path (E35, v4.2.5)                                      89.4±1.2(3)     90.5±2.1(3)     87.8±1.7(3)     87.6±3.5(3)     89.5±5.8(3)     86.0±1.6(3)     44.5±1.6(3)     87.2±0.9(3)
```

- Frozen backbone Qwen2.5-VL-7B (no training): 0 trainable
- Evidence-only binary fusion, no T-Box closure/conflict (lens + DEV-refit fusion; v4.2.7): 20.7 M GROUND modules (same checkpoints)
- Generic learned write-back correction (E35 ckpts; DEV-refit fusion; v4.2.7): write-back matrices + router/projection (E35)
- LoRA-only, same data/budget (E35; no claim branch): LoRA r=64 on q,k,v,o,gate,up,down
- GROUND deployed (v4.2.7, config A): 20.7 M (router 2.18 M, projection 0.92 M, AGCA 15.42 M, vis_router 2.18 M)
-   GROUND w/o claim fusion (inference-only): same checkpoints
- GROUND legacy runtime (v4.2.5): same checkpoints
-   no T-Box, legacy runtime (E29, v4.2.5): same checkpoints
-   write-back, legacy claim path (E35, v4.2.5): 

All rows: same backbone, same benchmark files/harness/seeds; controls' fusion coefficients fitted on the same DEV pool (presence_dev n=600) with the same procedure; inference knobs frozen. Visual evidence (image) is never removed.


### E3_axiom_intervention
# E3 — targeted axiom intervention (fixed geometry, symbolic channel; DEV images)

## E3_ground_gx23c8_axiom_intervention_captions_n315_s0 (seed 0, 315 images, 0 claim rows, wall 86 min)
restoration identical to T0: **False**; captions changed under T_rel: 61.6%, under T_irr: 23.2%

| claim kind | n | condition | flip rate % | acc T0 % | acc cond % | mean ΔP(yes) | mean |ΔP| | mean Δ log-odds (pre-fusion) | n with claim branch |
|---|---|---|---|---|---|---|---|---|---|

| caption condition | n | dep-ancestor mention % | C mention % | coexist mention % | COCO-gold retention % | words |
|---|---|---|---|---|---|---|
| T0 | 315 | 27.0 | 81.0 | 40.0 | 41.7 | 76.9 |
| T_rel | 315 | 22.9 | 84.1 | 30.0 | 42.0 | 77.1 |
| T_irr | 315 | 25.4 | 81.0 | 40.0 | 41.7 | 77.0 |
| T_rest | 315 | 26.0 | 81.9 | 40.0 | 41.9 | 77.2 |

Closure verification per concept: zebra: anc 11→0 (D entailed True→False), U*=ground (closure of C unchanged: True), noop edge: None; giraffe: anc 11→0 (D entailed True→False), U*=ground (closure of C unchanged: True), noop edge: None; dog: anc 12→0 (D entailed True→False), U*=fruit (closure of C unchanged: True), noop edge: None; cat: anc 11→0 (D entailed True→False), U*=dress (closure of C unchanged: True), noop edge: None; bus: anc 6→0 (D entailed True→False), U*=bowl (closure of C unchanged: True), noop edge: None; pizza: anc 4→0 (D entailed True→False), U*=floor (closure of C unchanged: True), noop edge: None; elephant: anc 11→0 (D entailed True→False), U*=snow (closure of C unchanged: True), noop edge: None; boat: anc 8→0 (D entailed True→False), U*=speaker (closure of C unchanged: True), noop edge: None

## E3_ground_gx23s_axiom_intervention_claims_n318_s1 (seed 1, 318 images, 7536 claim rows, wall 57 min)
restoration identical to T0: **True**; captions changed under T_rel: 0.0%, under T_irr: 0.0%

| claim kind | n | condition | flip rate % | acc T0 % | acc cond % | mean ΔP(yes) | mean |ΔP| | mean Δ log-odds (pre-fusion) | n with claim branch |
|---|---|---|---|---|---|---|---|---|---|
| dep | 318 | T_rel | 0.0 | 98.7 | 98.7 | -0.000 | 0.000 | 0.000 | 318 |
| dep | 318 | T_irr | 0.0 | 98.7 | 98.7 | 0.000 | 0.000 | 0.000 | 318 |
| dep | 318 | T_rest | 0.0 | 98.7 | 98.7 | 0.000 | 0.000 | 0.000 | 318 |
| self | 320 | T_rel | 0.0 | 97.2 | 97.2 | 0.000 | 0.000 | 0.000 | 320 |
| self | 320 | T_irr | 0.0 | 97.2 | 97.2 | 0.000 | 0.000 | 0.000 | 320 |
| self | 320 | T_rest | 0.0 | 97.2 | 97.2 | 0.000 | 0.000 | 0.000 | 320 |
| coexist | 10 | T_rel | 0.0 | 80.0 | 80.0 | 0.000 | 0.000 | 0.000 | 10 |
| coexist | 10 | T_irr | 0.0 | 80.0 | 80.0 | 0.000 | 0.000 | 0.000 | 10 |
| coexist | 10 | T_rest | 0.0 | 80.0 | 80.0 | 0.000 | 0.000 | 0.000 | 10 |
| unrel | 1227 | T_rel | 0.0 | 97.7 | 97.7 | 0.000 | 0.000 | 0.000 | 1227 |
| unrel | 1227 | T_irr | 0.0 | 97.7 | 97.7 | 0.000 | 0.000 | 0.000 | 1227 |
| unrel | 1227 | T_rest | 0.0 | 97.7 | 97.7 | 0.000 | 0.000 | 0.000 | 1227 |

| caption condition | n | dep-ancestor mention % | C mention % | coexist mention % | COCO-gold retention % | words |
|---|---|---|---|---|---|---|

Closure verification per concept: zebra: anc 11→0 (D entailed True→False), U*=ground (closure of C unchanged: True), noop edge: None; giraffe: anc 11→0 (D entailed True→False), U*=ground (closure of C unchanged: True), noop edge: None; dog: anc 12→0 (D entailed True→False), U*=representation (closure of C unchanged: True), noop edge: None; cat: anc 11→0 (D entailed True→False), U*=picture (closure of C unchanged: True), noop edge: None; bus: anc 6→0 (D entailed True→False), U*=bowl (closure of C unchanged: True), noop edge: None; pizza: anc 4→0 (D entailed True→False), U*=floor (closure of C unchanged: True), noop edge: None; elephant: anc 11→0 (D entailed True→False), U*=snow (closure of C unchanged: True), noop edge: None; boat: anc 8→0 (D entailed True→False), U*=speaker (closure of C unchanged: True), noop edge: None

## E3_ground_gx23s_axiom_intervention_n315_s0 (seed 0, 315 images, 7540 claim rows, wall 240 min)
restoration identical to T0: **True**; captions changed under T_rel: 0.0%, under T_irr: 0.0%

| claim kind | n | condition | flip rate % | acc T0 % | acc cond % | mean ΔP(yes) | mean |ΔP| | mean Δ log-odds (pre-fusion) | n with claim branch |
|---|---|---|---|---|---|---|---|---|---|
| dep | 315 | T_rel | 0.3 | 96.8 | 96.5 | -0.001 | 0.001 | 0.000 | 315 |
| dep | 315 | T_irr | 0.0 | 96.8 | 96.8 | 0.000 | 0.000 | 0.000 | 315 |
| dep | 315 | T_rest | 0.0 | 96.8 | 96.8 | 0.000 | 0.000 | 0.000 | 315 |
| self | 320 | T_rel | 0.0 | 96.2 | 96.2 | 0.000 | 0.000 | 0.000 | 320 |
| self | 320 | T_irr | 0.0 | 96.2 | 96.2 | 0.000 | 0.000 | 0.000 | 320 |
| self | 320 | T_rest | 0.0 | 96.2 | 96.2 | 0.000 | 0.000 | 0.000 | 320 |
| coexist | 10 | T_rel | 0.0 | 90.0 | 90.0 | 0.006 | 0.006 | 0.000 | 10 |
| coexist | 10 | T_irr | 0.0 | 90.0 | 90.0 | 0.005 | 0.005 | 0.000 | 10 |
| coexist | 10 | T_rest | 0.0 | 90.0 | 90.0 | 0.000 | 0.000 | 0.000 | 10 |
| unrel | 1215 | T_rel | 0.0 | 98.2 | 98.2 | 0.000 | 0.000 | 0.000 | 1215 |
| unrel | 1215 | T_irr | 0.0 | 98.2 | 98.2 | 0.000 | 0.000 | 0.000 | 1215 |
| unrel | 1215 | T_rest | 0.0 | 98.2 | 98.2 | 0.000 | 0.000 | 0.000 | 1215 |

| caption condition | n | dep-ancestor mention % | C mention % | coexist mention % | COCO-gold retention % | words |
|---|---|---|---|---|---|---|
| T0 | 315 | 9.5 | 80.6 | 30.0 | 42.1 | 54.3 |
| T_rel | 315 | 9.5 | 80.6 | 30.0 | 42.1 | 54.3 |
| T_irr | 315 | 9.5 | 80.6 | 30.0 | 42.1 | 54.3 |

Closure verification per concept: zebra: anc 11→0 (D entailed True→False), U*=ground (closure of C unchanged: True), noop edge: None; giraffe: anc 11→0 (D entailed True→False), U*=ground (closure of C unchanged: True), noop edge: None; dog: anc 12→0 (D entailed True→False), U*=fruit (closure of C unchanged: True), noop edge: None; cat: anc 11→0 (D entailed True→False), U*=dress (closure of C unchanged: True), noop edge: None; bus: anc 6→0 (D entailed True→False), U*=bowl (closure of C unchanged: True), noop edge: N

### E3b_recompilation
# E3b — controlled recompilation intervention vs same-ontology recompilation control (binary path, config A, seed 0)

| arm | claim kind | n paired | flip % | mean |ΔP(yes)| | acc ORIG % | acc arm % |
|---|---|---|---|---|---|---|
| REL (recompiled on edited T-Box) | dep | 315 | 0.3 | 0.001 | 96.8 | 96.5 |
| REL (recompiled on edited T-Box) | self | 320 | 0.0 | 0.000 | 96.2 | 96.2 |
| REL (recompiled on edited T-Box) | coexist | 10 | 0.0 | 0.009 | 90.0 | 90.0 |
| REL (recompiled on edited T-Box) | unrel | 1215 | 0.0 | 0.001 | 98.2 | 98.2 |
| CTRL (recompiled, same T-Box, seed 7) | dep | 315 | 0.0 | 0.000 | 96.8 | 96.8 |
| CTRL (recompiled, same T-Box, seed 7) | self | 320 | 0.0 | 0.000 | 96.2 | 96.2 |
| CTRL (recompiled, same T-Box, seed 7) | coexist | 10 | 0.0 | 0.002 | 90.0 | 90.0 |
| CTRL (recompiled, same T-Box, seed 7) | unrel | 1215 | 0.0 | 0.001 | 98.2 | 98.2 |

Recompilation details (fidelity of the refit, signature refit RMSE): {"REL (recompiled on edited T-Box)": {"geometry_dir": "/ceph_data/tahirahmad/GROUND_v2/checkpoints/geometry_v23_e3rel8_s0", "stage1_metrics": {"fidelity_final": 0.9576054636684631, "fid_detail": {"sub": 0.9553130269050598, "disj": 1.0, "role": 0.9502497911453247, "overall": 0.9576054636684631}, "pruned": {"sub_kept_protected": 89, "sub": 68, "disj": 22, "role": 505}, "steps": 100000, "riemannian": true, "gate_passed": true, "history": [{"step": 0, "loss": 127.40684509277344, "fidelity": 0.05563320578328713, "detail": {"sub": 0.012280294671654701, "disj": 0.0, "role": 0.2034015655517578, "overall": 0.05563320578328713}}, {"step": 400, "loss": 1.3297617435455322, "fidelity": 0.37112480810210113, "detail": {"sub": 0.41239944100379944, "disj": 0.9981922507286072, "role": 0.042025115340948105, "overall": 0.37112480810210113}}, {"step": 800, "loss": 0.4654538631439209, "fidelity": 0.44504273308434344, "detail": {"sub": 0.5199761390686035, "disj": 0.9990960955619812, "role": 0.039355285465717316, "overall": 0.44504273308434344}}, {"step": 1200, "loss": 0.24297745525836945, "fidelity": 0.48935682698256305, "detail": {"sub": 0.5844890475273132, "disj": 0.9990960955619812, "role": 0.03787204623222351, "overall": 0.48935682698256305}}, {"step": 1600, "loss": 0.1765550673007965, "fidelity": 0.511399308021905, "detail": {"sub": 0.6168282628059387, "disj": 0.9990960955619812, "role": 0.036388806998729706, "overall": 0.511399308021905}}, {"step": 2000, "loss": 0.19953767955303192, "fidelity": 0.5418738400201636, "detail": {"sub": 0.6610836982727051, "disj": 0.9990960955619812, "role": 0.03569662943482399, "overall": 0.5418738400201636}}, {"step": 2400, "loss": 0.10530659556388855, "fidelity": 0.564053800151227, "detail": {"sub": 0.6933897733688354, "disj": 0.9990960955619812, "role": 0.0349055677652359, "overall": 0.564053800151227}}, {"step": 2800, "loss": 0.11174561083316803, "fidelity": 0.574479297940105, "detail": {"sub": 0.7084836363792419, "disj": 0.9990960955619812, "role": 0.03480668365955353, "overall": 0.574479297940105}}, {"step": 3200, "loss": 0.09250149130821228, "fidelity": 0.5896249112114199, "detail": {"sub": 0.7308264970779419, "disj": 0.9990960955619812, "role": 0.033422328531742096, "overall": 0.5896249112114199}}, {"step": 3600, "loss": 0.08401985466480255, "fidelity": 0.595971862612561, "detail": {"sub": 0.7399622201919556, "disj": 0.9993973970413208, "role": 0.033422328531742096, "overall": 0.595971862612561}}, {"step": 4000, "loss": 0.07487401366233826, "fidelity": 0.6027312512888665, "detail": {"sub": 0.7499917149543762, "disj": 0.9993973970413208, "role": 0.03263126686215401, "overall": 0.6027312512888665}}, {"step": 4400, "loss": 0.058627404272556305, "fidelity": 0.6068785372224641, "detail": {"sub": 0.7560821771621704, "disj": 0.9993973970413208, "role": 0.032334618270397186, "overall": 0.6068785372224641}}, {"step": 4800, "loss": 0.07187652587890625, "fidelity": 0.6118506977063904, "detail": {"sub": 0.7630332708358765, "disj": 0.9993973970413208, "role": 0.0330267995595932, "overall": 0.6118506977063904}}, {"step": 5200, "loss": 0.06127620488405228, "fidelity": 0.6173956877391563, "detail": {"sub": 0.7710767388343811, "disj": 0.9993973970413208, "role": 0.03292791545391083, "overall": 0.6173956877391563}}, {"step": 5600, "loss": 0.053600892424583435, "fidelity": 0.6209243177600073, "detail": {"sub": 0.7763727903366089, "disj": 0.9996986985206604, "role": 0.03223573789000511, "overall": 0.6209243177600073}}, {"step": 6000, "loss": 0.04786815494298935, "fidelity": 0.6279815778017094, "detail": {"sub": 0.7864353656768799, "disj": 0.9996986985206604, "role": 0.03263126686215401, "overall": 0.6279815778017094}}, {"step": 6400, "loss": 0.03760537505149841, "fidelity": 0.6293792819008776, "detail": {"sub": 0.7885206937789917, "disj": 0.9996986985206604, "role": 0.03243350237607956, "overall": 0.6293792819008776}}, {"step": 6800, "loss": 0.05083553493022919, "fidelity": 0.639506908324359, "detail": {"sub": 0.8031842112541199, "disj": 0.9996986985206604, "role": 0.032334618270397186, "overall": 0.639506908324359}}, {"step": 7200, "loss": 0.039816275238990784, "fidelity": 0.6415232683362738, "detail": {"sub": 0.8060308694839478, "disj": 0.9996986985206604, "role": 0.03253238648176193, "overall": 0.6415232683362738}}, {"step": 7600, "loss": 0.043050192296504974, "fidelity": 0.636848979217744, "detail": {"sub": 0.7992783784866333, "disj": 0.9996986985206604, "role": 0.03253238648176193, "overall": 0.636848979217744}}, {"step": 8000, "loss": 0.045041557401418686, "fidelity": 0.6432417569827922, "detail": {"sub": 0.8084803223609924, "disj": 0.9996986985206604, "role": 0.03263126686215401, "overall": 0.6432417569827922}}, {"step": 8400, "loss": 0.03806207329034805, "fidelity": 0.6389799051394267, "detail": {"sub": 0.8023898005485535, "disj": 0.9996986985206604, "role": 0.03243350237607956, "overall": 0.6389799051394267}}, {"step": 8800, "loss": 0.035060133785009384, "fidelity": 0.6492450106546296, "detail": {"sub": 0.817251980304718, "disj": 0.9996986985206

### E4_poes_factorial
# E4 — POES training × inference factorial

```
Arm                                                                   POPE acc           POPE-A F1            CHAIR_s↓            CHAIR_i↓ OCR-in (legacy ckr)          CCR_assert
train-ON / infer-OFF (deployed, eta=0)                             90.0±0.7(5)         88.3±2.2(5)         32.8±1.7(5)         17.8±0.9(5)         46.4±2.1(5)          1.9±0.6(5)
train-ON / infer-ON (eta x1, v4.2.7)                               89.9±0.8(3)         87.6±2.6(3)         32.5±2.1(3)         18.2±1.5(3)         48.2±2.3(3)                 n/a
train-ON / infer-ON (eta x1, legacy v4.2.5, E21)                   89.3±0.7(3)         88.0±2.3(3)         34.3±2.0(3)         17.5±0.5(3)         42.7±1.8(3)          2.5±0.5(3)
train-OFF / infer-OFF                                              90.0±0.9(3)         87.9±3.0(3)         32.9±0.8(3)         17.9±0.9(3)         46.7±1.6(3)          2.0±0.6(3)
train-OFF / infer-ON (DEV-selected eta multiplier)                 89.8±1.1(3)         87.7±3.0(3)         31.7±1.7(3)         18.1±0.9(3)         45.1±1.3(3)          2.2±0.2(3)

DEV step-size sweep (presence_dev n=600, train-OFF ckpts): eta0.25: 94.22±0.96 (n=3); eta0.5: 94.22±0.98 (n=3); eta0: 94.22±0.96 (n=3); eta1: 94.17±1.04 (n=3); eta2: 94.33±1.09 (n=3)

POES step statistics (E47 protocol; eta x1):
  ground_e4_poesoff_s0: n_mentions=865, cos_mean=0.9989, cos_p05=0.9988, rel_step_mean=0.04707, rel_step_p95=0.05001, box_energy_before_mean=0.9723, box_energy_after_mean=0.8152, frac_energy_decreased=0.9873
  ground_e4_poesoff_s1: n_mentions=890, cos_mean=0.9989, cos_p05=0.9988, rel_step_mean=0.04651, rel_step_p95=0.05, box_energy_before_mean=1.149, box_energy_after_mean=0.9576, frac_energy_decreased=0.9933
  ground_e4_poesoff_s2: n_mentions=867, cos_mean=0.9989, cos_p05=0.9988, rel_step_mean=0.04606, rel_step_p95=0.05, box_energy_before_mean=1.05, box_energy_after_mean=0.8706, frac_energy_decreased=0.9839
  ground_gx23_s0: n_mentions=865, cos_mean=0.999, cos_p05=0.9987, rel_step_mean=0.04412, rel_step_p95=0.0503, box_energy_before_mean=0.8758, box_energy_after_mean=0.7545, frac_energy_decreased=0.985
```

Matched: same Stage-II data, objectives (task CE + routing CE + membership hinge), budget and backbone; the only difference is whether the POES step is applied during training (train-ON differentiates through it). Infeasibility note: a train-OFF checkpoint has an untrained step size (eta_init = 0.05), so the infer-ON arm uses a DEV-selected multiplier of that value — not a trained scale.


### E5_coverage
# E5 — hallucination vs coverage (saved captions)

```
Method                                            CHAIR_s↓      CHAIR_i↓         words  obj mentions   correct/cap        obj P↑        obj R↑        obj F1    refusal%
Qwen2.5-VL-7B (frozen)                         33.4±2.1(5)   16.8±0.7(5)  152.7±1.8(5)  2.62±0.12(5)  2.18±0.10(5)   83.2±0.7(5)   68.5±0.6(5)   75.1±0.4(5)  0.0±0.0(5)
VCD                                            37.6±2.1(5)   18.5±0.7(5)  152.2±2.2(5)  2.68±0.12(5)  2.18±0.10(5)   81.5±0.7(5)   68.6±0.8(5)   74.5±0.7(5)  0.0±0.0(5)
OPERA                                          17.6±1.6(5)   12.3±1.0(5)   80.9±2.3(5)  1.71±0.08(5)  1.50±0.07(5)   87.7±1.0(5)   47.1±1.1(5)   61.3±0.9(5)  0.0±0.0(5)
SPIN                                           23.6±1.7(5)   14.7±0.3(5)  115.2±2.8(5)  2.06±0.13(5)  1.76±0.12(5)   85.3±0.3(5)   55.2±1.8(5)   67.0±1.4(5)  0.0±0.0(5)
MR-MKG                                         33.0±2.0(5)   16.5±1.0(5)  129.3±4.9(5)  2.60±0.12(5)  2.17±0.11(5)   83.5±1.0(5)   68.2±0.9(5)   75.1±0.9(5)  0.0±0.0(5)
KG/Ontology-RAG                                29.3±2.3(5)   14.9±1.1(5)  135.0±1.9(5)  2.48±0.11(5)  2.11±0.09(5)   85.1±1.1(5)   66.2±0.9(5)   74.5±0.9(5)  0.0±0.0(5)
Post-hoc DL verifier                           28.3±2.4(5)   15.2±0.9(5)  127.2±1.2(5)  2.33±0.11(5)  1.97±0.10(5)   84.8±0.9(5)   62.0±0.8(5)   71.6±0.6(5)  0.0±0.0(5)
ASD/AOD                                        33.8±1.7(5)   16.9±1.0(5)  152.0±2.6(5)  2.60±0.11(5)  2.16±0.09(5)   83.1±1.0(5)   67.9±0.6(5)   74.7±0.6(5)  0.0±0.1(5)
VTI                                            35.0±2.5(5)   17.8±0.8(5)  156.6±1.2(5)  2.62±0.10(5)  2.15±0.08(5)   82.2±0.8(5)   67.7±1.1(5)   74.2±0.8(5)  0.0±0.0(5)
GROUND deployed v4.2.7 config B (gx23c8)       32.8±1.7(5)   17.8±0.9(5)  153.9±1.1(5)  2.36±0.08(5)  1.94±0.08(5)   82.2±0.9(5)   60.8±0.4(5)   69.9±0.6(5)  0.0±0.0(5)
  oracle concept support (E6, captions)        32.7±0.3(3)   18.6±0.4(3)  153.8±1.0(3)  2.33±0.09(3)  1.90±0.08(3)   81.4±0.4(3)   60.6±1.1(3)   69.4±0.7(3)  0.0±0.0(3)
  oracle ABox (E6, captions)                   30.8±2.9(3)   17.1±2.2(3)  158.6±1.1(3)  2.31±0.09(3)  1.92±0.07(3)   82.9±2.2(3)   61.2±0.7(3)   70.4±0.6(3)  0.0±0.0(3)
  oracle concepts + ABox (E6)                  32.0±2.8(3)   17.3±2.2(3)  158.3±1.3(3)  2.32±0.11(3)  1.92±0.10(3)   82.7±2.2(3)   61.4±1.3(3)   70.5±1.2(3)  0.0±0.0(3)
LLaVA-1.5-7B frozen                            49.1±1.3(5)   25.3±0.6(5)   82.6±1.1(5)  3.30±0.12(5)  2.47±0.10(5)   74.7±0.6(5)   77.5±0.9(5)   76.1±0.7(5)  0.0±0.0(5)
LLaVA-1.5 + GROUND legacy (E06)                48.9±0.9(5)   25.6±0.3(5)   83.0±1.1(5)  3.32±0.15(5)  2.48±0.11(5)   74.4±0.3(5)   77.8±1.2(5)   76.1±0.7(5)  0.0±0.0(5)
LLaVA-1.5 + GROUND config B v4.2.7 (E9)        48.9±0.9(5)   25.6±0.3(5)   83.0±1.1(5)  3.32±0.15(5)  2.48±0.11(5)   74.4±0.3(5)   77.8±1.2(5)   76.1±0.7(5)  0.0±0.0(5)
GROUND-X v2.3 legacy (gx23)                    32.4±2.6(5)   16.6±1.1(5)  152.1±1.5(5)  2.44±0.10(5)  2.04±0.09(5)   83.4±1.1(5)   64.0±0.6(5)   72.5±0.7(5)  0.0±0.0(5)
  w/o S-CRD (v4.2.5)                           33.9±0.4(3)   16.7±0.7(3)  151.7±2.2(3)  2.56±0.11(3)  2.13±0.11(3)   83.3±0.7(3)   68.1±1.1(3)   74.9±0.9(3)  0.0±0.0(3)
  shuffled ontology                            33.3±2.3(5)   16.7±0.8(5)  152.1±2.0(5)  2.60±0.13(5)  2.17±0.12(5)   83.3±0.8(5)   68.1±1.0(5)   74.9±0.8(5)  0.0±0.0(5)
  no T-Box (E29)                               33.3±0.8(3)   16.9±0.8(3)  151.0±2.1(3)  2.57±0.10(3)  2.13±0.09(3)   83.1±0.8(3)   68.1±0.7(3)   74.9±0.5(3)  0.0±0.0(3)
  LoRA-only (E35)                              34.7±1.1(3)   17.6±1.5(3)  155.5±4.4(3)  2.59±0.06(3)  2.14±0.08(3)   82.4±1.5(3)   68.3±0.1(3)   74.7±0.7(3)  0.0±0.0(3)
  write-back (E35)                             33.8±3.7(3)   18.0±1.1(3)  164.6±3.2(3)  2.43±0.12(3)  1.99±0.09(3)   82.0±1.1(3)   63.7±0.6(3)   71.7±0.3(3)  0.1±0.1(3)
  oracle ABox (E37)                            31.1±2.1(3)   16.4±0.5(3)  155.6±2.6(3)  2.43±0.11(3)  2.03±0.10(3)   83.6±0.5(3)   64.9±1.3(3)   73.1±0.9(3)  0.0±0.0(3)
```

Automated COCO-gold metrics; independently audited visual support = HUMAN_REVIEW_REQUIRED (packet annotations/packets/human_eval_pack_200).


### E5b_scrd_support
# E5b — S-CRD selectivity by gold support (from the E49 trace)

| support | n events | mean drop | median drop | suppression rate | emitted in caption | conflict-term events |
|---|---|---|---|---|---|---|
| supported | 227 | 0.091 | 0.071 | 0.25 | 0.79 | 0.52 |
| unsupported | 66 | 0.077 | 0.052 | 0.29 | 0.52 | 0.48 |

If the supported and unsupported rows are similar, S-CRD suppression is not selective for visual support on this trace.


### E6_oracle_diagnosis
# E6 — oracle diagnosis (POPE, seeds 0-2)

```
Control                                                                               POPE acc       POPE-R F1       POPE-P F1       POPE-A F1     POPE-A prec      POPE-A rec        yes-rate      AMBER-d F1
GROUND deployed (learned router, lens ABox; v4.2.7)                                90.0±0.7(5)     91.1±1.5(5)     89.5±1.3(5)     88.3±2.2(5)     88.1±3.2(5)     88.5±2.1(5)     46.6±1.5(5)     87.1±0.6(5)
  oracle CONCEPT SUPPORT only (gold image concepts as routed ids, uniform weights; lens ABox)     89.9±0.8(3)     91.5±1.7(3)     88.8±1.2(3)     87.9±2.8(3)     87.6±4.4(3)     88.4±2.9(3)     46.1±1.8(3)             n/a
  oracle ABox only (gold COCO boxes replace the lens; learned router)              90.5±0.8(3)     91.7±2.2(3)     89.9±1.2(3)     88.2±2.5(3)     89.2±4.9(3)     87.3±2.4(3)     45.5±1.8(3)             n/a
  oracle concept support + oracle ABox (combined, justified oracle)                90.5±0.7(3)     91.7±2.2(3)     89.9±1.0(3)     88.4±2.4(3)     89.6±4.7(3)     87.3±2.4(3)     45.5±1.7(3)             n/a
  legacy 'oracle concepts' row (inert: gold yes/no text has no concept; = learned)     89.0±0.7(3)     89.8±2.3(3)     87.7±1.0(3)     86.9±2.8(3)     90.3±4.9(3)     83.9±2.8(3)     43.3±1.8(3)             n/a
  legacy 'oracle ABox' row (POPE keys mismatched: gold boxes empty)                89.0±0.9(3)     88.5±1.8(3)     87.4±2.2(3)     87.7±2.6(3)     93.8±3.2(3)     82.3±2.7(3)     41.5±1.2(3)             n/a
  random concepts (v4.2.5, E15)                                                    89.1±0.7(3)     89.9±2.4(3)     87.7±1.3(3)     87.1±2.7(3)     90.7±5.1(3)     83.9±2.8(3)     43.3±1.7(3)             n/a
GROUND legacy runtime (v4.2.5)                                                     89.1±0.6(5)     89.4±1.7(5)     88.2±1.1(5)     87.7±2.3(5)     90.7±3.6(5)     84.9±2.6(5)     44.0±1.6(5)     87.4±0.7(5)
Frozen backbone                                                                    87.6±0.8(5)     87.0±1.4(5)     85.8±1.5(5)     86.3±2.8(5)     93.1±2.7(5)     80.5±4.0(5)     41.0±1.6(5)     87.4±0.5(5)
```

- GROUND deployed (learned router, lens ABox; v4.2.7): deployed
-   oracle CONCEPT SUPPORT only (gold image concepts as routed ids, uniform weights; lens ABox): GROUND_ROUTER_MODE=oracle + FROM_ABOX, ABox disabled
-   oracle ABox only (gold COCO boxes replace the lens; learned router): GROUND_ORACLE_ABOX, keys fixed
-   oracle concept support + oracle ABox (combined, justified oracle): 
-   legacy 'oracle concepts' row (inert: gold yes/no text has no concept; = learned): v4.2.5, E15
-   legacy 'oracle ABox' row (POPE keys mismatched: gold boxes empty): v4.2.5, E37
-   random concepts (v4.2.5, E15): 
- GROUND legacy runtime (v4.2.5): 
- Frozen backbone: 

All rows: same backbone, same benchmark files/harness/seeds; controls' fusion coefficients fitted on the same DEV pool (presence_dev n=600) with the same procedure; inference knobs frozen. Visual evidence (image) is never removed.


### E7_geometry_matching
# E7 — matched geometry: coupling test and per-seed fidelity

Per seed, the full product geometry, the single-space (no cone loss) and the fixed-curvature fits have IDENTICAL box fidelity, identical pruning counts and identical final loss; tests/naacl/test_geometry_coupling.py shows why: the cone term touches only (u, gamma) and the Euclidean parameters receive identical gradients, and the same seed draws the same batches. The hyperbolic factor therefore cannot change box fidelity; it enters generation only through the hierarchical term of the AGCA compatibility target (ang) and the POES cone energy (lambda_h = 0.1, inactive at the deployed eta = 0). Downstream differences between these variants (Table 10) are Stage-II retraining noise on an identical Euclidean geometry.

| seed | full overall | single-space overall | fixed-curvature overall | identical (fid, pruning, loss)? |
|---|---|---|---|---|
| 0 | 0.953990 | 0.953990 | 0.953990 | True |
| 1 | 0.959550 | 0.959550 | 0.959550 | True |
| 2 | 0.956081 | 0.956081 | 0.956081 | True |

- box predicates undefined for a representation without boxes -> fidelity 0.310 reported in Table 10 is the fraction of axioms whose UNTRAINED boxes happen to satisfy the predicate; mark as not applicable rather than as a measured fidelity
- Unit test: tests/naacl/test_geometry_coupling.py: 3 passed

### E8_reasoner_entailment
# E8/E1 reasoner check — COMPLETE (HermiT (owlready2 0.50), wall 39s)

| type | held n | entailed (HermiT) | entailed (closure E34) | T_new genuinely unseen |
|---|---|---|---|---|
| sub | 909 | 34 | 34 | 875 |
| disj | 829 | 1 | 1 | 828 |
| role | 2526 | 103 | 103 | 2423 |

Unsatisfiable named concepts in T_train: 0; T_train consistent: True
## Activation of genuinely unseen axioms (link to Table 7 / E36b)
The activated-constraint analysis (E36/E36b; Table 7) already excludes the 34 ⊑ and 1 ⊥ held axioms entailed by T_train, so
its opportunity-normalised violation rates are computed on T_new (875 ⊑ / 828 ⊥). Held-out role axioms (2,423 unseen) are not
evaluable from text (no role assertions are extracted) — reported as not applicable, not as 0 violations. Empirical transfer
to unseen constraints (lower violation rate per opportunity) is distinct from deductive entailment under available rules; the
deployed model never sees T_held and cannot deduce these axioms — the measured rate is a property of its generations.


### E9_llava_replication
# E9 — second-backbone replication (LLaVA-1.5-7B; retrained transfer: Stage-II modules trained per backbone; ontology and benchmarks fixed)

```
Control                                                                               POPE acc       POPE-R F1       POPE-P F1       POPE-A F1     POPE-A prec      POPE-A rec        yes-rate      AMBER-d F1         CHAIR_s         CHAIR_i             GQA            MMMU
LLaVA-1.5-7B frozen backbone                                                       85.7±1.5(5)     86.1±2.6(5)     85.0±1.1(5)     81.9±4.2(5)     87.8±4.4(5)     76.9±4.2(5)     41.7±0.5(5)     76.3±1.0(5)     49.1±1.3(5)     25.3±0.6(5)     59.0±0.9(5)     36.1±0.0(5)
LLaVA-1.5 + GROUND, legacy runtime (v4.2.5, E06)                                   86.1±0.8(5)     90.7±2.0(5)     85.3±1.1(5)     82.7±3.7(5)     78.8±3.8(5)     87.1±3.8(5)     50.5±0.9(5)             n/a     48.9±0.9(5)     25.6±0.3(5)     59.0±0.9(5)     35.8±0.7(5)
LLaVA-1.5 + GROUND, v4.2.7 claim rule (DEV-refit fusion)                           86.1±1.6(5)     87.4±2.7(5)     85.2±1.3(5)     82.6±4.3(5)     86.7±3.8(5)     78.9±4.8(5)     43.2±0.3(5)     76.4±0.9(5)     48.9±0.9(5)     25.6±0.3(5)     59.0±0.9(5)     35.8±0.7(5)
Qwen2.5-VL-7B frozen backbone                                                      87.6±0.8(5)     87.0±1.4(5)     85.8±1.5(5)     86.3±2.8(5)     93.1±2.7(5)     80.5±4.0(5)     41.0±1.6(5)     87.4±0.5(5)     33.4±2.1(5)     16.8±0.7(5)     60.2±1.4(5)     52.7±0.0(5)
Qwen2.5-VL + GROUND deployed (v4.2.7)                                              90.0±0.7(5)     91.1±1.5(5)     89.5±1.3(5)     88.3±2.2(5)     88.1±3.2(5)     88.5±2.1(5)     46.6±1.5(5)     87.1±0.6(5)             n/a             n/a     60.1±1.1(5)     53.0±0.3(5)
```

- LLaVA-1.5-7B frozen backbone: 0 trainable
- LLaVA-1.5 + GROUND, legacy runtime (v4.2.5, E06): lens L28; fusion 0.713/1.516/0.004
- LLaVA-1.5 + GROUND, v4.2.7 claim rule (DEV-refit fusion): same checkpoints llava_gx23_s0-4; captions = config B (S-CRD gamma_O=8, not re-selected on LLaVA DEV); GQA/MMMU reused from E06 (claim rule does not touch reasoning)
- Qwen2.5-VL-7B frozen backbone: 
- Qwen2.5-VL + GROUND deployed (v4.2.7): 

All rows: same backbone, same benchmark files/harness/seeds; controls' fusion coefficients fitted on the same DEV pool (presence_dev n=600) with the same procedure; inference knobs frozen. Visual evidence (image) is never removed.


### FW_perturbation_fixed_weights
# Fixed-weight ontology perturbations (Figure 4 repeats; seeds 0-2)

```
T-Box variant                       POPE acc       POPE-A F1         GQA acc
full (deployed logic)            89.9±0.7(3)     87.7±2.8(3)     59.8±1.5(3)
cov25                            90.2±0.8(3)     88.1±2.7(3)     59.8±1.5(3)
cov50                            90.0±0.9(3)     87.8±2.9(3)     59.8±1.5(3)
cov75                            90.0±0.9(3)     87.9±2.8(3)     59.8±1.5(3)
cor10                            89.8±1.0(3)     87.5±3.1(3)     59.8±1.5(3)
cor20                            90.0±0.9(3)     87.8±2.6(3)     59.8±1.5(3)
```

These perturb only the logic consumed at inference (closures, axiom index, disjointness oracle); the retrained single-seed E09 variants (Stage-I + Stage-II per T-Box) remain the other arm of Figure 4. Missing knowledge (cov*) and incorrect constraints (cor*) are separate conditions.


### PILOT_timing
# PILOT timing (DEV only)

| run | n | wall s | GPU |
|---|---|---|---|
| PILOT_qwen2_5_vl_7b_dev_presence_dev_n200_s0 | 200 | 215.0 | 5 |
| PILOT_ground_gx23s_dev_presence_dev_n200_s0 | 200 | 226.7 | 9 |
| PILOT_ground_gx23c8_dev_captions_n50_s0 | 50 | 605.7 | 6 |

DEV accuracies are printed for correctness only (presence_dev acc: GROUND-A 0.945, backbone 0.95).


### T04_medical
# T04 — medical transfer

```
Method                                                             VQA-RAD acc       SLAKE acc     n (VQA-RAD/SLAKE)
Qwen2.5-VL-7B (frozen)                                             56.3±0.0(1)     53.0±0.0(1)           [451, 1061]
VCD                                                                54.1±0.0(1)     53.4±0.0(1)           [451, 1061]
OPERA                                                              55.2±0.0(1)     54.4±0.0(1)           [451, 1061]
SPIN                                                               55.2±0.0(1)     51.9±0.0(1)           [451, 1061]
KG/Ontology-RAG                                                    49.9±0.0(1)     50.8±0.0(1)           [451, 1061]
Post-hoc DL verifier                                               56.3±0.0(1)     53.0±0.0(1)           [451, 1061]
GROUND medical, legacy claim rule (E23)                            55.5±0.6(5)     53.1±0.1(5)           [451, 1061]
GROUND medical, v4.2.7 claim rule, fusion not refit (E23b)         55.6±0.1(5)     53.1±0.1(5)           [451, 1061]
GROUND medical variant `ground_med` (E23; see Table XVII caption)     55.6±0.1(5)     52.3±1.3(5)           [451, 1061]
GROUND medical variant `ground_med_x` (E23)                        56.1±0.0(5)     54.5±0.0(5)           [451, 1061]
```

Baseline rows are frozen decoders (harness seeds). The reviewed PDF's Table 4 (55.3→56.1, 53.0→54.5) does not match these runs. Keep medical transfer out of the main conclusions.


### T06_coverage
# T06 verification coverage (Table 6)

| Diagnostic | Rate (%) mean ± SD | n runs | n n/a | numerator / denominator (per run) |
|---|---|---|---|---|
| Nonempty extraction C_ext | 100.0 ± 0.0 | 5 | 0 | 200/200 ; 200/200 ; 200/200 ; 200/200 ; 200/200 |
| Assertion linking C_link | 100.0 ± 0.0 | 5 | 0 | 4065/4065 ; 3972/3972 ; 4097/4097 ; 4095/4095 ; 4209/4209 |
| Response eligibility C_elig | 100.0 ± 0.0 | 5 | 0 | 200/200 ; 200/200 ; 200/200 ; 200/200 ; 200/200 |
| Local pass P_local | 1.9 ± 0.6 | 5 | 0 | 78/4065 ; 84/3972 ; 44/4097 ; 109/4095 ; 67/4209 |
| Eligible joint pass P_joint|elig | 0.0 ± 0.0 | 5 | 0 | 0/200 ; 0/200 ; 0/200 ; 0/200 ; 0/200 |
| All-response joint pass P_joint,all | 0.0 ± 0.0 | 5 | 0 | 0/200 ; 0/200 ; 0/200 ; 0/200 ; 0/200 |

- Aggregation rule: per-run rates (each run = 200 COCO val2014 captions, max 256 new tokens, seed = Stage-II training seed 0-4, config A env gx23s_frozen_config_A), then mean ± sample SD over the 5 runs; zero-denominator runs would be excluded and counted as n/a (none here).
- LINKING RULE DISCLOSURE: the deployed certificate path links every completed assertion to the entity with maximal cached evidence for the current concept (ground/modules/scrd.py::_entity_in_scope; no score or separation threshold, no abstention). Hence R = A whenever the image ABox is non-empty and C_link = 100% is a property of the deployed linker, not evidence of linking precision. The manuscript's §III-E-b description (attention-scored link with development-selected score/separation thresholds) is NOT what the released code implements; see ISSUE I21.
- P_local = N_local / R (per-assertion local checks passed over linked assertions; equals the certified-assertion rate CCR_assert at margin m=0.05). P_joint,all = 0 in every run: joint verification additionally requires ALL local checks of a response to pass (Eq. 17), which never happens at CCR ≈ 2%; N_symbolic_fail counts responses whose accumulated per-entity assertion sets are jointly unsatisfiable under T_train (24-45 of 200).
- Per-run numerators/denominators are preserved in metrics.csv.


### T07_activated
# T07 activated-constraint diagnostics (recomputed)

```
Method                                                       Elig%              Opp.            V⊥   R⊥ mean-of-ratios %   R⊥ ratio-of-means %     C⊥|elig %          A⊥          A⊑    Opp/output
Qwen2.5-VL-7B (frozen backbone)                       100.0±0.0(5)    2982.2±96.3(5)   42.0±4.8(5)          1.41±0.17(5)                 1.408   92.6±0.9(5)  4.8±1.5(5)  0.4±0.5(5)  5.96±0.19(5)
VCD                                                   100.0±0.0(5)   3297.2±112.6(5)   41.4±5.7(5)          1.25±0.14(5)                 1.256   92.2±0.8(5)  6.6±1.8(5)  0.6±0.9(5)  6.59±0.23(5)
OPERA                                                  97.7±0.5(5)    1662.8±88.5(5)   24.4±5.8(5)          1.48±0.39(5)                 1.467   95.8±1.1(5)  4.8±1.1(5)  0.2±0.4(5)  3.33±0.18(5)
SPIN                                                   99.4±0.3(5)   2167.6±140.1(5)   30.0±5.5(5)          1.38±0.19(5)                 1.384   94.4±1.1(5)  3.8±1.5(5)  0.0±0.0(5)  4.34±0.28(5)
MR-MKG                                                100.0±0.0(5)   2654.8±159.2(5)   37.0±4.2(5)          1.40±0.18(5)                 1.394   93.4±0.9(5)  5.4±1.1(5)  0.2±0.4(5)  5.31±0.32(5)
KG/Ontology-RAG                                       100.0±0.0(5)    2488.0±86.6(5)   30.6±4.7(5)          1.23±0.17(5)                 1.230   94.4±0.8(5)  4.6±1.1(5)  0.0±0.0(5)  4.98±0.17(5)
Post-hoc DL verifier                                  100.0±0.0(5)    2123.4±22.5(5)   24.8±5.3(5)          1.17±0.26(5)                 1.168   95.7±0.7(5)  4.0±1.6(5)  0.2±0.4(5)  4.25±0.05(5)
ASD/AOD (DEV direction)                               100.0±0.1(5)   2945.0±103.5(5)   38.2±7.3(5)          1.29±0.22(5)                 1.297   93.1±1.3(5)  5.0±1.9(5)  0.8±0.8(5)  5.89±0.21(5)
VTI (port)                                            100.0±0.1(5)   3671.8±122.7(5)   50.0±4.7(5)          1.36±0.10(5)                 1.362   90.9±0.9(5)  5.6±1.5(5)  0.2±0.4(5)  7.34±0.25(5)
GROUND-X v2.3 legacy conflict (v4.2.5, ground_gx23)   100.0±0.0(5)    1858.2±43.8(5)   27.0±6.2(5)          1.45±0.32(5)                 1.453   95.1±1.0(5)  6.4±1.7(5)  0.2±0.4(5)  3.72±0.09(5)
GROUND-X v2.3 deployed v4.2.7 config B (ground_gx23c8)   99.9±0.1(5)    1712.2±53.8(5)   19.6±4.6(5)          1.14±0.24(5)                 1.145   96.5±0.9(5)  5.0±1.7(5)  0.2±0.4(5)  3.42±0.11(5)
  shuffled ontology (control)                         100.0±0.0(5)   2782.4±114.0(5)   38.0±4.1(5)          1.37±0.15(5)                 1.366   93.2±0.9(5)  5.2±0.4(5)  0.2±0.4(5)  5.56±0.23(5)
  random geometry (control)                           100.0±0.0(5)    1858.2±43.8(5)   27.0±6.2(5)          1.45±0.32(5)                 1.453   95.1±1.0(5)  6.4±1.7(5)  0.2±0.4(5)  3.72±0.09(5)
  w/o S-CRD                                           100.0±0.0(3)    2854.0±72.3(3)   42.3±3.5(3)          1.48±0.09(3)                 1.483   92.3±0.6(3)  6.3±1.2(3)  0.3±0.6(3)  5.71±0.14(3)
  no T-Box reasoning (E29)                            100.0±0.0(3)    2649.0±35.0(3)   33.0±3.5(3)          1.25±0.13(3)                 1.246   93.9±0.5(3)  5.7±2.1(3)  0.7±1.2(3)  5.30±0.07(3)
  LoRA-only (E35)                                     100.0±0.0(3)   2984.7±131.3(3)   36.3±9.0(3)          1.21±0.25(3)                 1.217   93.1±1.9(3)  5.3±0.6(3)  0.0±0.0(3)  5.97±0.26(3)
  write-back (E35)                                     99.9±0.1(3)   2237.3±138.0(3)   29.3±7.6(3)          1.31±0.33(3)                 1.311   94.6±1.4(3)  4.3±3.2(3)  0.3±0.6(3)  4.47±0.28(3)
```

PDF Table 7 printed R⊥ = mean of per-run ratios for GROUND (1.45) but its caption claims ratio of displayed means (27.0/1858.2 = 1.453); the Qwen cell 1.74 matches neither (1.41 / 1.408). OPERA V⊥ 28.4 and A⊥(VCD)=5.6, A⊑(KG-RAG)=0.4 in the PDF do not match the JSON (24.4, 6.6, 0.0).


### T11_fidelity
# T11 per-type fidelity

| Axiom type | Checked N_j | Passed P_j | Fidelity F_j |
|---|---|---|---|
| sub | 30146 | 28787 | 0.9549 |
| disj | 3302 | 3302 | 1.0000 |
| role | 9608 | 8986 | 0.9353 |
| overall | 43056 | 41075 | 0.9540 |

Deployed geometry = seed 0 (geometry_v23_s0); tolerance atol=0.0001 for inclusion predicates; disjointness = strict separation. Five-fit mean overall fidelity = 0.9572 (the manuscript's 0.957); seed-0 deployed = 0.9540. Hyperbolic cone diagnostics are NOT counted (reported separately: E46).

Per-seed rows in metrics.csv.


## 4. Issue ledger
| id | item | status | resolution |
|---|---|---|---|
| I01 | Table 2 | PATCH READY | tables/table2 regenerated from runs (CHAIR_s 32.8±1.7 / CHAIR_i 17.8±0.9, gx23c8); patch B.1 |
| I02 | Table 2 | PATCH READY | tables/table2 regenerated (AMBER-d 87.1 gx23s; MMHal 3.9 gx23c8); patch B.1 |
| I03 | Table 2 | PATCH READY | baseline cells re-rendered from the current JSON (tables/table2); patch B.1 |
| I04 | Table 3 | PATCH READY | tables/table3 regenerated with GROUND-X v2.3 identity throughout, MR-MKG and current backbone rows included; patch B.2 |
| I05 | Table 7 | PARTIAL | Table 7 recomputed from JSON under both conventions (tables/table7); deployed v4.2.7 row added via E36b rescoring |
| I06 | Table 12 | RESOLVED | copy error confirmed: DEV beta0=4 row is 40.8/1.1/33.3 (3 seeds); test values were pasted; Table 12 to be regenerated from Table X cells |
| I07 | Table 10 | RESOLVED | 0.957 = mean of five Stage-I fits; deployed seed-0 = 0.954; single-space/fixed-curvature cells are 85.6/85.9 (JSON), not 84.6/84.9; n_geo = 5 (full) / 3 (variants) |
| I08 | Table 1 | PARTIAL | Table 1 filled from the instrumented ledger (tables/table1); semantic review never performed -> HUMAN_REVIEW_REQUIRED |
| I09 | Table 6 | PARTIAL | Table 6 filled from E57 per-run counts with linking-rule disclosure (tables/table6); see I21 |
| I10 | Table 11 | RESOLVED | Table 11 computed with N_j/P_j (tables/table11) |
| I11 | Table 9 | PATCH READY | tables/table9 regenerated from matched seeds 0-2; oracle rows replaced by the justified oracles of E6; patch B.8 |
| I12 | Table 8 | PATCH READY | tables/table8 regenerated with single identity; patch B.7 |
| I13 | Text | PATCH READY | claim rewritten in manuscript/RESULTS_TEXT_DRAFT.md against Table 2 as rendered (losses on OPERA CHAIR, VTI AMBER named); patch A |
| I14 | Text | PATCH READY | claim withdrawn; RESULTS_TEXT_DRAFT reports GROUND = backbone on reasoning and MR-MKG leads; patch A |
| I15 | Text | PATCH READY | Fig 1 regenerated with η=0 identity path (figures/fig1_overview); patch A |
| I16 | Refs | PATCH READY | reference/label fixes listed in REPLACEMENT_PATCHES.md A6/A7 (author must apply in the source) |
| I17 | Table 4 | RESOLVED (finding) | Re-evaluated under the v4.2.7 claim rule (gxmed_s0-4, frozen medical config A, fusion not refit): VQA-RAD 55.6±0.1 vs frozen backbone 56.3, SLAKE 53.1±0.1 vs 53.0 (OPERA 54.4). The reviewed Table 4 (+0.8 / +1.5 over a 55.3 / 53.0 'baseline') is not supported; the legacy abnormality-claim variant `gr |
| I18 | Table 13 | PATCH READY | tables/table13 regenerated with paired image-clustered CIs (t13_paired); patch B.12 |
| I19 | Table 14 | PATCH READY | tables/table14 regenerated with backbone and LoRA-only rows (T14b); patch B.13 |
| I20 | Table 5 | PATCH READY | tables/table5 regenerated with N per run and the deployed v4.2.7 strict OCR-in row; patch B.4 |
| I21 | Method §III-E-b / Table 6 | UNRESOLVED | manuscript text must describe the implemented rule; Table 6 caption must disclose it |
| I22 | Rendering | RESOLVED | reporting-only fix in working copy; all tables re-rendered from the fixed lookup |
| I23 | Table 1 provenance | PARTIAL | axioms reproduced exactly (unordered); subtree_of provenance UNVERIFIED; document in Table 1 notes |
| I24 | Table 9 / router oracle | RESOLVED (finding) | E6 defined oracles on POPE (seeds 0-2, v4.2.7): gold concept support 89.9±0.8 acc / 87.9 adv-F1, gold-box ABox 90.5±0.8 / 88.2, combined 90.5±0.7 / 88.4 vs deployed 90.0±0.7 / 88.3 — within seed noise; the gold ABox raises adversarial precision (89.2 vs 88.1) and lowers recall (87.3 vs 88.5). Neithe |
| I25 | Table 10 / E7 | RESOLVED (finding) | rewrite §G and Table 10 caption; cone-only fidelity marked n/a |
| I26 | E5 / narrative | RESOLVED (finding) | state in Results/Limitations; no caption-quality claim |
| I27 | Eq. 12 vs code | CONFIRMED (code vs Eq. 12) | code multiplies route_p into the routed weights BEFORE the compatibility model and the per-row standardisation (ground_vlm.py:647-648, 690-694); the manuscript must state this order and drop the claim that the gate survives standardisation |
| I28 | Figure 6 / Table 12 (scaling) | RESOLVED | re-run at the deployed d=128 (experiments/E12b_agca_scaling_d128; fig_scaling regenerated); caption must disclose d, precision, k_v, kernel-only |
| I29 | Figure 3 / S-CRD selectivity | RESOLVED (finding) | Fig 3 replaced by the supported/unsupported split; claim of 'intended direction' narrowed |
| I30 | Table 2 / POPE class behaviour | RESOLVED (finding) | add P/R/yes-rate columns to Table 2 or an appendix table; narrative must not describe the gain as reduced over-affirmation |
| I31 | E2 / mechanism claim | RESOLVED (finding) | E2 TEST (POPE n=1000 x5 seeds; AMBER-d n=3000): evidence-only fusion without any T-Box closure/conflict = 89.8±0.9 acc / 88.2±2.2 adv-F1 / AMBER-d 87.2 vs deployed GROUND 90.0±0.7 / 88.3±2.2 / 87.1; generic write-back control with DEV-refit fusion 89.9±0.6 / 88.0±3.4; LoRA-only 87.9 / 84.4. The POPE |
| I32 | Image ABox quality | RESOLVED (finding) | report in E6/Limitations; motivates the oracle-ABox comparison |
| I33 | E3 / mechanism claim | RESOLVED (null finding) | the deployed yes/no path is causally insensitive to the T-Box hierarchy: the lexical lens already scores ancestor concepts directly, so hierarchy lifting is redundant; report as a null result | Config-B caption path (S-CRD on, 315 images, 96 tokens): relevant removal changes 61.6% of captions vs 23. |
| I34 | E9 / generality claim | RESOLVED (finding) | Table VI / §Generality must state that transfer across backbones is not established; 'mechanism transfers' is withdrawn |
| I35 | Process incident (E4) | RESOLVED (process) | helper stopped; duplicate s2 job parked; e4_submit now refuses to submit when metrics.json exists; incident disclosed in E4 results.md | Verified: the regenerated seed-1 run reproduces accuracy 0.889 exactly (pre-overwrite 0.889); seed-0 reproduces 0.895. Content of the affected dirs is unchanged. |
| I36 | E4 / POES claims | RESOLVED (null finding; all cells complete) | present POES as an optional, mechanistically defined but empirically inert component (negative analysis); remove it from the contribution list |
| I37 | Table 14 / symbolic-depth claim | RESOLVED (finding) | rewrite §V-K: report GROUND = backbone at all depths; LoRA-only control dominates; task composition (supervised same-dataset) limits any reasoning claim |
| I38 | E9 captions / cost | RESOLVED (finding) | Table VI generality rows and Fig. 5 updated; no caption-quality transfer |
| I40 | Router abstention (Fig. 2 / §III-D) | RESOLVED (finding) | Fig. 2 right panel replaced; text must say the gate is permissive on non-mention tokens (intervention coverage 98% at mentions, 59% elsewhere) |
| I41 | E3b / full controlled recompilation | RESOLVED (null finding) | report both intervention arms as null for the binary path; identify the parameter change (geometry + signatures) explicitly; a full Stage-II retraining on the edited ontology was not run |
| I42 | Figure 4 / coverage-corruption claim | RESOLVED (finding) | Figure 4 caption/text must separate retraining sensitivity (single seed) from inference-time dependence (none, 3 seeds); 'both coverage and semantic correctness matter to the resulting behaviour' is withdrawn for the deployed inference path |