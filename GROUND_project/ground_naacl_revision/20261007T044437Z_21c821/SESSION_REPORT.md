# Session report (interim) — GROUND NAACL revision run 20261007T044437Z_21c821

RUN_ROOT: /home/tahirahmad/GROUND_project/ground_naacl_revision/20261007T044437Z_21c821
CODE (worktree, branch naacl-revision, HEAD e525690): RUN_ROOT/code/GROUND_project

## 1. Status of experiments / issues
See EXPERIMENT_PLAN.csv (status per experiment) and ISSUE_STATUS.csv (32 evidence-backed issues). verify_results.py: 0 errors.

## 2. Completed experiments (numbers in experiments/*/results.md and tables/*)
- T11 per-type fidelity: sub 28,787/30,146 = 0.955; disj 3,302/3,302 = 1.000; role 8,986/9,608 = 0.935; overall 0.954 (five-fit mean 0.957).
- Table 1 ledger: proposed 35,648 ⊑ / 165,842 ⊥ / 18,594 ∃; accepted 31,130 / 4,147 / 12,639; semantic (automated) rejections 4,518 / 161,675 / 5,955; coherence rejections 0 / 20 / 0; unresolved 0; identity holds; NO human review.
- Table 6: C_ext 100, C_link 100 (no-abstention linker), C_elig 100, P_local 1.9 ± 0.6, P_joint|elig 0.0, P_joint,all 0.0 (5 runs × 200).
- Table 7: deployed captions R⊥ = 1.14 ± 0.24 % (mean of per-run ratios; 1.145 ratio of means), C⊥|elig 96.5; backbone 1.41 / 92.6; KG-RAG 1.23 / 94.4; legacy GROUND 1.45 / 95.1.
- E8 (HermiT): T_train consistent, 0 unsatisfiable concepts; held axioms entailed 34 ⊑ / 1 ⊥ / 103 role (= closure); T_new 875 / 828 / 2,423.
- E1 fixtures: 10/10 pass (incl. reasoner-failure path). E7: full = no-cone = fixed-curvature per seed (identical fidelity, pruning, loss); gradient test 3/3.
- E5: deployed captions CHAIR_s 32.8 vs backbone 33.4 (n.s.), object recall 60.8 vs 68.5, precision 82.2 vs 83.2; OPERA CHAIR 17.6 with 81 words and recall 47.1.
- E5b: contested supported tokens drop 0.091 (25% suppressed, 79% emitted) vs unsupported 0.077 (29%, 52%).
- Table 13 (E39b): POPE acc +2.38 [1.42, 3.33] pp vs backbone (Holm sig.), F1 rand +4.18, pop +3.71, adv +1.91 [0.44, 3.42] (p_Holm 0.29); reasoning non-inferior at 1 pp on all six.
- E2 DEV fits: deployed 94.0 vs evidence-only 93.8–94.0 vs LM-only 92.7–92.8; POPE class behaviour: yes-rate 46.6 vs 41.0, adv precision 88.1 vs 93.1, recall 88.5 vs 80.5.
- Evidence map: 277 PDF cells checked; T2 57 verified / 2 identity-mix / 25 stale; T3 32/3/13 + MR-MKG omitted; T8 35/3/14; T10 8/3/5; T12 18/0/4; T13 5/2/1; T5 30/3/3; T9 7/1/1.

## 3. Running / queued
E3 seed 0 (GPU); E2 POPE/AMBER-d evals; E11b cost runs (6); E4 train-off retrainings (3); E6 oracle POPE (9, held); E9 LLaVA fits/evals (held). Resume: RESUME.md.

## 4. Claims
Supported: best POPE F1 on all partitions among same-backbone methods (accuracy gain significant after Holm; adversarial F1 not after Holm); lowest opportunity-normalised held-out disjointness violation rate on captions; exact box fidelity 0.954 with HermiT-verified consistency; reasoning non-inferior.
Weakened: "best on all seven hallucination measures" (false: CHAIR/AMBER/MMHal), "highest on six reasoning benchmarks" (false: MR-MKG; GROUND = backbone), caption-quality improvement (recall loss), ontology as the source of the POPE gain (evidence-only fusion ≈ equal on DEV; test pending), geometry-contribution claims (hyperbolic factor inert for boxes), oracle-routing analysis (inert rows), certification as a guarantee (P_joint = 0).
Untested / pending: E2 test comparison, E3 interventions, E4 POES factorial, E6 defined oracles, E9 LLaVA; all human-validation claims.
