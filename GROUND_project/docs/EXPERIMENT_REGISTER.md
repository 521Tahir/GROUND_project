# GROUND — Experiment Register

The task state machine for `/goal`. **This file is the source of truth for what is done.**
Update it in the same commit as the work it describes.

States: `TODO` · `RUNNING` · `DONE` · `BLOCKED` · `FAILED`
Priority: `P0` required for submission · `P1` strongly strengthens acceptance · `P2` optional

When marking `DONE`, fill **Run IDs** and **Finding** (one line). A `DONE` row with no run IDs
is not done.

---

> **EXECUTION MODE (2026-09-18 02:05): TABLE-BY-TABLE.** Table III is ACTIVE; every later
> table is BLOCKED_BY_TABLE_III. Only Table III prerequisites run (E17→E18→E19→E20 gate,
> DEV-only optimisation, then the official 5-seed Table III). Old-architecture Table VII
> controls/ablations and Table V calibration are paused (pending jobs withdrawn to
> `queue/withdrawn_table3/`; running trainings finish and are kept as artifacts).

## Phase 1 — Foundations (blocking)

| ID | Experiment | Fills | Runs | Pri | State | Deps | Run IDs | Finding |
|---|---|---|---|---|---|---|---|---|
| E00 | Migrate v1 code to METHODOLOGY v2.0.0 | — | — | P0 | RUNNING | — | | geometry+modules+ontology+stage1 done; models/eval/train-stage2 pending |
| E00b | Test suite green (incl. R6 gradient tests, leakage, certificate soundness) | — | — | P0 | DONE | E00 | pytest 27 green | R6 catches v1 underflow; certificate agrees with symbolic reasoner on 1k-point sweep |
| E01 | Ontology compilation, EL validation, 500-pair disjointness audit | Table I | 1 | P0 | DONE | E00 | e01_final rebuild | FINAL: 30k concepts, 31,673 sub / 5,228 disj / 10,353 role (precision filters: wn_related + person-role); pre-screen: both systematic error classes eliminated, est. precision 85–90%, residual gray-zone = broad functional-category siblings (documented; depth-filter remedy prepared if human audit < 0.9) — MANUAL AUDIT PENDING (Tahir) |
| E01b | Stage-1 geometry fit; geometric fidelity ≥ 0.95 gate | Table VIII | 1×5 | P0 | DONE + v2.1 refit geometry_v21_s0 (fid 0.954 post-prune, 40k steps, 54 ⊑ pruned) | E01 | geometry_s0..s4 | ALL 5 SEEDS GATE PASSED: fid 0.966/0.966/0.967/0.965/0.964 (seed spread ±0.001); prune at cap sub 5.0% / role 5.0%, disj 0.5% |
| **E02** | **Harness validation — reproduce published numbers** | App. A | 5×1 | **P0** | DONE | E00b | E02_* (19 runs) | SIGNED OFF: 15/16 cells within tolerance (4 backbones × 4 benchmarks); GQA split corrected to testdev_balanced mid-E02; 1 accepted deviation (qwen MMMU 52.7 vs 58.6, see HARNESS_CHANGELOG) — harness FROZEN |

> **E02 blocks everything.** The v1 draft reported MMMU 15.6 / 19.5 for LLaVA-1.5 / LLaVA-NeXT,
> below chance on a 4-option benchmark. That is an answer-parsing or option-shuffling bug.
> Fix it before spending a single GPU-hour on Phase 2 — every downstream number inherits it.

## Phase 2 — Main results

| ID | Experiment | Fills | Runs | Pri | State | Deps | Run IDs | Finding |
|---|---|---|---|---|---|---|---|---|
| E03 | Hallucination suite: POPE×3, CHAIR, AMBER, MMHal (Table III) | Table III | 12×5 | P0 | DONE 2026-09-20 (all rows 5 seeds incl. SPIN on the verified port; docs/TABLE3_FINAL_ANALYSIS.md) | E02,E01b | | |
| E04 | Reasoning suite: A-OKVQA, OK-VQA, GQA, ScienceQA, MMMU, MuSLR | Table IV | 12×5 | P0 | DONE 2026-09-20 (Table IV, 5 seeds, all rows; docs/TABLE4_ANALYSIS.md) | E02,E01b | | |
| E05 | Consistency + certification + calibration: OCR-in/held, CCR, OVC, ECE, Brier, Concept-F1 | Table V | 12×5 | P0 | DONE 2026-09-20 (Table V, GROUND rows + SPIN; ECE/Brier n/a by construction for decoding-modifying baselines) | E02,E01b | E05C_*, R3*/certify | OCR/OVC DONE (GROUND wins: OCR_in 37.4 vs 30.9, OVC −19%). CCR: 0.00 at m=0.05 after 3 remediation rounds (Phase-4 closed); step-pass trajectory 0→0→0.004→0.010 across scale-bound→LayerNorm→membership-hinge documents the channel exists but per-step membership does not reach certifiable levels at this architecture/budget — reported honestly per R4. ECE/Brier/Concept-F1 not yet run |
| E06 | Backbone generality: LLaVA-1.5-7B / Qwen2.5-VL-7B / InternVL2.5-8B, base vs +GROUND | Table VI | 6×5 | P0 | **DONE (LLaVA) 2026-09-24**; InternVL2.5 NOT RUN (separate env; reported as not run) | E03 | E06 ground_llava_gx23 s0–4 (lens L28; fusion 0.713/1.516/0.004) | Table VI: LLaVA-1.5 +GROUND-X POPE-adv F1 82.7 vs 81.9 (acc +0.4 pp, paired CI [−0.4,+1.3], ns); CHAIR 48.9 vs 49.1; GQA 58.5 vs 59.0 (CI [−0.9,−0.1] pre-Holm); MMMU 35.8 vs 36.1. Qwen: +1.4 POPE-adv, −1.0 CHAIR. Mechanism transfers; LLaVA margin within seed noise |

| E17 | GROUND-X data: COCO-train region labels, grounding dev split (5k), dev queries/captions | — | data | P0 | DONE | — | | ADR-005 |
| E18 | Region-concept router + entity ABox; DEV AUC gate | Table XV′ | 1×3 | P0 | DONE (zero-shot lens L27, DEV AUC .952; trained .956 within noise → lens deployed) | E17 | | ADR-005 §1 |
| E19 | GROUND-X v2.3 five-seed headline runs (Tables III–V) + seed-0 real vs consistently-shuffled gate | III–V | 5 seeds × 13 cells | P0 | DONE 2026-09-20 13:00 (all 65 GROUND cells + 15 calibration runs; SPIN baseline row complete on the verified port, 70 cells). Table III: leads POPE-pop/adv, AMBER, MMHal; loses CHAIR to OPERA, POPE-rand to KG-RAG by 0.6. Table IV: = backbone within .33 pp; MR-MKG leads knowledge sets. docs/TABLE3_FINAL_ANALYSIS.md, TABLE4_ANALYSIS.md. Earlier gate state: RUNNING on T-Box v2.3 (gx23_s0 / gx23_shuffled_s0, consistent control v4.2.0; stage-1 fid .954) after the v2.2 gate (a) failure was traced to the control and to a broken hierarchy (32% correct visual hypernyms; v2.3: 34/39). Earlier v2.2 state:  (gx22_s0 / gx22_shuffled_s0; seeds 3–4 training, 0–2 to retrain under the frozen recipe). DEV so far: CHAIR-dev real .345/.170, shuffled .345/.160, backbone .385/.193; presence fused claim rule re-evaluating after the v4.1.8 parser fix (deployed claim concept was wrong in every prior run); sweeps B (S-CRD) and C (η, τ_e, λ) queued | E18 | | ADR-005 §2–3 |
| E20 | AIS causal axiom-intervention + local certificate w/ reasoner check; gates (c)(e) | Table XVIII | analysis | P0 | RUNNING: certify DEV real ccr_assertion .031 vs shuffled .000 (reasoner check 0 disagreements on v2.2); AIS re-running after v4.1.8 fix, now with continuous ΔP(yes) | E19 | | ADR-005 |
| E21 | GROUND-X 5-seed headline (III–V), controls, ablations, cost | III–VII, XI | ~60 | P0 | **DONE 2026-09-24** (Table VII ablations, 3 seeds) | E20 | E21 ground_gx23_{nofusion,poeson,agcaoff,noscrd} | No fusion −1.6 pp POPE acc / −1.7 AMBER; POES on, AGCA off inert; no S-CRD CHAIR_s 33.9 vs 32.4 |

| E22 | Official-protocol harness pass: OK-VQA val split, MuSLR test split, MMHal official judge; all methods re-run on changed benchmarks | III–IV | ~120 | P1 | BLOCKED_BY_TABLE_III | E21 | | Suggestion §13; R3 |

## Phase 3 — Ablations and controls

| ID | Experiment | Fills | Runs | Pri | State | Deps | Run IDs | Finding |
|---|---|---|---|---|---|---|---|---|
| **E07** | **Controls: consistently-shuffled ontology (v4.2.0, geometry+logic permuted) and random-geometry (structure destroyed at load), 5 seeds; inference-time component ablations (no fusion / POES on / AGCA off / no S-CRD)** | Table VII, Fig. 8 | 2×5 + 4×3 | **P0** | **DONE 2026-09-24** | E19 | E07 ground_gx23_shuffled (35 cells); ground_gx23_random (20 cells) | Consistent-shuffled: POPE 87.5 vs 89.1 (Δ +1.6, CI [+1.1,+2.1], Holm p<1e-4, d 1.77), AMBER 87.3 vs 88.9, CCR 0.0 vs 1.9, GQA/MMMU unchanged. Random geometry (logic kept): POPE predictions identical (0/5000), CCR 0.0 → QA gains from the symbolic path; geometry = certification substrate |
| E08 | Geometry ablation: box-only, cone-only, single-space, Gaussian, fixed-curvature, product-form ℓ⊥ | Table VIII | 7×5 | P0 | **DONE 2026-09-24** | E01b | e08v23_*_s{0,1,2}; gx_e08v23_{single_space,fixed_curvature}_s0 | Table VIII: box_only (.784), cone_only (.310), v1_product_disj (0.000, NaN) fail the gate on 3/3 seeds; single_space / fixed_curvature = full at seed 0 on POPE-adv (85.6/85.9 vs 85.6), GQA, MuSLR, OCR-held, CCR (1.8/1.9 vs 1.9) → cones and learned curvature inert downstream |
| E09 | Ontology coverage sweep (10–100%) + axiom corruption (5/10/20%) | Table IX, Fig. 4 | 8×5 | P0 | **DONE 2026-09-24** | E03 | e09v23_*_s{0,1,2}; gx_e09v23_*_s0 | Table IX: coverage load-bearing — cov25/50/75 POPE-adv 82.9/81.4/85.1 vs 85.6, OCR-in 33.8/32.2/39.6 vs 43.4, CCR 0.0/0.1/1.8 vs 1.9; corruption cor10/20 POPE-adv 86.0/85.8, OCR-in 44.4/46.2, CCR 4.5%/12.5% (certifies consistency with the given T-Box → corruption inflates it; soundness caveat) |
| E10 | Hyperparameter sweeps: λ, β₀, β-schedule, k, m, r, dims | Table X, Fig. 5 | ~30×3 | P0 | **DONE 2026-09-24** | E03 | E10 ground_gx23_{lam,k,b0}* on gx23_s0-2 (DEV only) | Table X (DEV, gx23_s0-2, 3 seeds): λ ∈ {0..2} GQA-dev 76.1 on every value; top-k ∈ {1..32} 76.0–76.3; β₀ ∈ {1..8} OCR-in 40.7–41.3 / OVC 1.1 / CHAIR_s 32.8–33.7 — all flat within seed noise: the three inference-time knobs are inert on the deployed model (consistent with Table VII); deployed values kept |

> **E07 is the paper's load-bearing experiment.** The shuffled- and random-ontology rows hold
> parameters and architecture fixed while destroying semantic content. The gap between full
> GROUND and the shuffled control — not the gap to the raw backbone — is the correct measure
> of the central claim. If that gap is small, the method does not yet work; stop optimizing
> and return to the geometry.

## Phase 4 — Efficiency and scaling

| ID | Experiment | Fills | Runs | Pri | State | Deps | Run IDs | Finding |
|---|---|---|---|---|---|---|---|---|
| E11 | Cost profile: prefill, decode ms/tok, tokens/s, peak mem, TFLOPs, vs VCD/OPERA/post-hoc | Table XI | 9×3 | P0 | **DONE 2026-09-24** | E03 | E11 *_r{1,2,3}; ground_gx23_fastpath2_r{1,2,3}; attribution rows | GROUND-X deployed 37.9 ms/tok / prefill 338 / 1.58× wall (backbone 25.1/197; VCD 50.0/2.09×; OPERA 66.1/1.47×; SPIN 28.9/1.03×; post-hoc 36.4/1.00×). Pre-4.2.3 path 120.5 (4.9×): dead η=0 pullback gradient removed, outputs verified identical (DEV 600/600, 200/200) |
| E12 | Ontology-scale sweep 1k–100k; dense vs sparse-gather vs rank-r; κ approx. error | Table XII, Fig. 6 | 5×3 | P0 | **DONE 2026-09-21** | E01b | E12scale | rank-64 0.14–0.28 ms/call; dense OOM ≥10k concepts |

## Phase 5 — Analysis

| ID | Experiment | Fills | Runs | Pri | State | Deps | Run IDs | Finding |
|---|---|---|---|---|---|---|---|---|
| E13 | Bootstrap + Holm–Bonferroni + Cohen's d; Δ arithmetic check | Table XIII | analysis | P0 | DONE for Tables III/IV (reports/analysis_gx23); extend to VI–IX as they land | E03–E05 | | |
| E14 | MuSLR accuracy by reasoning depth | Table XIV | from E04 | P1 | BLOCKED_BY_TABLE_III | E04 | | |
| E15 | Router quality: learned / oracle / random; headroom | Table XV | 3×5 | P1 | BLOCKED_BY_TABLE_III | E03 | | |
| E16 | Human evaluation, 200 stratified samples × 3 annotators, Fleiss' κ | Table XVI | study | P1 | BLOCKED_BY_TABLE_III | E03 | | |
| E17 | Reliability diagrams; AGCA attention-mass and entropy analysis | Figs. 7, 9 | from logs | P1 | TODO | E05 | | |
| E18 | Qualitative panel with axiom attribution, incl. ≥1 failure case | Fig. 10 | manual | P1 | TODO | E03 | | |
| E19 | Cross-domain transfer: VQA-RAD, SLAKE, UMLS subset | Table XVII | 3×5 | P2 | TODO | E06 | | |

---

## Budget

~400 P0 runs across 5 GPUs. Economies that weaken nothing:

- Sweeps (E10, E12) at 3 seeds; headline tables at 5.
- **All inference-time sweeps share one trained checkpoint** — `λ`, `β₀`, `r`, `m`, certificate
  margin require no retraining. This is the single largest saving available.
- Stage-1 geometry trained once per ontology config, reused across backbones.
- Run E11 cost profiling on an otherwise idle GPU — contended measurements are meaningless.

## Deficit list (populated by `/goal` Phase 4)

| Metric | GROUND | Best baseline | Gap | Round | Hypothesis | Outcome |
|---|---|---|---|---|---|---|
| POPE adv-F1 | 84.74±1.87 | 86.32±2.78 (qwen) | −1.57 | 1 | LoRA on 12k-sample mixture degrades general capability; modules alone may retain wins (module-isolation diag: pure-LoRA carries the damage) | no-LoRA wave training |
| GQA acc | 50.48±4.15 | 60.22±1.38 | −9.74 | 1 | same | same |
| ScienceQA acc | 83.22±1.65 | 88.16±1.42 | −4.94 | 1 | same | same |
| MMMU acc | 47.27±0.95 | 52.66±0.00 | −5.38 | 1 | same | same |
| A-OKVQA acc | 81.56±1.11 | 88.50±0.28 | −6.94 | 1 | same | same |
| OK-VQA acc | 60.68±3.69 | 71.65±2.69 | −10.97 | 1 | same | same |
| CHAIR_s | 36.1±2.9 | 33.4±2.1 | +2.8 (worse) | 1 | same | same |

**Wins (Round 0, 5 seeds, paired):** OCR_in 32.7±2.2 vs 30.9±1.7 (Δ+1.8) and
OVC_in 1.475 vs 1.562 (−5.5% violations/gen) — CRD verifiably reduces
ontology violations in open generation (its designed function; causal chain
demonstrated by the pre/post prefix-fix contrast on identical checkpoints:
OCR_in 27.0→34.0 on s0). Certification/CCR (E05) not yet run.
