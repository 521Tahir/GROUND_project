# Trained GROUND MLLM — where baselines are stronger, and why (M10)

**Sources.** Every number comes from earlier run artefacts:
- `$GROUND_RESULTS` run directories, rendered by `scripts/build_paper_tables.py` into `GROUND_V1/paper/tables/reused/*.tex`;
- `docs/RESULTS_DRAFT.md` §5.15–5.20 and the experiments it names (E26, E29, E35, E37, E38, E42, G06–G09, R2VAL);
- `experiments/ground_vnext_20261010T021748Z/results/length_matched_chair.csv` (`scripts/length_matched_chair.py`).

The protocols were verified in earlier audit rounds:
- E26: parser v4.2.5 re-runs;
- G09: CHAIR audit, deployed run `E54_ground_gx23c8_captions_n500_s0`;
- E31: cell audit.

## 1. Gaps, verified protocol, dominant cause

| Benchmark | GROUND | Stronger method | Protocol checks | Dominant cause (evidence) | Outcome |
|---|---|---|---|---|---|
| CHAIR_s ↓ | 32.8 ± 1.7 (gx23c8, 5 seeds) | OPERA 17.6 | same 500-image val2014 samples (seeds 0–4), same CHAIR extractor and synonym list (G09 audit); unique-object CHAIR_i documented as a deviation for all methods | **Caption length and object recall.** OPERA's captions are about half as long and recall 47.1% of gold objects against GROUND's 60.8%. Truncating every caption to 80 words narrows the gap from 15.2 to 6.4 points (13.3 vs 19.7), with OPERA's recall still lower (42.1 vs 47.0). GROUND's own S-CRD lowers CHAIR by suppressing mentions (recall 68.5 → 64.0, E42). | OPERA remains better on CHAIR at matched length; part of its advantage is a recall trade-off |
| CHAIR_i ↓ | 17.8 | OPERA 12.3 | as above | as above | OPERA better |
| AMBER-d F1 | 87.1 | VTI 88.5 ± 0.6 | AMBER parser corrected for all methods (E26; the earlier AMBER lead was an artefact) | The lens-only control (E29) equals the full model (87.4 vs 87.3), and the shuffled ontology also gives 87.2. GROUND's AMBER score is the backbone's: the ontology adds nothing to discriminative AMBER. | VTI better; GROUND at backbone level |
| MMHal | 3.9–4.0 | ASD/AOD 4.1 | same judge prompt and protocol (E38) | within about 0.1, inside seed noise | effectively tied; reported as AOD ahead |
| GQA | 60.1 ± 1.1 | MR-MKG 63.5 (task-trained KG adapter); GROUND-TL 63.5 | GQA testdev-balanced, same answer normalisation for all | **Task adaptation, not architecture.** A LoRA-only adapter on the same 12k mixture, with no ontology modules (E35, 3 seeds), reaches 63.8 ± 1.1, so GROUND-TL's gain is explained by the adapter. Zero-shot GROUND equals the backbone (60.2). | Task-adapted rows are reported separately from zero-shot rows; no architectural claim |
| MuSLR | 58.8 ± 0.3 | GROUND-TL 67.0 ± 2.3; MR-MKG 65.9 | same split | Same as GQA: GROUND-TL is the task-adapted variant. | Same |
| MMMU | 53.0 | GROUND-TL 54.3; LoRA-only 53.9 | MMMU validation, fixed option parser (harness bug fixed earlier) | Task adaptation | Same |
| Decode speed | slower prefill than SPIN/ASD/VTI | SPIN, ASD, VTI | profiler on one card (VNEF2) | the extra lens and claim pass at prefill | reported |

## 2. Controlled improvement attempts (hypothesis → result; all runs preserved)

| ID | Hypothesis | Change | Result | Kept? |
|---|---|---|---|---|
| G06 | The disjointness-conflict score was unbounded (a sum) | max instead of sum (METHODOLOGY 4.2.6) and γ_O reselected on DEV | POPE-adv 88.0, CHAIR_s 32.8, strict OCR-in 70.2; AMBER-g CHAIR worse (9.2) | kept (correctness fix) |
| G07 | Claim rule should follow the paper's same-entity definition | entity-strict claim fusion | POPE 91.1 / 89.5 / 88.3 | kept |
| R2VAL v4.2.8-rc1 | Gated, conflict-only S-CRD restores recall | SpanCRDv2 gated/bounded and CRD reset | object recall +7 pp vs released; CHAIR **ties** (criterion not met) | not adopted as the default; reported |
| E29 | The T-Box drives the POPE/AMBER gains | no hierarchy lift, λ_c = 0, γ_O = 0 | POPE 89.2 vs 89.1; AMBER 87.4 vs 87.3 | negative finding reported: gains come from the lens |
| E37 | Better ABox evidence raises POPE | oracle COCO boxes | POPE 89.0; CHAIR_s 31.1 | POPE errors are not ABox errors |
| E35 | Task gains need the ontology | LoRA-only control | GQA 63.8, MMMU 53.9, POPE-adv F1 84.4 | task gains come from adaptation |
| Length control | OPERA's CHAIR lead is a length effect | truncate all captions to K words | gap 15.2 → 6.4 at K = 80 | partially; OPERA still better |

## 3. Decision (Step 6)
- **No change** to the trained GROUND MLLM met the bar of an improvement without regressions. The diagnosed gaps have measured causes:
  - caption length and recall (CHAIR);
  - an ontology-inert discriminative benchmark (AMBER);
  - task adaptation (GQA, MuSLR, MMMU).
- In V2 the trained GROUND MLLM is a **supporting system**: one evidence term is optional and not needed (plain-Qwen evidence matches it), and its standard-benchmark results are reported with every loss.
- GROUND-TL is labelled task-adapted and never compared as zero-shot.
- **Status: M10 — diagnosed, with honest scope revision.** It is *not* a performance win: OPERA (CHAIR), VTI (AMBER) and task-adapted models (GQA, MuSLR) remain better on those metrics.
