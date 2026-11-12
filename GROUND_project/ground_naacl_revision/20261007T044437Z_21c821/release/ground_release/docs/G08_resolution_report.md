# G08 — "Removing claim fusion changes open-caption CHAIR_s" (Table 6)

**Status: RESOLVED** (the inconsistency is explained; the branch is verified inert on caption prompts from the saved
predictions and from activation counters; the ablation is isolated under the deployed configuration, E56, 18 cells).

## 1. Is the ablation retrained or inference-only?

Inference-only. The "w/o claim fusion" cells (`E21_ground_gx23_nofusion_*`, seeds 0–2) were produced from the same
Stage-2 checkpoints as the full model (`gx23_s0..2`) with the deployed inference environment minus the single
variable `GROUND_FUSION` (the logistic fusion coefficients); `GROUND_CLAIM=0,1,0.5` (α = 0: no additive shift) and
every other setting (ABox, grounding dir, POES η = 0, S-CRD for captions) were unchanged. Launch commands are in the
queue records (`ABnofu*`); no training job exists for this variant.

## 2. Why Table 6 shows a large CHAIR_s change

The manuscript's Table 6 compares the full-model row carrying the **stale legacy numbers** (CHAIR_s 24.4, GQA 61.4
— they belong to an older random-router draft, see the G0x list) with ablation cells from the current runs (CHAIR_s
32.7 ± 2.5, GQA 59.8 ± 1.5, seeds 0–2). On the current runs, matched seed by seed:

| metric (seeds 0–2) | full | w/o claim fusion | Δ |
|---|---:|---:|---:|
| POPE-adv F1 | 86.88 | 85.70 | −1.18 |
| POPE accuracy | 89.03 | 87.53 | −1.50 |
| AMBER-d F1 | 87.03 | 87.17 | +0.13 |
| CHAIR_s | 32.73 | 32.73 | **0.00** |
| CHAIR_i | 16.98 | 16.98 | **0.00** |
| GQA accuracy | 59.83 | 59.83 | 0.00 |
| MMMU accuracy | 52.93 | 52.89 | −0.04 |
| CCR_assert | 1.70 | 1.70 | 0.00 |

The 500 captions of each seed are **byte-identical** between the two runs (`scripts/diag/cmp_preds.py`: 0 of 500
differ for seeds 0, 1 and 2), so the claim branch does not touch open-ended captioning; the apparent 24.4 → 32.7
jump is entirely the stale full-model cell (5-seed current mean 32.4; 3-seed mean 32.7, identical to the ablation).
On POPE the branch is active: 37 / 42 / 26 parsed yes/no answers flip per seed (the raw-string difference of
~42 % is capitalisation, "Yes" vs "yes").

## 3. Branch activation on caption prompts

- By construction: the fusion processor is attached only when `ClaimParser.is_yesno(prompt)` and
  `ClaimParser.concepts(prompt)` both hold (ground/models/ground_vlm.py); the caption prompt
  "Please describe this image in detail." satisfies neither. `tests/test_claim_branch_prompts.py` asserts this for
  the caption prompt and six other open-ended instructions, and that bare existence questions do trigger it.
- Instrumentation: `GroundVLM.claim_stats` now counts, per generate(), yes/no prompts, parsed existence claims,
  fusion processors attached and fusion probabilities actually computed. `scripts/diag/claim_branch_activation.py`
  runs 50 caption prompts, 50 presence-dev questions and 50 GQA-dev questions through the deployed model
  (`G08/claim_branch_activation_gx23s`):

| prompt family (n = 50) | yes/no prompts | existence claims parsed | fusion attached | fusion fired |
|---|---:|---:|---:|---:|
| caption prompt ("Please describe this image in detail.") | 0 | 0 | 0 | 0 |
| presence-dev yes/no questions | 50 | 50 | 50 | 50 |
| GQA-dev questions | 6 | 1 | 1 | 1 |

  The branch never activates on caption prompts; on GQA it activates only for the rare bare existence question
  (1 of 50), which is why GQA moves by 0.00 (legacy pair) when fusion is removed.

## 4. Isolating the branch without changing unrelated settings (current configuration)

The legacy ablation predates G06/G07. Under the deployed v4.2.7 configuration the same single-variable ablation
(`gx23s_frozen_config_A.env` minus `GROUND_FUSION`, nothing else) is being re-run as `ground_gx23s_nofusion`
(E56: POPE, GQA, MMMU, AMBER-d × seeds 0–2) together with the missing full-model GQA / MMMU cells under v4.2.7
(E55). Captions are not re-run: they do not depend on the claim branch (identical outputs above), so the Table 6
caption cell of this row is "= full" by construction, as the S-CRD row already states.

Isolation check: the LM-only path is byte-identical across environments — the legacy `ground_gx23_nofusion` and the
v4.2.7 `ground_gx23s_nofusion` POPE runs (seed 0) differ in 0 of 1000 answers (acc 86.5, adv-F1 82.4 in both), i.e.
removing `GROUND_FUSION` removes exactly the claim branch and nothing else that changed between G06/G07 affects the
no-fusion path.

## 5. Result under the deployed v4.2.7 configuration (Table XXXI; `ground_gx23s` vs `ground_gx23s_nofusion`)

| metric | full (5 seeds) | w/o claim fusion (3 seeds) | matched seeds 0–2: full → w/o | Δ |
|---|---:|---:|---|---:|
| POPE accuracy | 90.0 ± 0.7 | 87.5 ± 1.2 | 89.90 → 87.53 | −2.37 |
| POPE-adv F1 | 88.3 ± 2.2 | 85.7 ± 3.5 | 87.69 → 85.70 | −1.99 |
| AMBER-d F1 | 87.1 ± 0.6 | 87.2 ± 0.5 | 86.67 → 87.20 | +0.53 |
| CHAIR_s | 32.8 ± 1.7 | = full (identical captions) | — | 0.00 |
| GQA | 59.8 ± 1.5 (3) | 59.8 ± 1.5 | 59.83 → 59.83 | 0.00 |
| MMMU | 52.9 ± 0.4 (3) | 52.9 ± 0.4 | 52.93 → 52.93 | 0.00 |

Reading: claim fusion is the component behind the POPE gain (−2.0 to −2.4 points when removed); it is inert on
captions, GQA and MMMU (identical outputs: the only existence-form GQA question in 50 flips nothing), and it costs
0.5 F1 on AMBER-d (within one seed std). The Table 6 sentence must therefore attribute the POPE change to the branch
and must not attribute any CHAIR or GQA change to it.
