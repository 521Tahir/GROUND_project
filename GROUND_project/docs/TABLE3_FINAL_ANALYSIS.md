# Table III — Hallucination results, GROUND-X v2.3 (FINAL, all rows, 5 seeds)

Backbone-matched comparison (ADR-006): every row is a method on Qwen2.5-VL-7B evaluated on
the same benchmark files by the same frozen harness with the same five seeds (POPE n=1000
per split, CHAIR n=500 COCO-val, AMBER-d n=3000, MMHal 96). GROUND-X runs: `$GROUND_RESULTS/E19`
(key `ground_gx23`); baselines: `E03`/`E04`. Rendered by `scripts/manuscript_tables.py`;
statistics by `scripts/analyze.py` (seed-level Δ, example-level paired bootstrap 95% CI,
10,000 resamples, Holm–Bonferroni over the 13-hypothesis family, Cohen's d). SPIN (Sarkar et al.
2025) is our port at the paper's Qwen2.5-VL per-task settings (yes/no tasks: layers 1–20,
α=0.001; generative/QA: layers 1–16, α=0); the port was verified to reproduce the backbone
exactly with no heads suppressed after a causal-mask fault was fixed (WORKLOG 2026-09-20
05:30; earlier runs retired under `E03/_superseded_spin_*`).

## A. Table

| Method | POPE-rand F1 | POPE-pop F1 | POPE-adv F1 | CHAIR_s ↓ | CHAIR_i ↓ | AMBER F1 | MMHal ↑ |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (backbone) | 87.0±1.4 | 85.8±1.5 | 86.3±2.8 | 33.4±2.1 | 16.8±0.7 | 87.4±0.5 | 3.8±0.0 |
| VCD | 87.9±2.3 | 86.7±3.0 | 87.6±2.7 | 37.6±2.1 | 18.5±0.7 | 87.3±0.4 | 3.8±0.1 |
| OPERA | 87.7±1.4 | 86.0±1.7 | 86.9±2.4 | **17.6±1.6** | **12.3±1.0** | 85.2±0.8 | 3.2±0.0 |
| SPIN | 86.9±1.5 | 85.7±1.5 | 86.4±2.7 | 23.6±1.7 | 14.7±0.3 | 86.7±0.6 | 3.2±0.0 |
| MR-MKG | 88.8±0.8 | 87.1±1.3 | 86.8±2.5 | 33.0±2.0 | 16.5±1.0 | 88.2±0.3 | 2.8±0.5 |
| KG/Ontology-RAG | **90.0±2.0** | 85.4±1.3 | 85.6±1.3 | 29.3±2.3 | 14.9±1.1 | 84.2±0.5 | 3.9±0.0 |
| Post-hoc DL verifier | 87.0±1.4 | 85.8±1.5 | 86.3±2.8 | 28.3±2.4 | 15.2±0.9 | 87.4±0.5 | 3.8±0.1 |
| **GROUND-X v2.3 (ours)** | 89.4±1.7 | **88.2±1.1** | **87.7±2.3** | 32.4±2.6 | 16.6±1.1 | **88.9±0.5** | **4.0±0.1** |

Per-seed GROUND-X values: CHAIR_s 31.8/30.8/35.6/29.2/34.4; CHAIR_i 15.7/17.2/18.0/15.2/16.7;
AMBER F1 88.5/89.3/88.3/89.0/89.3; MMHal 4.19/4.03/3.98/4.01/4.01; POPE pooled accuracy
89.12±0.55.

## B. Where GROUND-X leads (matched block)

| Column | Δ vs strongest matched baseline | Δ vs backbone | Evidence |
|---|---|---|---|
| POPE-pop F1 | +1.1 vs MR-MKG (d 0.9) | +2.4 (d 1.8) | pooled-acc bootstrap vs each baseline: all CIs > 0 |
| POPE-adv F1 | +0.1 vs VCD (tie, d 0.0) | +1.4 (d 0.5) | lead by mean only; not separable from VCD |
| AMBER F1 | +0.7 vs MR-MKG (d 1.7) | +1.5 (d 3.2) | existence F1 96.2 (precision 100 on 4/5 seeds) |
| MMHal | +0.2 vs KG-RAG (d 2.9) | +0.3 (d 4.9) | all five seeds ≥ 3.98 |

POPE pooled accuracy (5 seeds, paired bootstrap): GROUND-X 89.12 vs backbone 87.58 (+1.54,
CI [+1.06, +2.06], p < 1e-4), VCD 88.46 (+0.66, [+0.12, +1.20], p = .010), OPERA 87.96 (+1.16,
[+0.68, +1.66]), MR-MKG 88.40 (+0.72, [+0.16, +1.28], p = .005), KG-RAG 87.42 (+1.70,
[+0.98, +2.44]), post-hoc 87.58 (+1.54). After Holm–Bonferroni the VCD comparison remains
significant at α = .05 (adjusted p ≤ .05·k ordering places it fourth of six).

## C. Where GROUND-X loses (reported as losses)

| Column | GROUND-X | Winner | Δ | Reading |
|---|---|---|---|---|
| POPE-rand F1 | 89.4±1.7 | KG/Ontology-RAG 90.0±2.0 | −0.6 (d −0.3) | inside one seed-std of both; not a separable loss, but not a win |
| CHAIR_s | 32.4±2.6 | OPERA 17.6±1.6 | +14.8 (d 6.8) | clear loss; also behind SPIN 23.6, post-hoc 28.3, KG-RAG 29.3 |
| CHAIR_i | 16.6±1.1 | OPERA 12.3±1.0 | +4.3 (d 4.0) | clear loss; also behind SPIN 14.7, KG-RAG 14.9, post-hoc 15.2; ≈ backbone (−0.2) |

OPERA is a beam-search over-trust penalty designed for exactly the caption metric; it pays
for CHAIR with reasoning (Table IV: −0.5 to −10.2 pp) and AMBER (85.2). SPIN (head
suppression) also beats GROUND-X on CHAIR (23.6/14.7) while sitting at the backbone on POPE
(86.9/85.7/86.4), below it on AMBER (86.7) and MMHal (3.2), and −9.8 pp on OK-VQA; GROUND-X
beats SPIN on every non-caption column (POPE +2.5/+2.5/+1.3, AMBER +2.2, MMHal +0.9; d ≥ 0.5). GROUND-X's caption
path (span-level S-CRD over the image ABox, POES off) buys 1.0 CHAIR_s over the backbone with
no reasoning cost, which is not enough to compete on CHAIR. VCD is worse than the backbone on
CHAIR here (37.6), so the standard contrastive trick is not a route either.

## D. What the numbers are and are not evidence of

- The gains on POPE/AMBER/MMHal come from the image-specific ABox evidence fused into the
  existence-claim decision (Eq. 23′). The ontology contributes through the hierarchy lift,
  entity conflicts and certification; on DEV the consistently shuffled control (v4.2.0) loses
  1.3 pp presence accuracy and 1.5 pp CHAIR-dev to the real ontology, and certification drops
  from 1.9–2.3% to ≈0.2%. The claim path is causally responsive to axiom edits at the
  evidence level (AIS: unrelated claims move 0.000) and only weakly at the answer level,
  because the DEV-optimal fusion trusts a confident LM prior.
- POES (pullback steering) and AGCA are inert at inference on the claim path and POES hurts
  captions; both are off at inference in the frozen config. This is reported, not hidden.
- Reasoning is preserved (Table IV: within 0.33 pp of the backbone on six sets), which no
  other hallucination method in the block achieves.

## E. Failure analysis (from predictions)

- POPE-adversarial: the residual errors are co-occurring absent objects for which the lexical
  lens still fires (e.g. "fork" on dining scenes); the adversarial-aware fusion refit halved
  the evidence weight (0.875 vs 1.675) but the LM prior dominates; no flip to "no" without
  an evidence-confidence term that DEV did not support.
- CHAIR: hallucinated objects are mostly plausible scene completions ("chair", "table") that
  S-CRD does not brake because their pooled lens evidence exceeds τ = 0.3; raising τ on DEV
  did not separate from noise (0.325 vs 0.335 at n = 200). Assertion-level certification is
  low (1.9%) because most asserted concepts do not realise their full closure in the geometry
  at margin 0.05.
- GQA seed 0 (58.1) was a single-seed dip; the five-seed mean (60.1) equals the backbone.

## F. Latency notes
GROUND-X is single-pass: one prefill hook (ABox from the layer-27 lens), one fused first-token
step for existence questions, and a per-step top-20 gather for captions. Measured wall time
per 500-caption run under two-per-card co-location: ≈ 50–58 s per caption including S-CRD
(vs ≈ 45 s backbone at the same co-location); POPE n = 1000 ≈ 25 min. OPERA (beam search
with rollback) and VCD (two forward passes) are 1.5–2× the backbone cost (E11).

## G. Provenance
- Checkpoints `gx23_s0..s4`: T-Box v2.3 (METHODOLOGY 4.2.1), stage-1 fidelity .954/.960/.956/
  .958/.958, stage-2 recipe of `GX23s*` (text-only POES, AGCA layers 25/26, sig-rank 64).
- Frozen inference config (WORKLOG 2026-09-19 06:30): router v2.3 lens, fusion λ = 1
  (0.535, 0.875, 0.077) fitted on presence_dev ∪ presence_dev_adv, claim path on existence
  questions only (4.2.2), POES off, S-CRD (0.3, 2, 1).
- `scripts/verify_results.py` output and per-comparison JSON: `reports/analysis_gx23/`.
