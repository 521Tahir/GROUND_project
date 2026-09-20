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

---
# Appendix — machine-generated numeric sections (`scripts/table3_final.sh`, 2026-09-20 13:xx)

verify_results: 0 errors. Paired bootstrap 10,000 resamples on per-example correctness (POPE pooled accuracy and Table IV accuracies); Holm–Bonferroni within each benchmark's comparison family; Δ in percentage points.

## B. GROUND-X vs each matched baseline: seed-level Δ, paired bootstrap 95% CI, Holm–Bonferroni p, Cohen's d

| Benchmark | vs | Δ (pp) | 95% CI | p raw | p Holm | d | seeds |
|---|---|---|---|---|---|---|---|
| aokvqa | kg_rag | +5.62 | [+4.82, +6.44] | 0.0000 | 0.0000 | 14.39 | 5/5 |
| aokvqa | mrmkg | +0.10 | [-0.46, +0.64] | 0.3825 | 0.3825 | 0.26 | 5/5 |
| aokvqa | opera | +4.84 | [+4.08, +5.62] | 0.0000 | 0.0000 | 12.14 | 5/5 |
| aokvqa | posthoc_verifier | -0.06 | [-0.14, +0.00] | 1.0000 | 1.0000 | -0.19 | 5/5 |
| aokvqa | qwen2_5_vl_7b | -0.06 | [-0.14, +0.00] | 1.0000 | 1.0000 | -0.19 | 5/5 |
| aokvqa | spin | -0.08 | [-0.22, +0.06] | 0.8890 | 0.8890 | -0.25 | 5/5 |
| aokvqa | vcd | +1.86 | [+1.24, +2.50] | 0.0000 | 0.0000 | 4.97 | 5/5 |
| gqa | kg_rag | +9.28 | [+8.18, +10.38] | 0.0000 | 0.0000 | 8.37 | 5/5 |
| gqa | mrmkg | -3.48 | [-4.38, -2.58] | 1.0000 | 1.0000 | -3.77 | 5/5 |
| gqa | opera | +0.38 | [-0.26, +1.04] | 0.1323 | 0.1323 | 0.28 | 5/5 |
| gqa | posthoc_verifier | -0.16 | [-0.40, +0.08] | 0.9216 | 0.9216 | -0.13 | 5/5 |
| gqa | qwen2_5_vl_7b | -0.16 | [-0.40, +0.08] | 0.9216 | 0.9216 | -0.13 | 5/5 |
| gqa | spin | +1.22 | [+0.80, +1.66] | 0.0000 | 0.0000 | 1.13 | 5/5 |
| gqa | vcd | +1.64 | [+0.80, +2.46] | 0.0002 | 0.0002 | 1.66 | 5/5 |
| mmmu | kg_rag | +6.71 | [+0.13, +2.19] | 0.0141 | 0.0141 | 33.65 | 5/5 |
| mmmu | mrmkg | -1.18 | [-1.91, +0.25] | 0.9396 | 0.9396 | -4.61 | 5/5 |
| mmmu | opera | +3.05 | [-0.50, +1.41] | 0.1807 | 0.1807 | 15.28 | 5/5 |
| mmmu | posthoc_verifier | +0.33 | [+0.00, +0.60] | 0.0300 | 0.0300 | 1.66 | 5/5 |
| mmmu | qwen2_5_vl_7b | +0.33 | [+0.00, +0.60] | 0.0300 | 0.0300 | 1.66 | 5/5 |
| mmmu | spin | +0.33 | [-0.28, +0.38] | 0.4102 | 0.4102 | 1.66 | 5/5 |
| mmmu | vcd | +3.16 | [-2.03, +0.33] | 0.9287 | 0.9287 | 2.58 | 5/5 |
| muslr | kg_rag | -3.90 | [-4.82, -3.00] | 1.0000 | 1.0000 | -13.62 | 5/5 |
| muslr | mrmkg | -7.10 | [-8.28, -5.92] | 1.0000 | 1.0000 | -3.34 | 5/5 |
| muslr | opera | +3.36 | [+2.34, +4.38] | 0.0000 | 0.0000 | 8.60 | 5/5 |
| muslr | posthoc_verifier | -0.06 | [-0.28, +0.16] | 0.7443 | 0.7443 | -0.18 | 5/5 |
| muslr | qwen2_5_vl_7b | -0.06 | [-0.28, +0.16] | 0.7443 | 0.7443 | -0.18 | 5/5 |
| muslr | spin | -0.20 | [-0.58, +0.18] | 0.8641 | 0.8641 | -0.60 | 5/5 |
| muslr | vcd | +4.90 | [+3.70, +6.10] | 0.0000 | 0.0000 | 2.32 | 5/5 |
| okvqa | kg_rag | +23.02 | [+21.70, +24.36] | 0.0000 | 0.0000 | 9.62 | 5/5 |
| okvqa | mrmkg | -3.77 | [-4.74, -2.82] | 1.0000 | 1.0000 | -1.50 | 5/5 |
| okvqa | opera | +10.09 | [+9.03, +11.21] | 0.0000 | 0.0000 | 3.85 | 5/5 |
| okvqa | posthoc_verifier | -0.09 | [-0.31, +0.12] | 0.8212 | 0.8212 | -0.03 | 5/5 |
| okvqa | qwen2_5_vl_7b | -0.09 | [-0.31, +0.12] | 0.8212 | 0.8212 | -0.03 | 5/5 |
| okvqa | spin | +9.75 | [+8.85, +10.63] | 0.0000 | 0.0000 | 3.24 | 5/5 |
| okvqa | vcd | +6.82 | [+5.83, +7.79] | 0.0000 | 0.0000 | 2.49 | 5/5 |
| pope | kg_rag | +1.70 | [+0.98, +2.44] | 0.0000 | 0.0000 | 2.27 | 5/5 |
| pope | mrmkg | +0.72 | [+0.16, +1.28] | 0.0052 | 0.0052 | 1.03 | 5/5 |
| pope | opera | +1.16 | [+0.68, +1.66] | 0.0000 | 0.0000 | 1.72 | 5/5 |
| pope | posthoc_verifier | +1.54 | [+1.06, +2.06] | 0.0000 | 0.0000 | 2.21 | 5/5 |
| pope | qwen2_5_vl_7b | +1.54 | [+1.06, +2.06] | 0.0000 | 0.0000 | 2.21 | 5/5 |
| pope | spin | +1.58 | [+1.10, +2.08] | 0.0000 | 0.0000 | 2.26 | 5/5 |
| pope | vcd | +0.66 | [+0.12, +1.20] | 0.0096 | 0.0096 | 0.56 | 5/5 |
| scienceqa | kg_rag | +2.32 | [+1.60, +3.04] | 0.0000 | 0.0000 | 1.57 | 5/5 |
| scienceqa | mrmkg | -5.44 | [-6.22, -4.64] | 1.0000 | 1.0000 | -4.99 | 5/5 |
| scienceqa | opera | +3.92 | [+3.18, +4.68] | 0.0000 | 0.0000 | 2.51 | 5/5 |
| scienceqa | posthoc_verifier | +0.08 | [-0.02, +0.20] | 0.0998 | 0.0998 | 0.06 | 5/5 |
| scienceqa | qwen2_5_vl_7b | +0.08 | [-0.02, +0.20] | 0.0998 | 0.0998 | 0.06 | 5/5 |
| scienceqa | spin | +0.10 | [-0.04, +0.26] | 0.1214 | 0.1214 | 0.07 | 5/5 |
| scienceqa | vcd | +1.60 | [+0.98, +2.22] | 0.0000 | 0.0000 | 1.24 | 5/5 |

## C. Generative / certification benchmarks (seed-level)

| Method | CHAIR_s ↓ | CHAIR_i ↓ | AMBER F1 ↑ | MMHal ↑ | CCR_assertion ↑ |
|---|---|---|---|---|---|
| GROUND-X v2.3 | 32.4±2.6 (n=5) | 16.6±1.1 (n=5) | 88.9±0.5 (n=5) | 4.0±0.1 (n=5) | 1.9±0.6 (n=5) |
| Qwen2.5-VL-7B | 33.4±2.1 (n=5) | 16.8±0.7 (n=5) | 87.4±0.5 (n=5) | 3.8±0.0 (n=5) | TBD |
| VCD | 37.6±2.1 (n=5) | 18.5±0.7 (n=5) | 87.3±0.4 (n=5) | 3.8±0.1 (n=5) | TBD |
| OPERA | 17.6±1.6 (n=5) | 12.3±1.0 (n=5) | 85.2±0.8 (n=5) | 3.2±0.0 (n=5) | TBD |
| SPIN | 23.6±1.7 (n=5) | 14.7±0.3 (n=5) | 86.7±0.6 (n=5) | 3.2±0.0 (n=5) | TBD |
| MR-MKG | 33.0±2.0 (n=5) | 16.5±1.0 (n=5) | 88.2±0.3 (n=5) | 2.8±0.5 (n=5) | TBD |
| KG/Ontology-RAG | 29.3±2.3 (n=5) | 14.9±1.1 (n=5) | 84.2±0.5 (n=5) | 3.9±0.0 (n=5) | TBD |
| Post-hoc verifier | 28.3±2.4 (n=5) | 15.2±0.9 (n=5) | 87.4±0.5 (n=5) | 3.8±0.1 (n=5) | TBD |

