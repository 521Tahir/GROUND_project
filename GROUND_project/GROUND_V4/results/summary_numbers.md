## Confirmatory hypotheses (Holm-adjusted, alpha = 0.05)

- **H1** GROUND-V4 vs strongest reasoning-only row selected on CAL-CONF (`reason_sc_qwen3_32b_corrected`): Δacc = 3.1 pts [1.8, 5.0], p_holm = 0.0003 → supported.
- **H2** certified answers: 2379 certified, 96 wrong; conditional error 4.04% vs mean bound 23.2%, p_holm = 7.9e-150 → supported; joint P(certified ∧ wrong) = 2.67% vs 22.2% (bound conservative).
- **H3** CEGTR vs B2-CoT (exact-formula counts, 72 definitions): qwen25_32b: CEGTR 54 vs B2-CoT 44 (discordant 12/2); qwen3_32b: CEGTR 58 vs B2-CoT 49 (discordant 10/1), p_holm = 0.013 → supported. TOST vs exact compiler: qwen25_32b_cegtr Δ -4.3 [-7.7, -1.4] equivalent=False; qwen3_32b_cegtr Δ -5.9 [-10.2, -2.1] equivalent=False.
- **H4** ρ̂ vs ρ = 1 macro-recall Δ = -0.4 [-0.9, -0.1], p_holm = 1 → **not supported (opposite direction)**.
- **H5** (descriptive) panel vs formal gold, κ on determinate items: internvl8 0.46, llama11 0.37, qwen32 0.67.

## GROUND-V4 by benchmark (TEST) vs best other method by accuracy

| Benchmark | GROUND-V4 acc [95% CI] | best other method | its acc | GROUND − it [95% CI] |
|---|---|---|---|---|
| partialmix_h | 95.4 [94.6, 96.2] | reason_sc_qwen3_32b_corrected | 92.3 | 3.1 [1.7, 4.9] |
| partialmix_w | 24.6 [22.0, 27.2] | conformal_selective (post-hoc baseline) | 80.0 | n/a |
| partialmix_lvis | 93.3 [92.1, 94.5] | vl32b_B1 | 29.9 | 63.4 [57.2, 69.7] |
| bool_v4 | 88.6 [87.4, 89.8] | noisy_or (post-hoc baseline) | 92.9 | n/a |
| count_v4 | 91.9 [91.0, 92.9] | incontext_qwen3vl8b_B1 | 61.1 | 30.8 [18.7, 45.0] |
| attr_v4 | 65.0 [61.4, 68.5] | vl32b_B1f | 50.5 | 14.5 [-0.2, 29.8] |

Bool-V4 GROUND-V4 (descriptive): macro-recall 88.6, coverage 100.0, unjustified NO 7.0.

## Cost (exclusive GPU, 100 TEST images, mean seconds per image)

| Workload | GROUND-V4 | GROUND-V4 w/o detectors | in-context B1 (cached) |
|---|---|---|---|
| W1 | 5.78 | 1.15 | 0.28 |
| W2 | 9.49 | 4.91 | 0.66 |
| W3 | 11.98 | 8.13 | 1.44 |
| W4 | 9.43 | 4.97 | 4.85 |

## PartialMix-W (world gold, 80% UNKNOWN): primary metric is macro-averaged three-state recall (accuracy is secondary)

| Method | macro-recall | acc | coverage |
|---|---|---|---|
| WMC (matched coverage) | 62.3 | 24.8 | 93.2 |
| GROUND-V4 (rho = 1) | 62.2 | 25.5 | 92.2 |
| GROUND-V4 (rho-hat) | 61.8 | 24.6 | 93.2 |
| noisy_or (post-hoc) | 61.8 | 23.2 | 95.1 |
| incontext_qwen7b_B1[three-way] | 51.8 | 46.7 | 59.4 |
| incontext_qwen7b_B1_conf_abstain (post-hoc) | 50.8 | 19.2 | 93.2 |
| incontext_qwen3vl8b_B1f[three-way] | 49.7 | 51.1 | 52.5 |
| incontext_qwen7b_B0[three-way] | 48.3 | 17.2 | 95.2 |
| vl32b_B1 | 47.5 | 13.6 | 98.8 |
| incontext_qwen7b_B1f[three-way] | 45.8 | 32.6 | 75.1 |
| incontext_qwen3vl8b_B0[three-way] | 45.6 | 13.4 | 99.9 |
| incontext_qwen7b_B1 | 45.0 | 11.9 | 100.0 |
| incontext_qwen3vl8b_B1[three-way] | 44.4 | 16.9 | 94.1 |
| incontext_qwen3vl8b_B1_conf_abstain (post-hoc) | 44.1 | 18.0 | 93.2 |
| top_k (post-hoc) | 42.6 | 11.8 | 100.0 |
| vl32b_B1f | 42.5 | 11.7 | 98.7 |
| incontext_qwen7b_B1f | 41.9 | 10.8 | 100.0 |
| threeway_head (post-hoc) | 37.7 | 79.7 | 2.6 |
| incontext_qwen3vl8b_B1f | 33.9 | 7.8 | 100.0 |
| incontext_qwen7b_B0 | 33.9 | 7.8 | 100.0 |
| incontext_qwen3vl8b_B0 | 33.7 | 7.7 | 100.0 |
| incontext_qwen3vl8b_B1 | 33.3 | 7.6 | 100.0 |
| conformal_selective (post-hoc) | 33.3 | 80.0 | 0.0 |
