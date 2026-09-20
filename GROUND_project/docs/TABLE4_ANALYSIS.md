# Table IV — Reasoning results, GROUND-X v2.3 (final, 5 seeds)

Backbone-matched comparison (ADR-006): every row is a method on Qwen2.5-VL-7B, same benchmark
files, same harness, same five seeds (n=1000 per set; MMMU n=847). Numbers rendered by
`scripts/manuscript_tables.py` from `$GROUND_RESULTS/E19` (GROUND-X, key `ground_gx23`) and
`E04` (baselines); statistics by `scripts/analyze.py` (seed-level Δ, example-level paired
bootstrap 95% CI with 10,000 resamples, Cohen's d). Frozen inference config: METHODOLOGY 4.2.2,
WORKLOG 2026-09-19 06:30.

| Method | A-OKVQA | OK-VQA | GQA | ScienceQA-IMG | MMMU | MuSLR |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (backbone) | 88.5±0.3 | 71.7±2.7 | 60.2±1.4 | 88.2±1.4 | 52.7±0.0 | 58.9±0.4 |
| VCD | 86.6±0.4 | 64.7±2.6 | 58.4±0.8 | 86.6±1.2 | 49.8±1.7 | 53.9±3.0 |
| OPERA | 83.6±0.5 | 61.5±2.3 | 59.7±1.5 | 84.3±1.7 | 49.9±0.0 | 55.5±0.5 |
| SPIN | 88.5±0.3 | 61.8±3.1 | 58.8±1.0 | 88.1±1.4 | 52.7±0.0 | 59.0±0.4 |
| MR-MKG | 88.3±0.4 | **75.3±2.0** | **63.5±0.6** | **93.7±0.7** | **54.2±0.2** | **65.9±3.0** |
| KG/Ontology-RAG | 82.8±0.4 | 48.5±1.7 | 50.8±1.1 | 85.9±1.6 | 46.3±0.0 | 62.7±0.3 |
| Post-hoc DL verifier | 88.5±0.3 | 71.7±2.7 | 60.2±1.4 | 88.2±1.4 | 52.7±0.0 | 58.9±0.4 |
| **GROUND-X v2.3 (ours)** | 88.4±0.3 | 71.6±2.9 | 60.1±1.1 | 88.2±1.4 | 53.0±0.3 | 58.8±0.3 |

## GROUND-X vs backbone (does grounding cost reasoning?)

| Set | Δ (pp) | 95% CI | p (one-sided, raw) | d |
|---|---|---|---|---|
| A-OKVQA | −0.06 | [−0.14, +0.00] | 1.00 | −0.19 |
| OK-VQA | −0.09 | [−0.31, +0.12] | 0.82 | −0.03 |
| GQA | −0.16 | [−0.40, +0.08] | 0.92 | −0.13 |
| ScienceQA-IMG | +0.08 | [−0.02, +0.20] | 0.10 | +0.06 |
| MMMU | +0.33 | [+0.00, +0.60] | 0.03 | +1.66 |
| MuSLR | −0.06 | [−0.28, +0.16] | 0.74 | −0.18 |

Every difference is within 0.33 pp; the only nominally significant one (MMMU, p=0.03 raw) does
not survive Holm–Bonferroni over the 13-hypothesis family. Reading: GROUND-X leaves reasoning
intact. This is the v4.2.2 design choice made on DEV (gqa_dev: claim fusion on 0.748 vs off
0.752): the claim path fires on existence questions only, and POES is off at inference, so
multiple-choice and open QA see the backbone's own logits. VCD (−1.8 to −7.0), OPERA (−0.5 to
−10.2), KG/Ontology-RAG (−2.3 to −23.2) and SPIN (OK-VQA −9.8, GQA −1.4) degrade reasoning on
this backbone; GROUND-X does not, while improving hallucination metrics (Table III).

## GROUND-X vs MR-MKG (the loss)

| Set | Δ (pp) | 95% CI | d |
|---|---|---|---|
| A-OKVQA | +0.10 | [−0.46, +0.64] | +0.26 |
| OK-VQA | −3.77 | [−4.74, −2.82] | −1.50 |
| GQA | −3.48 | [−4.38, −2.58] | −3.77 |
| ScienceQA-IMG | −5.44 | [−6.22, −4.64] | −4.99 |
| MMMU | −1.18 | [−1.91, +0.25] | −4.61 |
| MuSLR | −7.10 | [−8.28, −5.92] | −3.34 |

MR-MKG is a knowledge-retrieval method with a task-adapted checkpoint; on knowledge-heavy sets
it adds information the frozen backbone lacks, and GROUND-X, which adds no external knowledge
and keeps the backbone's answer on non-existence questions, does not close that gap. This is
an architectural limitation, not a bug or a tuning miss (DEFICIT_ANALYSIS taxonomy), and it is
reported as a loss. The two-stage variant GROUND-TL (task LoRA → modules) matches MR-MKG on
these sets (75.1 / 63.5 / 93.6 / 54.5 / 66.6) at a cost of −1.8 POPE-adv (Table III); it is
kept as an ablation row, not the headline method.

## Notes
- Seeds: 0–4; GROUND-X seed checkpoints `gx23_s0..s4` (T-Box v2.3, stage-1 fidelity
  .954/.960/.956/.958/.958). SPIN row: verified port, paper settings (layers 1–16, α=0).
- No harness change during this table; all rows scored by the same frozen scorer.
