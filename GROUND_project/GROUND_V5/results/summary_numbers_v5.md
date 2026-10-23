# GROUND V5 — generated summary numbers

Every value below is read from `GROUND_V5/results/*.json` by `v5_summary.py`.

## Confirmatory (V5 fresh split, single run)

| Hypothesis | raw p | Holm p | holds |
|---|---|---|---|
| HV5-2a: V5 non-inferior to WMC (1pt) | 0.0001 | 0.001 | yes |
| HV5-2b: V5 non-inferior to crisp (1pt) | 0.0016 | 0.0032 | yes |
| HV5-1a: V5 > (b) | 0.0001 | 0.001 | yes |
| HV5-1b: V5 > (c) | 0.0001 | 0.001 | yes |
| HV5-1c: V5 > (d) | 0.0001 | 0.001 | yes |
| HV5-3b: V5 non-inferior to WMC (1pt) | 0.0001 | 0.001 | yes |
| HV5-3a: V5 > B1-c | 0.0001 | 0.001 | yes |
| HV5-4: exact determinate > Kleene determinate on T11-T12 (>1% differ) | 1 | 1 | no |
| HV5-5a: eig_det < eig queries | 0.0001 | 0.001 | yes |
| HV5-5b: eig_det < proof queries | 0.0001 | 0.001 | yes |

| Benchmark | deployed member | GROUND-V5 | best baseline | best own variant (Δ CI vs V5) |
|---|---|---|---|---|
| PartialMix-V5 | hybrid_product | 97.75 | B1-c, NO read as UNKNOWN if concept partial 79.92 | hybrid_frank:3 97.79 [-0.25, +0.00] |
| Bool-V5 | frank:10 | 94.38 | B2-32B-CoT (independently tuned) 87.75 | frank:0.1 94.66 [-1.14, +0.60] |

PartialMix-V5 GROUND-V5: YES recall 96.9, NO recall 98.2, UNKNOWN recall 98.1, unjustified NO 0.54%, certified 64.5% at 98.5% accuracy; UNKNOWN kinds {'definitional': 804, 'perceptual': 2}.

Exactness (T11–T12, n=824): exact determinate 805, Kleene determinate 801, differ 0.5%, accuracy on determinate: exact 89.8 vs Kleene 89.8.

Acquisition (Bool-V5): prevalence 14.23, proof 12.25, eig 11.50, eig_det 8.47; eig_det vs eig saved 3.03 [+2.86, +3.21].

## Post-hoc re-runs on the earlier benchmarks (inspected TEST splits)

| Benchmark | deployed member | GROUND-V5 | best baseline | best own variant (Δ CI vs V5) |
|---|---|---|---|---|
| PartialMix (V3) | hybrid_product | 97.23 | B1-c, NO read as UNKNOWN if concept partial 73.69 | hybrid_godel 97.54 [-0.96, +0.14] |
| Bool-V3 | frank:100 | 92.46 | B2-32B-CoT (independently tuned) 88.77 | godel 92.58 [-1.03, +0.78] |
| Retail-CLOSED | frank:100 | 95.18 | B2-32B-CoT (independently tuned) 95.18 | frank:10 95.26 [-0.47, +0.00] |
| Bool-V2 | frank:100 | 92.63 | B2-32B-CoT (independently tuned) 91.85 | twolevel 93.86 [-2.91, +0.32] |
| o1 | godel | 96.27 | B2-32B-CoT (independently tuned) 96.12 | twolevel 96.27 [+0.00, +0.00] |
| o2 | hybrid_godel | 93.53 | B2-32B-CoT (independently tuned) 93.37 | product 94.11 [-1.49, +0.30] |
| WordNet | crisp | 96.03 | B2-32B-CoT (independently tuned) 95.64 | frank:3 96.22 [-0.78, +0.28] |
| Open Images | frank:0.1 | 96.03 | B2-32B-CoT (independently tuned) 96.03 | twolevel 96.36 [-1.11, +0.22] |
| o1-misleading | godel | 96.27 | B2-32B-CoT (independently tuned) 95.81 | twolevel 96.27 [+0.00, +0.00] |
| o2-misleading | hybrid_godel | 93.53 | B2-32B-CoT (independently tuned) 93.50 | product 94.11 [-1.48, +0.31] |
| o1-Bool | twolevel | 94.73 | B2-32B-CoT (independently tuned) 93.26 | frank:0.1 94.63 [-0.32, +0.58] |

Retail open reading: GROUND-ONTO V5 (open ontology, three-state): unjustified NO 0.0%, open acc 95.2; B1-c (compiled definition in context) (forced binary): unjustified NO 49.6%, open acc 46.0; B1-c (compiled definition in context) (NO read as UNKNOWN; reference): unjustified NO 0.0%, open acc 91.6; GROUND-ONTO V5 (forced, NO read as UNKNOWN; reference): unjustified NO 0.0%, open acc 95.2

Acquisition (Bool-V3, post-hoc): prevalence 15.14, random 16.13, proof 13.00, eig 10.72, settle 10.95, eig_det 9.12, settle_det 9.92, proof_det 11.73; eig_det vs eig saved 1.59 [+1.46, +1.73].

Batching (20 images, median s): 80 leaves sequential 2.473 vs batched 0.347; 13 leaves 0.404 vs 0.066; B1-c suffix 0.032; prefill 0.178; max |margin diff| 0.375.

Leaf calibration v3 TEST: A4h AUROC 0.9920 FNR@0.5 0.225; A4 AUROC 0.9925 FNR@0.5 0.199; A5 AUROC 0.9947 FNR@0.5 0.173; MLLM AUROC 0.9883 FNR@0.5 0.176

Leaf calibration v2 TEST: A4h AUROC 0.9937 FNR@0.5 0.212; A4 AUROC 0.9941 FNR@0.5 0.195; A5 AUROC 0.9959 FNR@0.5 0.171; MLLM AUROC 0.9919 FNR@0.5 0.154

Leaf calibration hist TEST: A4h AUROC 0.9952 FNR@0.5 0.233; A4 AUROC 0.9951 FNR@0.5 0.211; A5 AUROC 0.9964 FNR@0.5 0.190; MLLM AUROC 0.9942 FNR@0.5 0.163

Leaf calibration v5 TEST: A4h AUROC 0.9933 FNR@0.5 0.218; A4 AUROC 0.9931 FNR@0.5 0.192; A5 AUROC 0.9945 FNR@0.5 0.171; MLLM AUROC 0.9897 FNR@0.5 0.161
