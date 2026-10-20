# GROUND V5 — generated summary numbers

Every value below is read from `GROUND_V5/results/*.json` by `v5_summary.py`.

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
