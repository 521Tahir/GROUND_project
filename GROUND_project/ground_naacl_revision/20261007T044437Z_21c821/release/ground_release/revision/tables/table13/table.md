**Table 13.** Paired differences, ground_gx23s (deployed v4.2.7) minus comparator; image-clustered paired bootstrap (B=10000), matched seeds; Holm over 70 comparisons; seed dispersion is reported separately in Tables 2/3 (mean ± SD over Stage-II seeds).

| Comparison | Δ (pp) | 95% CI | p (raw) | p (Holm) | n questions | n images | seeds |
|---|---|---|---|---|---|---|---|
| POPE accuracy vs qwen2_5_vl_7b | +2.38 | [+1.42, +3.33] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs qwen2_5_vl_7b | +4.18 | [+2.78, +5.74] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs qwen2_5_vl_7b | +3.71 | [+2.32, +5.19] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs qwen2_5_vl_7b | +1.91 | [+0.44, +3.42] | 0.0140 | 0.4092 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs vcd | +1.50 | [+0.66, +2.38] | 0.0002 | 0.0084 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs vcd | +3.22 | [+2.02, +4.54] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs vcd | +2.76 | [+1.42, +4.15] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs vcd | +0.52 | [-0.81, +1.85] | 0.4284 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs opera | +2.00 | [+1.11, +2.93] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs opera | +3.46 | [+2.18, +4.86] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs opera | +3.51 | [+2.14, +4.95] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs opera | +1.37 | [-0.15, +2.91] | 0.0780 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs spin | +2.42 | [+1.48, +3.41] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs spin | +4.24 | [+2.80, +5.82] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs spin | +3.83 | [+2.42, +5.37] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs spin | +1.82 | [+0.34, +3.34] | 0.0162 | 0.4536 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs mrmkg | +1.56 | [+0.67, +2.49] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs mrmkg | +2.32 | [+1.01, +3.66] | 0.0006 | 0.0234 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs mrmkg | +2.42 | [+1.19, +3.73] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs mrmkg | +1.42 | [+0.12, +2.74] | 0.0306 | 0.7956 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs kg_rag | +2.54 | [+1.40, +3.70] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs kg_rag | +1.13 | [-0.42, +2.70] | 0.1542 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs kg_rag | +4.05 | [+2.34, +5.83] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs kg_rag | +2.69 | [+0.96, +4.43] | 0.0030 | 0.1020 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs posthoc_verifier | +2.38 | [+1.45, +3.34] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs posthoc_verifier | +4.18 | [+2.76, +5.73] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs posthoc_verifier | +3.71 | [+2.31, +5.18] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs posthoc_verifier | +1.91 | [+0.43, +3.44] | 0.0080 | 0.2560 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs aod | +4.60 | [+3.52, +5.71] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs aod | +6.02 | [+4.39, +7.81] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs aod | +5.56 | [+3.95, +7.24] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs aod | +2.88 | [+1.25, +4.55] | 0.0006 | 0.0234 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs vti | +2.12 | [+1.20, +3.06] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs vti | +3.84 | [+2.44, +5.39] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs vti | +3.07 | [+1.75, +4.45] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs vti | +1.71 | [+0.18, +3.26] | 0.0282 | 0.7614 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs ground_gx23 | +0.84 | [+0.18, +1.54] | 0.0132 | 0.4092 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs ground_gx23 | +1.72 | [+0.75, +2.85] | 0.0004 | 0.0160 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs ground_gx23 | +1.32 | [+0.41, +2.25] | 0.0044 | 0.1452 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs ground_gx23 | +0.54 | [-0.52, +1.62] | 0.3154 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs ground_gx23s_nofusion | +2.37 | [+1.28, +3.45] | 0.0002 | 0.0084 | 3000 | 499 | [0, 1, 2] |
| POPE f1_random vs ground_gx23s_nofusion | +4.37 | [+2.80, +6.02] | 0.0000 | 0.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_popular vs ground_gx23s_nofusion | +3.72 | [+1.94, +5.61] | 0.0000 | 0.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_adversarial vs ground_gx23s_nofusion | +1.95 | [+0.05, +3.89] | 0.0460 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE accuracy vs ground_gx23s_notbox | +0.14 | [-0.26, +0.56] | 0.5044 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs ground_gx23s_notbox | +0.43 | [-0.07, +1.18] | 0.2080 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs ground_gx23s_notbox | +0.13 | [-0.42, +0.67] | 0.6216 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs ground_gx23s_notbox | +0.07 | [-0.50, +0.62] | 0.8074 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs ground_e35_writeback_v427 | +0.00 | [-0.66, +0.68] | 1.0000 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_random vs ground_e35_writeback_v427 | +0.02 | [-1.10, +1.11] | 0.9782 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_popular vs ground_e35_writeback_v427 | +0.62 | [-0.29, +1.55] | 0.1866 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_adversarial vs ground_e35_writeback_v427 | -0.35 | [-1.39, +0.70] | 0.5200 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE accuracy vs ground_gx23_notbox | +0.80 | [+0.16, +1.47] | 0.0132 | 0.4092 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_random vs ground_gx23_notbox | +1.70 | [+0.73, +2.81] | 0.0000 | 0.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_popular vs ground_gx23_notbox | +1.46 | [+0.56, +2.43] | 0.0008 | 0.0280 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE f1_adversarial vs ground_gx23_notbox | +0.30 | [-0.73, +1.40] | 0.5796 | 1.0000 | 5000 | 500 | [0, 1, 2, 3, 4] |
| POPE accuracy vs ground_e35_lora_only | +1.97 | [+0.89, +3.08] | 0.0006 | 0.0234 | 3000 | 499 | [0, 1, 2] |
| POPE f1_random vs ground_e35_lora_only | +3.17 | [+1.76, +4.70] | 0.0000 | 0.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_popular vs ground_e35_lora_only | +1.51 | [-0.10, +3.17] | 0.0678 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_adversarial vs ground_e35_lora_only | +3.33 | [+1.40, +5.34] | 0.0006 | 0.0234 | 3000 | 499 | [0, 1, 2] |
| POPE accuracy vs ground_e35_writeback | +0.50 | [-0.23, +1.25] | 0.2162 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_random vs ground_e35_writeback | +0.93 | [-0.26, +2.17] | 0.1268 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_popular vs ground_e35_writeback | +1.13 | [-0.03, +2.33] | 0.0594 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| POPE f1_adversarial vs ground_e35_writeback | +0.05 | [-1.00, +1.15] | 0.9244 | 1.0000 | 3000 | 499 | [0, 1, 2] |
| gqa vs qwen2_5_vl_7b | -0.14 | [-0.34, +0.06] | 0.1890 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |
| scienceqa vs qwen2_5_vl_7b | +0.08 | [-0.02, +0.20] | 0.2082 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |
| mmmu vs qwen2_5_vl_7b | +0.33 | [+0.00, +0.68] | 0.0644 | 1.0000 | 4235 |  | [0, 1, 2, 3, 4] |
| aokvqa vs qwen2_5_vl_7b | -0.06 | [-0.14, +0.00] | 0.0942 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |
| okvqa vs qwen2_5_vl_7b | -0.09 | [-0.31, +0.12] | 0.3774 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |
| muslr vs qwen2_5_vl_7b | -0.06 | [-0.28, +0.14] | 0.6262 | 1.0000 | 5000 |  | [0, 1, 2, 3, 4] |