# Evidence map — reviewed PDF cells vs results JSON

Generated 2026-10-08T07:19:17Z; lookup = scripts/manuscript_tables.cells over $GROUND_RESULTS.

| Table | VERIFIED | IDENTITY_MIX | STALE | UNVERIFIED | other |
|---|---|---|---|---|---|
| T10 | 8 | 3 | 5 | 0 | 0 |
| T12 | 18 | 0 | 4 | 0 | 0 |
| T13 | 5 | 2 | 1 | 0 | 0 |
| T2 | 57 | 2 | 25 | 0 | 0 |
| T3 | 32 | 3 | 13 | 0 | 1 |
| T5 | 30 | 3 | 3 | 0 | 0 |
| T8 | 35 | 3 | 14 | 0 | 0 |
| T9 | 7 | 1 | 1 | 0 | 0 |

## Non-verified cells

| Table | Row | Column | Paper | Deployed/row key | Current | n | Status | Note |
|---|---|---|---|---|---|---|---|---|
| T2 | LLaVA-1.5-7B | POPE-R | 85.7 | llava_1_5_7b | 86.13±2.62 | 5 | STALE | llava_1_5_7b=86.13±2.62(n=5) |
| T2 | LLaVA-NeXT-7B | POPE-R | 86.2 | llava_next_7b | 88.21±1.89 | 5 | STALE | llava_next_7b=88.21±1.89(n=5) |
| T2 | InternVL2.5-8B | POPE-R | 87.6 | internvl2_5_8b | 93.63±1.30 | 5 | STALE | internvl2_5_8b=93.63±1.30(n=5) |
| T2 | InternVL2.5-8B | POPE-P | 86.1 | internvl2_5_8b | 90.08±0.73 | 5 | STALE | internvl2_5_8b=90.08±0.73(n=5) |
| T2 | InternVL2.5-8B | POPE-A | 86.9 | internvl2_5_8b | 87.20±2.00 | 5 | STALE | internvl2_5_8b=87.20±2.00(n=5) |
| T2 | mPLUG-Owl3-7B | CHAIRs | 34.1 | mplug_owl3_7b | 24.12±1.32 | 5 | STALE | mplug_owl3_7b=24.12±1.32(n=5) |
| T2 | mPLUG-Owl3-7B | CHAIRi | 16.9 | mplug_owl3_7b | 12.92±0.57 | 5 | STALE | mplug_owl3_7b=12.92±0.57(n=5) |
| T2 | mPLUG-Owl3-7B | AMBER | 87.0 | mplug_owl3_7b | 89.96±0.40 | 5 | STALE | mplug_owl3_7b=89.96±0.40(n=5) |
| T2 | VCD | POPE-A | 87.1 | vcd | 87.62±2.69 | 5 | STALE | vcd=87.62±2.69(n=5) |
| T2 | OPERA | CHAIRs | 25.6 | opera | 17.60±1.63 | 5 | STALE | opera=17.60±1.63(n=5) |
| T2 | OPERA | CHAIRi | 13.3 | opera | 12.31±1.03 | 5 | STALE | opera=12.31±1.03(n=5) |
| T2 | SPIN | POPE-R | 69.7 | spin | 86.91±1.54 | 5 | STALE | spin=86.91±1.54(n=5) |
| T2 | SPIN | POPE-P | 67.6 | spin | 85.66±1.51 | 5 | STALE | spin=85.66±1.51(n=5) |
| T2 | SPIN | POPE-A | 65.9 | spin | 86.40±2.73 | 5 | STALE | spin=86.40±2.73(n=5) |
| T2 | SPIN | CHAIRs | 51.0 | spin | 23.64±1.66 | 5 | STALE | spin=23.64±1.66(n=5) |
| T2 | SPIN | CHAIRi | 47.7 | spin | 14.74±0.34 | 5 | STALE | spin=14.74±0.34(n=5) |
| T2 | SPIN | AMBER | 50.7 | spin | 86.70±0.57 | 5 | STALE | spin=86.70±0.57(n=5) |
| T2 | SPIN | MMHal | 1.5 | spin | 3.16±0.00 | 5 | STALE | spin=3.16±0.00(n=5) |
| T2 | MR-MKG | POPE-R | 87.6 | mrmkg | 88.84±0.77 | 5 | STALE | mrmkg=88.84±0.77(n=5) |
| T2 | MR-MKG | POPE-P | 86.1 | mrmkg | 87.08±1.28 | 5 | STALE | mrmkg=87.08±1.28(n=5) |
| T2 | MR-MKG | AMBER | 87.9 | mrmkg | 88.22±0.29 | 5 | STALE | mrmkg=88.22±0.29(n=5) |
| T2 | KG/Ontology-RAG | POPE-R | 87.2 | kg_rag | 89.98±1.98 | 5 | STALE | kg_rag=89.98±1.98(n=5) |
| T2 | ASD/AOD | MMHal | 3.5 | aod | 4.06±0.00 | 5 | STALE | aod=4.06±0.00(n=5) |
| T2 | GROUND | CHAIRs | 24.4 | ground_gx23c8 | 32.76±1.71 | 5 | STALE | ground_gx23c8=32.76±1.71(n=5); ground_gx23c=33.72±2.03(n=5); ground_gx23=32.36±2.62(n=5); ground_no_lora=34.36±2.75(n=5); ground_lar2=33.88±1.97(n=5); ground=36.12±2.86(n=5) |
| T2 | GROUND | CHAIRi | 12.9 | ground_gx23c8 | 17.84±0.92 | 5 | STALE | ground_gx23c8=17.84±0.92(n=5); ground_gx23c=16.64±0.85(n=5); ground_gx23=16.57±1.10(n=5); ground_no_lora=16.89±0.98(n=5); ground_lar2=16.92±0.75(n=5); ground=18.13±1.78(n=5) |
| T2 | GROUND | AMBER | 88.3 | ground_gx23s | 87.12±0.65 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 87.12±0.65(n=5) |
| T2 | GROUND | MMHal | 4.1 | ground_gx23c8 | 3.90±0.06 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23c8 = 3.90±0.06(n=5) |
| T3 | LLaVA-1.5-7B | MuSLR | 58.4 | llava_1_5_7b | 59.40±0.26 | 5 | STALE | llava_1_5_7b=59.40±0.26(n=5) |
| T3 | LLaVA-NeXT-7B | GQA | 61.0 | llava_next_7b | 63.34±0.86 | 5 | STALE | llava_next_7b=63.34±0.86(n=5) |
| T3 | Qwen2.5-VL-7B | A-OKVQA | 86.5 | qwen2_5_vl_7b | 88.50±0.28 | 5 | STALE | qwen2_5_vl_7b=88.50±0.28(n=5) |
| T3 | Qwen2.5-VL-7B | OK-VQA | 69.5 | qwen2_5_vl_7b | 71.65±2.69 | 5 | STALE | qwen2_5_vl_7b=71.65±2.69(n=5) |
| T3 | Qwen2.5-VL-7B | ScienceQA-IMG | 87.1 | qwen2_5_vl_7b | 88.16±1.42 | 5 | STALE | qwen2_5_vl_7b=88.16±1.42(n=5) |
| T3 | Qwen2.5-VL-7B | MuSLR | 58.6 | qwen2_5_vl_7b | 58.88±0.40 | 5 | STALE | qwen2_5_vl_7b=58.88±0.40(n=5) |
| T3 | SPIN | A-OKVQA | 81.1 | spin | 88.52±0.31 | 5 | STALE | spin=88.52±0.31(n=5) |
| T3 | SPIN | OK-VQA | 59.4 | spin | 61.81±3.10 | 5 | STALE | spin=61.81±3.10(n=5) |
| T3 | SPIN | GQA | 32.0 | spin | 58.84±1.02 | 5 | STALE | spin=58.84±1.02(n=5) |
| T3 | SPIN | ScienceQA-IMG | 77.8 | spin | 88.14±1.37 | 5 | STALE | spin=88.14±1.37(n=5) |
| T3 | SPIN | MMMU | 38.7 | spin | 52.66±0.00 | 5 | STALE | spin=52.66±0.00(n=5) |
| T3 | SPIN | MuSLR | 53.0 | spin | 59.02±0.38 | 5 | STALE | spin=59.02±0.38(n=5) |
| T3 | KG/Ontology-RAG | MuSLR | 58.7 | kg_rag | 62.72±0.29 | 5 | STALE | kg_rag=62.72±0.29(n=5) |
| T3 | GROUND | GQA | 61.4 | ground_gx23s | 60.08±1.13 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 60.08±1.13(n=5) |
| T3 | GROUND | ScienceQA-IMG | 88.6 | ground_gx23s | 88.24±1.37 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 88.24±1.37(n=5) |
| T3 | GROUND | MuSLR | 59.0 | ground_gx23s | 58.82±0.28 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 58.82±0.28(n=5) |
| T3 | MR-MKG | all | None | mrmkg | aokvqa=88.3; okvqa=75.3; gqa=63.5; scienceqa=93.7; mmmu=54.2; muslr=65.9 | 5 | OMITTED_ROW | MR-MKG has 5-seed runs on every reasoning benchmark but is absent from Table 3 while present in Table 2 |
| T5 | OPERA | OVC strict | 0.9 | opera | 0.53±0.03 | 5 | STALE | opera=0.53±0.03(n=5) |
| T5 | OPERA | OVC legacy | 1.2 | opera | 1.01±0.09 | 5 | STALE | opera=1.01±0.09(n=5) |
| T5 | SPIN | OVC legacy | 1.3 | spin | 1.14±0.10 | 5 | STALE | spin=1.14±0.10(n=5) |
| T5 | GROUND | OCR-in strict | 68.4 | ground_gx23c8 | 70.16±2.22 | 5 | IDENTITY_MIX | paper value is ground_gx23; deployed ground_gx23c8 = 70.16±2.22(n=5) |
| T5 | GROUND | OCR-in legacy | 43.7 | ground_gx23c8 | 46.44±2.09 | 5 | IDENTITY_MIX | paper value is ground_gx23; deployed ground_gx23c8 = 46.44±2.09(n=5) |
| T5 | GROUND | OVC legacy | 1.1 | ground_gx23c8 | 0.96±0.03 | 5 | IDENTITY_MIX | paper value is ground_gx23; deployed ground_gx23c8 = 0.96±0.03(n=5) |
| T8 | GROUND | POPE acc | 89.1 | ground_gx23s | 89.96±0.69 | 5 | IDENTITY_MIX | paper value is ground_gx23; deployed ground_gx23s = 89.96±0.69(n=5) |
| T8 | GROUND | AMBER F1 | 88.3 | ground_gx23s | 87.12±0.65 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 87.12±0.65(n=5) |
| T8 | GROUND | CHAIRs | 24.4 | ground_gx23c8 | 32.76±1.71 | 5 | STALE | ground_gx23c8=32.76±1.71(n=5); ground_gx23c=33.72±2.03(n=5); ground_gx23=32.36±2.62(n=5); ground_no_lora=34.36±2.75(n=5); ground_lar2=33.88±1.97(n=5); ground=36.12±2.86(n=5) |
| T8 | GROUND | GQA | 61.4 | ground_gx23s | 60.08±1.13 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 60.08±1.13(n=5) |
| T8 | POES steering on | POPE acc | 89.1 | ground_gx23_poeson | 89.27±0.68 | 3 | STALE | ground_gx23_poeson=89.27±0.68(n=3) |
| T8 | POES steering on | POPE-adv F1 | 87.0 | ground_gx23_poeson | 88.00±2.25 | 3 | STALE | ground_gx23_poeson=88.00±2.25(n=3) |
| T8 | AGCA off | POPE acc | 88.1 | ground_gx23_agcaoff | 89.10±0.66 | 3 | STALE | ground_gx23_agcaoff=89.10±0.66(n=3) |
| T8 | AGCA off | POPE-adv F1 | 86.0 | ground_gx23_agcaoff | 86.98±2.74 | 3 | STALE | ground_gx23_agcaoff=86.98±2.74(n=3) |
| T8 | random geometry | POPE acc | 88.8 | ground_gx23_random | 89.12±0.55 | 5 | STALE | ground_gx23_random=89.12±0.55(n=5) |
| T8 | random geometry | POPE-adv F1 | 87.1 | ground_gx23_random | 87.70±2.28 | 5 | STALE | ground_gx23_random=87.70±2.28(n=5) |
| T8 | random geometry | MMMU | 52.9 | ground_gx23_random | 52.99±0.28 | 5 | STALE | ground_gx23_random=52.99±0.28(n=5) |
| T8 | no T-Box reasoning | POPE-adv F1 | 87.0 | ground_gx23_notbox | 87.96±2.15 | 5 | STALE | ground_gx23_notbox=87.96±2.15(n=5) |
| T8 | no T-Box reasoning | MMMU | 52.6 | ground_gx23_notbox | 52.99±0.28 | 5 | STALE | ground_gx23_notbox=52.99±0.28(n=5) |
| T8 | LoRA-only | GQA | 59.8 | ground_e35_lora_only | 63.83±1.12 | 3 | STALE | ground_e35_lora_only=63.83±1.12(n=3) |
| T8 | LoRA-only | MMMU | 52.4 | ground_e35_lora_only | 53.92±0.41 | 3 | STALE | ground_e35_lora_only=53.92±0.41(n=3) |
| T8 | generic write-back | POPE acc | 88.4 | ground_e35_writeback | 89.40±1.20 | 3 | STALE | ground_e35_writeback=89.40±1.20(n=3) |
| T8 | generic write-back | POPE-adv F1 | 87.1 | ground_e35_writeback | 87.64±3.54 | 3 | STALE | ground_e35_writeback=87.64±3.54(n=3) |
| T9 | learned, deployed | GQA | 61.4 | ground_gx23s | 60.08±1.13 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 60.08±1.13(n=5) |
| T9 | learned, deployed | CHAIRs | 24.4 | ground_gx23c8 | 32.76±1.71 | 5 | STALE | ground_gx23c8=32.76±1.71(n=5); ground_gx23c=33.72±2.03(n=5); ground_gx23=32.36±2.62(n=5); ground_no_lora=34.36±2.75(n=5); ground_lar2=33.88±1.97(n=5); ground=36.12±2.86(n=5) |
| T10 | full, seed 0 | GQA | 60.2 | ground_gx23 | 58.20±0.00 | 1 | STALE | ground_gx23=58.20±0.00(n=1) |
| T10 | full, 5-seed | GQA | 61.4 | ground_gx23s | 60.08±1.13 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 60.08±1.13(n=5) |
| T10 | full, 5-seed | MuSLR | 59.0 | ground_gx23s | 58.82±0.28 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 58.82±0.28(n=5) |
| T10 | full, 5-seed | OCR-held | 99.1 | ground_gx23c8 | 98.88±0.92 | 5 | IDENTITY_MIX | paper value is ground_gx23; deployed ground_gx23c8 = 98.88±0.92(n=5) |
| T10 | single space, no cones | POPE-adv F1 | 84.6 | ground_e08v23_single_space | 85.62±0.00 | 1 | STALE | ground_e08v23_single_space=85.62±0.00(n=1) |
| T10 | single space, no cones | MuSLR | 57.2 | ground_e08v23_single_space | 59.20±0.00 | 1 | STALE | ground_e08v23_single_space=59.20±0.00(n=1) |
| T10 | fixed curvature | POPE-adv F1 | 84.9 | ground_e08v23_fixed_curvature | 85.91±0.00 | 1 | STALE | ground_e08v23_fixed_curvature=85.91±0.00(n=1) |
| T10 | fixed curvature | MuSLR | 58.2 | ground_e08v23_fixed_curvature | 59.20±0.00 | 1 | STALE | ground_e08v23_fixed_curvature=59.20±0.00(n=1) |
| T12 | k=1 | GQA-dev | 76.1 | ground_gx23_k1 | 76.27±1.17 | 3 | STALE | ground_gx23_k1=76.27±1.17(n=3) |
| T12 | beta0=4.0 | OCR-in dev | 68.4 | ground_gx23_b04.0_dev | 40.83±0.76 | 3 | STALE | ground_gx23_b04.0_dev=40.83±0.76(n=3) |
| T12 | beta0=4.0 | OVC dev | 0.4 | ground_gx23_b04.0_dev | 1.06±0.03 | 3 | STALE | ground_gx23_b04.0_dev=1.06±0.03(n=3) |
| T12 | beta0=4.0 | CHAIRs dev | 24.4 | ground_gx23_b04.0_dev | 33.33±2.84 | 3 | STALE | ground_gx23_b04.0_dev=33.33±2.84(n=3) |
| T13 | GROUND | GQA | 61.4 | ground_gx23s | 60.08±1.13 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 60.08±1.13(n=5) |
| T13 | GROUND | ScienceQA-IMG | 88.6 | ground_gx23s | 88.24±1.37 | 5 | IDENTITY_MIX | paper value is ground_no_lora; deployed ground_gx23s = 88.24±1.37(n=5) |
| T13 | Qwen2.5-VL-7B | ScienceQA-IMG | 87.1 | qwen2_5_vl_7b | 88.16±1.42 | 5 | STALE | qwen2_5_vl_7b=88.16±1.42(n=5) |