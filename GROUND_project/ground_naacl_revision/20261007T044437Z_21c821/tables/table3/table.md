**Table 3.** Reasoning accuracy (benchmark-specific scoring; mean ± SD, n runs). Stage-II mixture includes the TRAIN splits of A-OKVQA, OK-VQA, GQA, ScienceQA-IMG and MuSLR (supervised, same-dataset); MMMU is unseen. MR-MKG retrieves external knowledge.

| Method | A-OKVQA | OK-VQA | GQA | ScienceQA-IMG | MMMU | MuSLR |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (frozen backbone) | 88.5±0.3 (5) | 71.7±2.7 (5) | 60.2±1.4 (5) | 88.2±1.4 (5) | 52.7±0.0 (5) | 58.9±0.4 (5) |
| VCD | 86.6±0.4 (5) | 64.7±2.6 (5) | 58.4±0.8 (5) | 86.6±1.2 (5) | 49.8±1.7 (5) | 53.9±3.0 (5) |
| OPERA | 83.6±0.5 (5) | 61.5±2.3 (5) | 59.7±1.5 (5) | 84.3±1.7 (5) | 49.9±0.0 (5) | 55.5±0.5 (5) |
| SPIN | **88.5±0.3 (5)** | 61.8±3.1 (5) | 58.8±1.0 (5) | 88.1±1.4 (5) | 52.7±0.0 (5) | 59.0±0.4 (5) |
| MR-MKG | 88.3±0.4 (5) | **75.3±2.0 (5)** | **63.5±0.6 (5)** | **93.7±0.7 (5)** | **54.2±0.2 (5)** | **65.9±3.0 (5)** |
| KG/Ontology-RAG | 82.8±0.4 (5) | 48.5±1.7 (5) | 50.8±1.1 (5) | 85.9±1.6 (5) | 46.3±0.0 (5) | 62.7±0.3 (5) |
| Post-hoc DL verifier | 88.5±0.3 (5) | 71.7±2.7 (5) | 60.2±1.4 (5) | 88.2±1.4 (5) | 52.7±0.0 (5) | 58.9±0.4 (5) |
| ASD/AOD (DEV direction) | 88.1±1.8 (5) | 71.3±2.5 (5) | 59.9±1.1 (5) | 86.9±1.7 (5) | 53.1±0.0 (5) | 58.1±1.0 (5) |
| VTI (port, DEV directions) | 87.4±0.4 (5) | 64.8±2.7 (5) | 58.3±1.2 (5) | 87.5±0.8 (5) | 52.4±0.0 (5) | 58.2±0.3 (5) |
| GROUND (deployed v4.2.7, ground_gx23s) | 88.4±0.3 (5) | 71.6±2.9 (5) | 60.1±1.1 (5) | 88.2±1.4 (5) | 53.0±0.3 (5) | 58.8±0.3 (5) |
| GROUND-X v2.3 legacy runtime (ground_gx23) | 88.4±0.3 (5) | 71.6±2.9 (5) | 60.1±1.1 (5) | 88.2±1.4 (5) | 53.0±0.3 (5) | 58.8±0.3 (5) |
| GROUND-TL (task-LoRA → modules, ablation) | 87.6±0.5 (5) | 75.1±1.3 (5) | 63.5±0.8 (5) | 93.6±0.9 (5) | 54.5±0.4 (5) | 66.6±2.2 (5) |
| LLaVA-1.5-7B [other backbone, reference] | 79.8±0.5 (5) | 64.1±0.8 (5) | 59.0±0.9 (5) | 65.7±1.1 (5) | 36.1±0.0 (5) | 59.4±0.3 (5) |
| LLaVA-NeXT-7B [other backbone, reference] | 82.8±0.3 (5) | 68.0±0.6 (5) | 63.3±0.9 (5) | 72.0±1.0 (5) | 37.9±0.0 (5) | 58.1±0.4 (5) |
| InternVL2.5-8B [other backbone, reference] | 87.2±0.4 (5) | 77.1±0.7 (5) | 62.0±0.5 (5) | 98.2±0.3 (5) | 56.4±0.0 (5) | 58.8±0.2 (5) |
| mPLUG-Owl3-7B [other backbone, reference] | 88.7±0.3 (5) | 78.5±1.7 (5) | 63.6±0.7 (5) | 95.5±0.4 (5) | 50.1±0.0 (5) | 62.4±0.4 (5) |

- Supervised same-dataset evaluation (all but MMMU) is NOT zero-shot transfer.
- Bold = best mean among same-backbone rows incl. MR-MKG (which leads 5/6).