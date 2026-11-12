**Table 2.** Hallucination results (mean ± sample SD over 5 Stage-II seeds for GROUND; 5 harness seeds for deterministic baselines; n in parentheses). Block A = same backbone Qwen2.5-VL-7B, same files and harness. Bold = best mean in block A.

| Method | POPE-R F1↑ | POPE-P F1↑ | POPE-A F1↑ | CHAIR_s↓ | CHAIR_i↓ | AMBER-d F1↑ | MMHal↑ |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (frozen backbone) | 87.0±1.4 (5) | 85.8±1.5 (5) | 86.3±2.8 (5) | 33.4±2.1 (5) | 16.8±0.7 (5) | 87.4±0.5 (5) | 3.8±0.0 (5) |
| VCD | 87.9±2.3 (5) | 86.7±3.0 (5) | 87.6±2.7 (5) | 37.6±2.1 (5) | 18.5±0.7 (5) | 87.3±0.4 (5) | 3.8±0.1 (5) |
| OPERA | 87.7±1.4 (5) | 86.0±1.7 (5) | 86.9±2.4 (5) | **17.6±1.6 (5)** | **12.3±1.0 (5)** | 85.2±0.8 (5) | 3.2±0.0 (5) |
| SPIN | 86.9±1.5 (5) | 85.7±1.5 (5) | 86.4±2.7 (5) | 23.6±1.7 (5) | 14.7±0.3 (5) | 86.7±0.6 (5) | 3.2±0.0 (5) |
| MR-MKG | 88.8±0.8 (5) | 87.1±1.3 (5) | 86.8±2.5 (5) | 33.0±2.0 (5) | 16.5±1.0 (5) | 88.2±0.3 (5) | 2.8±0.5 (5) |
| KG/Ontology-RAG | 90.0±2.0 (5) | 85.4±1.3 (5) | 85.6±1.3 (5) | 29.3±2.3 (5) | 14.9±1.1 (5) | 84.2±0.5 (5) | 3.9±0.0 (5) |
| Post-hoc DL verifier | 87.0±1.4 (5) | 85.8±1.5 (5) | 86.3±2.8 (5) | 28.3±2.4 (5) | 15.2±0.9 (5) | 87.4±0.5 (5) | 3.8±0.1 (5) |
| ASD/AOD (DEV direction) | 85.2±2.0 (5) | 83.9±1.9 (5) | 85.3±3.3 (5) | 33.8±1.7 (5) | 16.9±1.0 (5) | 87.2±0.6 (5) | **4.1±0.0 (5)** |
| VTI (port, DEV directions) | 87.3±1.6 (5) | 86.4±1.4 (5) | 86.5±2.4 (5) | 35.0±2.5 (5) | 17.8±0.8 (5) | **88.5±0.6 (5)** | 3.9±0.0 (5) |
| GROUND (deployed v4.2.7: A=gx23s, B=gx23c8) | **91.1±1.5 (5)** | **89.5±1.3 (5)** | **88.3±2.2 (5)** | 32.8±1.7 (5) | 17.8±0.9 (5) | 87.1±0.6 (5) | 3.9±0.1 (5) |
| GROUND-X v2.3 legacy runtime (v4.2.5, ground_gx23) | 89.4±1.7 (5) | 88.2±1.1 (5) | 87.7±2.3 (5) | 32.4±2.6 (5) | 16.6±1.1 (5) | 87.4±0.7 (5) | 4.0±0.1 (5) |
| LLaVA-1.5-7B [other backbone, reference] | 86.1±2.6 (5) | 85.0±1.1 (5) | 81.9±4.2 (5) | 49.1±1.3 (5) | 25.3±0.6 (5) | 76.3±1.0 (5) | 2.5±0.0 (5) |
| LLaVA-NeXT-7B [other backbone, reference] | 88.2±1.9 (5) | 86.9±1.0 (5) | 86.9±1.9 (5) | 30.8±1.0 (5) | 16.0±0.9 (5) | 73.8±0.7 (5) | 3.4±0.0 (5) |
| InternVL2.5-8B [other backbone, reference] | 93.6±1.3 (5) | 90.1±0.7 (5) | 87.2±2.0 (5) | 31.1±2.9 (5) | 15.4±0.5 (5) | 82.8±0.8 (5) | 3.5±0.0 (5) |
| mPLUG-Owl3-7B [other backbone, reference] | 86.9±1.9 (5) | 86.6±1.2 (5) | 86.8±3.2 (5) | 24.1±1.3 (5) | 12.9±0.6 (5) | 90.0±0.4 (5) | 1.6±0.0 (5) |

- GROUND deployed = METHODOLOGY 4.2.7: POPE/AMBER-d from config A (ground_gx23s), CHAIR/MMHal from config B (ground_gx23c8, gamma_O = 8).
- Baseline rows are deterministic decoders: their '(5)' are five harness seeds (example order/subsample), not independent training runs.
- Other-backbone rows are reference only (ADR-006) and excluded from 'best'.