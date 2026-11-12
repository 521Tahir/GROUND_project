**Table 5.** Ontology consistency on the saved captions (N = 500 responses per run; 5 runs). Strict = E44 assertion extractor on the deployed v23c T-Box split; legacy = generation-time checker on the v21 split (not comparable).

| Method | OCR-in strict↑ | OVC strict↓ | OCR-held strict↑ | OCR-in legacy↑ | OVC legacy↓ |
|---|---|---|---|---|---|
| Qwen2.5-VL-7B (frozen backbone) | 44.2±1.3 (5) | 0.9±0.0 (5) | **100.0±0.0 (5)** | 30.9±1.7 (5) | 1.6±0.1 (5) |
| VCD | 36.4±3.0 (5) | 1.2±0.1 (5) | **100.0±0.0 (5)** | 29.7±3.6 (5) | 1.5±0.1 (5) |
| OPERA | 66.0±1.2 (5) | 0.5±0.0 (5) | **100.0±0.0 (5)** | 56.2±1.8 (5) | 1.0±0.1 (5) |
| SPIN | 57.0±2.8 (5) | 0.7±0.1 (5) | **100.0±0.0 (5)** | 47.2±1.6 (5) | 1.1±0.1 (5) |
| MR-MKG | 47.0±3.8 (5) | 0.8±0.1 (5) | **100.0±0.0 (5)** | 35.0±2.6 (5) | 1.3±0.1 (5) |
| KG/Ontology-RAG | 49.8±1.1 (5) | 0.7±0.0 (5) | **100.0±0.0 (5)** | 35.5±1.9 (5) | 1.4±0.1 (5) |
| Post-hoc DL verifier | 53.4±1.3 (5) | 0.7±0.0 (5) | **100.0±0.0 (5)** | **92.6±0.5 (5)** | **0.1±0.0 (5)** |
| ASD/AOD (DEV direction) | 45.4±2.6 (5) | 0.9±0.1 (5) | **100.0±0.0 (5)** | 31.4±1.9 (5) | 1.6±0.1 (5) |
| VTI (port, DEV directions) | 36.2±1.4 (5) | 1.1±0.0 (5) | **100.0±0.0 (5)** | 24.6±2.1 (5) | 1.8±0.1 (5) |
| GROUND (deployed v4.2.7 config B, ground_gx23c8) | **70.2±2.2 (5)** | **0.4±0.1 (5)** | **100.0±0.0 (5)** | 46.4±2.1 (5) | 1.0±0.0 (5) |
| GROUND-X v2.3 legacy runtime (ground_gx23) | 68.4±1.8 (5) | 0.4±0.0 (5) | 100.0±0.0 (5) | 43.7±1.9 (5) | 1.1±0.0 (5) |

- OCR-held is saturated for every method (held axioms rarely exercised); see Table 7 for activated constraints.