**Table 8.** Component ablations and matched controls. Rows marked v4.2.5 were evaluated under the legacy conflict/claim runtime and are comparable to the legacy GROUND-X row, not to the deployed v4.2.7 row; E2 re-runs the matched controls under v4.2.7.

| Method | POPE acc↑ | POPE-A F1↑ | AMBER-d F1↑ | CHAIR_s↓ | GQA↑ | MMMU↑ |
|---|---|---|---|---|---|---|
| GROUND deployed v4.2.7 (A=gx23s, B=gx23c8) [5 Stage-II seeds] | **90.0±0.7 (5)** | **88.3±2.2 (5)** | 87.1±0.6 (5) | 32.8±1.7 (5) | 60.1±1.1 (5) | 53.0±0.3 (5) |
|   w/o claim fusion, v4.2.7 (inference-only; captions identical) | 87.5±1.2 (3) | 85.7±3.5 (3) | 87.2±0.5 (3) | 32.8±1.7 (5) | 59.8±1.5 (3) | 52.9±0.4 (3) |
|   evidence-only fusion, no T-Box closure/conflict, v4.2.7 (E2; DEV-refit fusion) [5] | 89.8±0.9 (5) | 88.2±2.2 (5) | 87.2±0.7 (5) | n/a (no run) | n/a (no run) | n/a (no run) |
|   generic write-back correction, v4.2.7 claim path (E2; DEV-refit fusion) [3] | 89.9±0.6 (3) | 88.0±3.4 (3) | 87.2±1.2 (3) | n/a (no run) | n/a (no run) | n/a (no run) |
| GROUND-X v2.3 legacy runtime (v4.2.5) [5] | 89.1±0.6 (5) | 87.7±2.3 (5) | 87.4±0.7 (5) | 32.4±2.6 (5) | 60.1±1.1 (5) | 53.0±0.3 (5) |
|   POES steering on (eta×1), v4.2.5 inference-only [3] | 89.3±0.7 (3) | 88.0±2.3 (3) | **87.7±0.4 (3)** | 34.3±2.0 (3) | 60.0±1.2 (3) | 51.6±0.7 (3) |
|   AGCA off (lambda=0), v4.2.5 inference-only [3] | 89.1±0.7 (3) | 87.0±2.7 (3) | 87.3±0.7 (3) | 31.3±0.6 (3) | 59.7±1.6 (3) | 52.8±0.1 (3) |
|   w/o S-CRD, v4.2.5 inference-only [3] | n/a (no run) | n/a (no run) | n/a (no run) | 33.9±0.4 (3) | n/a (no run) | n/a (no run) |
|   shuffled ontology (consistent), RETRAINED [5] | 87.5±1.1 (5) | 86.1±3.3 (5) | 87.2±0.8 (5) | 33.3±2.3 (5) | 60.2±1.2 (5) | 52.7±0.2 (5) |
|   random geometry (logic kept), RETRAINED [5] | 89.1±0.6 (5) | 87.7±2.3 (5) | 87.7±0.5 (5) | 32.4±2.6 (5) | 60.1±1.1 (5) | 53.0±0.3 (5) |
|   no T-Box reasoning: lens + fusion only, v4.2.5 [5/3] | 89.2±0.6 (5) | 88.0±2.1 (5) | 87.4±0.6 (3) | 33.3±0.8 (3) | 60.1±1.1 (5) | 53.0±0.3 (5) |
|   LoRA-only, same data/budget, RETRAINED [3] | 87.9±0.8 (3) | 84.4±2.6 (3) | 85.8±0.9 (3) | 34.7±1.1 (3) | **63.8±1.1 (3)** | **53.9±0.4 (3)** |
|   generic write-back correction, RETRAINED, v4.2.5 claim path [3] | 89.4±1.2 (3) | 87.6±3.5 (3) | 87.2±0.9 (3) | 33.8±3.7 (3) | 60.8±1.2 (3) | 52.5±0.3 (3) |
|   oracle ABox (gold COCO boxes), v4.2.5 inference-only [3] | 89.0±0.9 (3) | 87.7±2.6 (3) | n/a (no run) | **31.1±2.1 (3)** | n/a (no run) | n/a (no run) |

- 'inference-only' = same checkpoints; 'RETRAINED' = different trained parameters.
- The claim-fusion branch bypasses caption prompts (byte-identical captions, G08).