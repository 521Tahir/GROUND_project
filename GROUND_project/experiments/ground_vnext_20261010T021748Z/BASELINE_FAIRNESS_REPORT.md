# BASELINE_FAIRNESS_AUDIT

Protocol A = same backbone (Qwen2.5-VL-7B-Instruct, same HF revision, same image preprocessing via qwen_vl_utils, same prompt files, same harness `ground/eval/*`, same evaluation subsets and eval seeds 0-4). Protocol B = native-model comparisons (own architecture/checkpoint), reported as reference and never counted as "best".

| Method | Backbone | Same backbone? | Params (total / trainable) | Training data | Prompt | Decoding | Split / n | Metric code | Official config reproduced? | Deviation | Reason |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | Qwen2.5-VL-7B | yes | 8.3B / 0 | none | harness prompts | greedy | POPE 1000, CHAIR 500, AMBER-d 3000, MMHal 96, VQA 1000, MMMU 847, MuSLR 1000 | ground/eval | n/a | none | — |
| VCD | Qwen2.5-VL-7B | yes | 8.3B / 0 | none | same | contrastive (alpha 1, beta 0.1, noise step 500), sampling T=1 top-p 1 as in official code | same | same | yes (port) | sampling decoder: eval seeds = 5 independent samples | official |
| OPERA | Qwen2.5-VL-7B | yes | 8.3B / 0 | none | same | beam 5, over-trust penalty sigma 50, window 10, retrospection | same | same | yes (port) | produces ~81-word captions (vs 153 greedy) and object recall 47.1 | official beam/EOS behaviour; length difference must be shown (recall-matched comparison) |
| SPIN | Qwen2.5-VL-7B | yes | 8.3B / 0 | none | same | head suppression, layers 1-16 (CHAIR) / 1-20 (POPE), r = 0.02 | same | same | yes (paper settings) | — | — |
| ASD/AOD | Qwen2.5-VL-7B | yes | 8.3B / 0 (1 direction) | DEV-built direction | same | steering layer 24, alpha 1, beta 0.5 | same | same | port | direction built on DEV pool | official recipe needs a direction set |
| VTI | Qwen2.5-VL-7B | yes | 8.3B / 0 (directions) | DEV-built directions | same | alpha_text 0.9, alpha_image 0.9 | same | same | port | DEV directions | same as above |
| Post-hoc DL verifier | Qwen2.5-VL-7B | yes | 8.3B / 0 | uses T-Box | same | greedy then verify/repair captions; yes/no answers untouched | same | same | own baseline | binary rows identical to backbone by design | — |
| KG/Ontology-RAG | Qwen2.5-VL-7B | yes | 8.3B / 0 | T-Box v23c retrieval, top-10 triples | prompt + retrieved facts | greedy | same | same | own baseline | same ontology source as GROUND | matched knowledge |
| MR-MKG | Qwen2.5-VL-7B | yes | 8.3B / LoRA r=64 (+graph encoder) | SAME Stage-II mixture, 1 epoch, lr 2e-5, seeds 0-4 | KG-augmented | greedy | same | same | re-implementation | uses its own LoRA; trained on supervised same-dataset splits | matched training budget to GROUND-TL |
| GROUND released v4.2.7 | Qwen2.5-VL-7B | — | 8.3B / 20.7M | Stage-II mixture | same | greedy + fusion (A) / S-CRD (B) | same | same | — | two configs (A binary, B captions) | documented in paper |
| GROUND-TL | Qwen2.5-VL-7B | — | 8.3B / LoRA r=64 + modules | same mixture, 1 epoch | same | greedy | same | same | — | v21 ontology (legacy) | reasoning variant |
| LLaVA-1.5-7B, LLaVA-NeXT-7B, InternVL2.5-8B, mPLUG-Owl3-7B | own | **no** (native) | own | own pretraining | harness prompts in each model's chat template | greedy | same subsets | same | official HF checkpoints | — | Protocol B reference only |

Notes. (1) Baseline decoders are deterministic except VCD; their "5 seeds" are 5 harness evaluation samplings, not training replicates. (2) No baseline hyperparameter was changed after observing GROUND results (HARNESS_CHANGELOG). (3) MR-MKG and GROUND-TL are the only trained same-backbone comparisons with matched data/epochs/LoRA rank; the deployed GROUND trains modules only (20.7M) and is therefore not capacity-matched to MR-MKG on reasoning.

## 2026-10-10 author decision
KG/Ontology-RAG removed from all paper tables at the author's request (main_hallucination, main_reasoning, ontocontrol, ontocontrol_o2, gap dashboard). Run files are kept unchanged. It was not the best baseline on any metric, so no bold cell changed; the POPE-R reference baseline becomes MR-MKG (88.8). In OntoControl the removed row was the B1 rules-in-context baseline (81.9 o1 / 83.0 o2).
