# GROUND-V4 experiment plan and GPU schedule

All GPU jobs run through the existing queue (`scripts/vnext/submit89.sh` → `gpu_queue.py`, queue `queue_vn89`, **GPUs 8 and 9 only**, as
instructed by the authors), under the repository's process title `Tahir-Code` (repository `sitecustomize.py`; vLLM jobs run in `/ceph_data/tahirahmad/GROUND_v2/envs/vllm12` (vLLM 0.11.0, torch 2.8 cu128, transformers 4.57.3; the driver supports CUDA 12.2 only) and add
`scripts/vnext/v4site` to `PYTHONPATH`, which pins the same title in the engine and tensor-parallel workers). One GPU per job unless stated;
vLLM 32B jobs use `CUDA_VISIBLE_DEVICES=8,9` (tensor parallel 2, bf16) and are submitted only when nothing else is queued. Decoding is greedy
unless a job is a self-consistency job (fixed per-sample seeds 0–4). Input hashes: `PREREGISTRATION_HASHES.json` (benchmarks, ontologies,
labels, vocabulary, analysis script). Outputs: `$VNEXT_W/ontocontrol/v4/{evidence,outputs}/` (small JSONL), raw generations on Ceph
(`/ceph_data/tahirahmad/GROUND_v2/logs/v4/`). Times are planning estimates, not results; measured wall-clock is in the queue manifests.

| # | Job | Script (env) | GPUs | Est. time | Output |
|---|---|---|---|---|---|
| 0 | Lock pre-registration (hashes, PDF, commit) | `GROUND_V4/prereg/lock_prereg.py` | CPU | min | `PREREGISTRATION_HASHES.json`, `preregistration_v4.pdf` |
| 1 | Hyponym expansion of open concepts (C1) | `oc_v4_hyponyms.py` (vllm12) | 8+9 | 15 min | `hyponyms_v4.json` |
| 2 | MLLM evidence: m7_coco, m7_lvis, m7_attr, m7_hypo | `oc_v4_evidence.py OC_MODE=mllm` | 8 | 8–12 h | `evidence/m7_*.jsonl` |
| 3 | Detector evidence: owl_coco, owl_tiles, owl_lvis, gdino_coco, owl_hypo | `oc_v4_evidence.py OC_MODE=det` | 9 | 4–8 h | `evidence/{owl,gdino}_*.jsonl` |
| 4 | Ablation evidence source: Qwen3-VL-8B (q3_coco) | `oc_v4_evidence.py OC_MODE=q3` | 8 or 9 | 3 h | `evidence/q3_coco.jsonl` |
| 5 | Export certified-tier leaf decisions (text evidence for reasoning-only rows) | `GROUND_V4/evaluation/v4_export_decisions.py` | CPU | min | `leaf_decisions_v4.json` |
| 6 | In-context Qwen2.5-VL-7B: B0 / B1 / B1f (scored, binary + three-way) | `oc_v4_incontext_hf.py OC_MODEL=qwen7b` | 8 | 10 h | `outputs/incontext_qwen7b_*` |
| 7 | In-context Qwen3-VL-8B: B0 / B1 / B1f | `oc_v4_incontext_hf.py OC_MODEL=qwen3vl8b` | 9 | 10 h | `outputs/incontext_qwen3vl8b_*` |
| 8 | In-context Qwen2.5-VL-32B (bf16): generation, three-way, and direct CoT at 2,048 tokens | `oc_v4_incontext_vllm.py` (vllm12) | 8+9 | 10 h | `outputs/vl32b_*` |
| 9 | Reasoning-only, corrected prompt, SC×5: Qwen3-32B (thinking), R1-Distill-Qwen-32B, Qwen2.5-32B | `oc_v4_reason_vllm.py OC_SC=5` (vllm12) | 8+9 | 6–12 h each | `outputs/reason_sc_*_corrected__*` |
| 10 | Reasoning-only, original closed-world prompt, greedy (same three models) | `oc_v4_reason_vllm.py OC_SC=1 OC_PROMPT=original` | 8+9 | 2–4 h each | `outputs/reason_*_original__*` |
| 11 | Upper bound: oracle leaves + LLM reasoning (greedy) | `oc_v4_reason_vllm.py OC_EVID=oracle OC_SC=1` | 8+9 | 2–4 h each | `outputs/reason_*_oracle__*` |
| 12 | Translators: B2, B2-CoT, Logic-LM-style, ViperGPT-style, CEGTR (Qwen2.5-32B, Qwen3-32B) | `oc_v4_translate_vllm.py` (vllm12) | 8+9 | 2 h | `outputs/translate_*.json` |
| 13 | VLM panel stand-in on the 900 validation items: Qwen2.5-VL-32B, InternVL2.5-8B, Llama-3.2-11B-Vision | `oc_v4_panel.py` (vllm / internvl env) | 8+9 / 8 / 9 | 3 h | `outputs/panel_*.jsonl` |
| 14 | Equal-caching cost, ≥ 100 images, p50/p95, with/without detector (exclusive) | `oc_v4_cost.py` (`profile_cost` env ⇒ exclusive) | 8 | 2 h | `results/v4_cost.json` |
| 15 | Confirmatory analysis, run once after 1–14 exist; stdout archived | `GROUND_V4/evaluation/v4_confirmatory.py` | CPU | 1 h | `GROUND_V4/results/v4_confirmatory.json` |
| 16 | Tables T1–T9 and figure CSVs from the analysis JSON; macros for the paper | `GROUND_V4/evaluation/v4_tables.py` | CPU | min | `paper_v4/generated/` |

Order: 0 → 1 → (2 ∥ 3) → 5 → (6 ∥ 7) → 4 → 9 → 10 → 11 → 12 → 8 → 13 → 14 → 15 → 16. CPU work (scripts for 8, 12–14, 16, and the paper
skeleton) proceeds while the GPUs are busy. The three-state questions every model sees are PartialMix-H DEV CAL-CONF + TEST (reasoning-only
rows) or DEV + TEST (in-context rows); thresholds and the H1 competitor are chosen on CAL-CONF, never on TEST.

## Deviations from the prompt's suggested schedule
- GPUs 6 and 7 are not used (the authors assigned GPUs 8 and 9 for the whole task); jobs 2–7 therefore run sequentially on 8 and 9.
- Frontier API models are not run (no keys in this environment); the T2 rows for them are absent, not TBD.
- No human annotators are available to the agent: job 13 is a labelled VLM-panel stand-in, never reported as human agreement.
