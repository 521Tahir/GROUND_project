# Reproducibility report — GROUND V1

## 1. What can be regenerated without a GPU
Every V1 table, figure and macro is regenerated from saved model outputs by the CPU scripts in `code/`. The order is given in README_V1.md, and `code/v1_build_paper.sh` runs the paper part. A full CPU regeneration takes a few minutes. The saved outputs are:
- leaf evidence (`leafscores_fast_gx23_s{0..4}.jsonl`, `gen_qwen2_5_vl_7b_leaves.jsonl`, `owl_scores.jsonl`);
- baseline margins (`baselines_*`);
- compiler outputs with raw text (`llm_compiled*.json`);
- direct CoT generations (`direct_cot*.jsonl`).

**Rerun check (2026-10-12):** after the parser fix, every V1 analysis was rerun from scratch. Each script is deterministic (fixed seeds; numpy seed 0 for the bootstrap), and repeated runs give identical JSON.

## 2. What needs a GPU
Every GPU run went through the vn89 queue on physical GPUs 8 and 9 (`scripts/gpu_queue.py`, with a manifest per run).
- `experiments/experiment_registry.csv` lists every V1 and vNext run with its script, environment flags, the vNext code commit at start time (mapped from the worktree history, because the queue records the main repo's SHA), GPU, host, start and finish times, and log path.
- Generation is greedy (`do_sample=False`), so reruns reproduce outputs up to GPU nondeterminism in bf16/4-bit kernels.
- The 7B compile was verified to reproduce byte-identically on resubmission (ACL-round incident; see the worklog).

## 3. Models and data
- **Models:**
  - Qwen2.5-VL-7B-Instruct (bf16);
  - Qwen2.5-32B-Instruct and Qwen2.5-VL-32B-Instruct (4-bit NF4, bitsandbytes);
  - OWLv2 base;
  - GROUND checkpoints `$GROUND_CKPT/gx23_s0..4` (region lens shared).
  - HF cache: `/ceph_data/tahirahmad/GROUND_v2/data/hf/hub`.
- **Data:**
  - COCO train2014/val2017 and annotations;
  - LVIS v1;
  - the Open Images V4 hierarchy (`/ceph_data/tahirahmad/GROUND_v2/data/openimages`, unmodified download);
  - WordNet (nltk).
- **Packages** (from the run manifests): torch 2.9.1, transformers 4.57.3, accelerate 1.12.0, peft 0.19.1, numpy 1.26.4.

## 4. Known non-determinism and caveats
- **Checkpoint SDs** reflect prefill attention-bias differences only, because the region lens is shared across checkpoints.
- **Timing units** were measured on shared A6000 cards. GPU 8/9 co-tenancy came from our own queue; the cost profile from the ACL round recorded co-tenant memory. Absolute seconds vary with co-tenancy (this was not quantified); break-even points use units measured in the same process where possible (prefill, leaf and B1-c from one process).
- **Parser fix** (HARNESS_CHANGELOG 2026-10-12): the outputs from before the fix are preserved under `ontocontrol/_superseded_parser_v1/`. They contain the member lists that the ACL-round tables were computed from.
- **Subsets:** the pre-registered 800/500 subsets are generated deterministically from fixed seed strings in `oc_direct_cot.py` and `oc_baselines.py` (OC_SUBSET), and saved as `direct_cot_subset*.json`.
