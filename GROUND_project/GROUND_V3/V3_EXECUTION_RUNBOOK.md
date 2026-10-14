# V3 execution runbook

All commands are verified, not reconstructed: each GPU job's exact command is stored in its queue manifest `/ceph_data/tahirahmad/GROUND_v2/queue_vn89/{done,failed}/<RUN_ID>.json` (`cmd` field), and its log is `/ceph_data/tahirahmad/GROUND_v2/logs/<RUN_ID>.log`.

## Environment
- **Code and runtime.**
  - Repository `/home/tahirahmad/GROUND_project`, branch `ground-v2`, V2 baseline tag `v2-final` (149a1bd).
  - Python 3.13 (miniconda), PyTorch 2.9.1+cu128, `transformers` (repository pin), `python-sat` 1.9.dev15 (CaDiCaL 1.5.3), `z3-solver` 5.1.0, `numpy`, `matplotlib`, `pymupdf`.
  - The exact versions of every job are recorded by `scripts/gpu_queue.py` in its run manifest.
- **Models.** HF cache `/ceph_data/tahirahmad/GROUND_v2/data/hf/hub`:
  - `Qwen/Qwen2.5-VL-7B-Instruct`, bf16;
  - `Qwen/Qwen2.5-VL-32B-Instruct` and `Qwen/Qwen2.5-32B-Instruct`, 4-bit NF4 via bitsandbytes;
  - `google/owlv2-base-patch16-ensemble`.
- **Data.** COCO 2014 under `/ceph_data/tahirahmad/GROUND_v2/data/coco/`. Google Product Taxonomy versions under `.../data/gpt_taxonomy/` and `.../data/gpt_taxonomy/versions/` (Web Archive snapshots of the official file, unmodified).
- **Process title.** Every job runs as `Tahir-Code` (`sitecustomize.py` on `PYTHONPATH`).

## GPU allocation (actual)
- Physical GPUs 8 and 9 (RTX A6000 48 GB), via queue `vn89`, submitted with `scripts/vnext/submit89.sh <EXP> 0 <PRIO> "<env>" "<cmd>"`.
- The daemon pins one job per card; jobs whose env contains `exclusive_card_profile_cost_marker` get a card to themselves (among our jobs).
- GPUs 6 and 7 were authorised in the V3 instructions, but a second queue on them was blocked by the session's safety policy because another user's jobs occupy them. Using them needs explicit approval from the owner.
- Every card also carries another user's job, which we do not control; latencies include that contention.

## Seeds and determinism
- Generation is greedy everywhere.
- Fixed seed strings:
  - image splits: `sha1("v3heldout|id")` and `random.Random("v3-heldout-images-20261014")`;
  - concept declarations: `sha1("v3declare|X")`;
  - PartialMix: `"partialmix-20261014"`;
  - Bool-V3: `"bool-v3-20261014"`;
  - question sampling: `"pm|<image>"` and `"boolv3|<image>"`.
- Bootstraps use `numpy.random.default_rng(0)` with 10,000 resamples.
- Random tests use fixed seeds (20261014, 7, 11, 3, 99, 5, 8, 4, 2026).

## Resumable jobs
- Every GPU script appends one JSON line per item and skips items already present, so a restart continues where it stopped.
- Long direct-CoT runs can be split with `OC_SHARD=i/n` into per-shard files, merged afterwards with a check that the union equals the pre-registered subset.
- Budget-truncated outputs are re-generated with `OC_RETRY_TRUNC` / `OC_RETRY_TRUNC_AT` into `_retry` overlay files.

## V3 GPU jobs (run IDs → command)
| Run ID | Purpose | Command (env; script) |
|---|---|---|
| V3Psmoke | smoke test of the new PartialMix script (6 DEV questions) | `OC_SMOKE=1; python scripts/vnext/oc_v3_partial.py` |
| V3L | leaf margins, 7B, 600 V3 images | `OC_IMAGES=ontocontrol/v3/images.json OC_ZIP=val2014 OC_OUT=ontocontrol/v3/leaves_qwen7b.jsonl; python scripts/vnext/oc_v2_leaves.py` |
| V3W | OWLv2 scores, V3 images | `OC_IMAGES=… OC_ZIP=val2014 OC_OUT=ontocontrol/v3/owl_scores.jsonl; python scripts/vnext/oc_owl.py` |
| V3P | PartialMix in-context (binary and three-way), 7B | `python scripts/vnext/oc_v3_partial.py` |
| V3Bb | Bool-V3 B0/B1/B1-c, 7B | `OC_ODIR=ontocontrol/v3 OC_BOOL_SFX=boolv3 OC_BOOL_MODE=baselines; python scripts/vnext/oc_bool_gpu.py` |
| V3Tb | Bool-V3 B2-32B-CoT formula compilation (2,400 tokens) | `… OC_BOOL_MODE=compile OC_COMPILER=Qwen/Qwen2.5-32B-Instruct OC_COT=1 OC_MAXTOK=2400` |
| V3Db | Bool-V3 direct CoT 7B (800-question subset, 1,024 tokens) | `… OC_BOOL_MODE=direct OC_MAXTOK=1024` |
| V3COSTsmoke / V3COSTc | full-pipeline cost (2 / 20 images); V3COST (exclusive-card variant) was cancelled before start because a foreign 17.5 GB job sat on both cards | `[OC_SMOKE=1]; python scripts/vnext/oc_v3_cost.py` |
| V3Rsmoke / V3R7 / V3R32 | post-hoc reasoning-only (leaf decisions as text), 7B text-only (all) / 32B (500 DEV + 800 TEST subsets) | `OC_REASONER=vl7b|32b; python scripts/vnext/oc_v3_reason.py` |
| V3Bv32 / V3Pv32 | post-hoc Qwen2.5-VL-32B in context, Bool-V3 and PartialMix subsets | `OC_VLM32=1 ...; python scripts/vnext/oc_bool_gpu.py` / `oc_v3_partial.py` |
| V3RcotSmoke / V3Rcot | post-hoc 32B chain-of-thought reasoning-only, compiled definitions, 200+200 TEST | `python scripts/vnext/oc_v3_reason_cot.py` |
| V3Bmisl | post-hoc misleading-name Bool-V3, 7B B0/B1/B1-c | `OC_BOOL_SFX=boolv3misl OC_BOOL_MODE=baselines; python scripts/vnext/oc_bool_gpu.py` |

## CPU analyses (order)
```
cd /home/tahirahmad/GROUND_project/GROUND_V3
python -m pytest -q code/tests                          # 37 tests
python code/evaluation/v3_exact_compat.py               # Phase 1.4
python code/evaluation/v3_certificates.py               # Phase 2
python code/evaluation/v3_acquisition.py                # Phase 3 (exploratory)
python code/evaluation/v3_compiler_matched.py           # Phase 4
python code/evaluation/v3_open_and_failures.py          # Phase 5.1 / 10 (post-review data)
python code/evaluation/v3_real_versions.py              # Phase 6.2
python code/evaluation/v3_heldout.py                    # confirmatory (after the V3 GPU jobs; run once)
python code/evaluation/v3_posthoc.py; python code/evaluation/v3_posthoc2.py   # exploratory
python code/evaluation/v3_export_decisions.py; python code/evaluation/v3_build_misleading.py   # inputs for post-hoc GPU runs
python code/evaluation/v3_posthoc3.py; python code/evaluation/v3_posthoc4.py; python code/evaluation/v3_posthoc5.py
python code/evaluation/v3_results_registry.py; python code/evaluation/v3_stat_report.py
python code/evaluation/v3_build_numbers.py && (cd paper && tectonic -X compile main.tex)
python code/verify_v3_numbers.py
```

## Protocol lock
`GROUND_V3/experiments/manifests/V3_CONFIRMATORY_PROTOCOL.md` was committed in 9fba6f8 at 2026-10-14T01:12:30Z, before any GPU job ran on the V3 images. The builder and the PartialMix script were committed earlier, in the worktree (1f6fc13). `v3_heldout.py` was committed (99d9bce) and dry-run on synthetic evidence before any V3 TEST output existed.
