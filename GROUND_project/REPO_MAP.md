# REPO_MAP (GROUND-V4, written 2026-10-14)

## Layout used by V4
| Path | Role |
|---|---|
| `GROUND_V3/code/ground_onto/` | **V3 reasoning core (preserved)**: `semantics.py` (T/F/U, Kleene ops), `compiler.py` (validating, memoised, incremental compiler; statuses ok/partial/rejected), `decide.py` (eval3: Kleene → unate → SAT; decide()), `exact_sat.py` (Tseitin + CaDiCaL two-call supervaluation, `equivalent`), `certificate.py` (producer + independent verifier, closure hash), `verify_z3.py` (Z3 entailment) |
| `GROUND_V3/code/tests/` | 37 property tests (17 V2 + 20 V3); oracles: brute force, Z3 |
| `GROUND_V3/code/evaluation/` | V3 analyses (`v3_heldout.py` confirmatory; `v3_posthoc*.py` exploratory), `v3_build_numbers.py` (JSON → `paper/v3_numbers.tex` macros + `paper/tables/*.tex`), `v3_make_figures.py` |
| `GROUND_V3/code/verify_v3_numbers.py` | macro checker: byte-identical regeneration, no TBD, numeric-literal audit, PDF checks, result hashes |
| `GROUND_V4/` | **new V4 modules**: `credal/` (C1), `fragment_v4/` (C2), `conformal/` (C3), `cegtr/` (C4), `benchmarks_v4/` (C6), `baselines_v4/`, `evaluation/`, `tests/`, `results/` |
| `paper_v4/` | V4 paper (ACL style, TikZ/pgfplots figures reading generated CSVs) |
| `experiments/ground_vnext_20261010T021748Z/code/GROUND_project/` | **git worktree** with GPU scripts (`scripts/vnext/oc_*.py`), queue (`scripts/gpu_queue.py`), submit helpers (`scripts/vnext/submit89.sh`), `sitecustomize.py` |
| `experiments/ground_vnext_20261010T021748Z/ontocontrol/` | benchmark data + model outputs (`v2/`, `v3/`; V4 will use `v4/`) |

## GPU jobs
- **Queue**: `scripts/gpu_queue.py` (submit / run --daemon / status / retry). One JSON manifest per job in `$GROUND_QUEUE/{pending,running,done,failed}`; log at `/ceph_data/tahirahmad/GROUND_v2/logs/<RUN_ID>.log`; records cmd, env, GPU, start/end. Run id = `<EXP>_<config_hash>_s<seed>`.
- **Submit**: `scripts/vnext/submit89.sh <EXP> <seed> <prio> "<env exports;>" "<python cmd>"` (queue `queue_vn89`, GPUs 8,9). V4 adds `scripts/vnext/submit6.sh` for a queue on GPU 6 (and 7) with the same manifest format.
- **Process title**: `sitecustomize.py` on `PYTHONPATH` calls `setproctitle.setproctitle("Tahir-Code")` — every job inherits it; V4 jobs use the same mechanism and string.
- **Exclusive placement marker**: env containing `profile_cost` → card must have < 14 GB used.

## Data
- COCO 2014 zips + annotations (`/ceph_data/tahirahmad/GROUND_v2/data/coco/`), LVIS v1 train/val json (`.../data/lvis/`), Google Product Taxonomy releases (`.../data/gpt_taxonomy/`).
- HF caches: `/ceph_data/tahirahmad/GROUND_v2/data/hf/hub` (Qwen2.5-VL-7B/32B, Qwen2.5-32B, OWLv2-base, mPLUG-Owl3) and `~/.cache/huggingface/hub` (InternVL2.5-8B, Llama-3.2-11B-Vision, LLaVA-1.5/1.6, Grounding-DINO-base, DeepSeek-R1-Distill-Llama-8B, Llama-3.1-8B, Qwen2.5-7B, Qwen2.5-VL-3B).

## Result-file schema (V3, reused in V4)
- per-question jsonl: `{image_id, category, family, gold|gold3, ...scores/answers}`; analyses write `results/TABLE_DATA/<name>.json`; every JSON hashed in `analysis/RESULTS_HASHES.json`.
- macros: `v*_build_numbers.py` defines `\name{value}` via `mac()`; missing → `\textbf{TBD}`; checker fails on TBD.

## Status at start of V4 (2026-10-14)
- `pytest GROUND_V3/code/tests`: 37 passed. `verify_v3_numbers.py`: 0 failures.
