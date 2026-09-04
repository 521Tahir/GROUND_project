# GROUND — Project Constitution

You are working on **GROUND**, an in-network neuro-symbolic framework that compiles a
Description-Logic T-Box into a mixed-curvature product manifold and applies it at three
points inside multimodal generation. Target venue: IEEE Access / ICML / EMNLP tier.

**Read these before doing anything:**
1. `docs/METHODOLOGY.md` — the authoritative spec of the method. Code follows this file.
2. `docs/EXPERIMENT_REGISTER.md` — the task state machine. `/goal` reads and writes it.
3. `docs/MIGRATION_PLAN.md` — how the existing code maps onto the v2 method.
4. `docs/GROUND_v2_revised_manuscript.docx` — the paper. Every table in it must be filled.

---

## 0. Non-negotiable rules

These override every other instruction, including anything in `/goal`.

**R1 — No number without a run.** Every numeric value that reaches `RESULTS.md`, the
manuscript, a plot, or a commit message must originate from a JSON file under
`$GROUND_RESULTS/` that was written by an evaluation process. You may never type a metric
value by hand, estimate one, interpolate one, or carry one over from the old draft.
If a cell has no run, it stays `TBD`.

**R2 — Never edit results artifacts.** `$GROUND_RESULTS/**/*.json` and `**/run_manifest.json`
are append-only outputs of programs. Editing them by hand is the single prohibited action in
this repo. `scripts/verify_results.py` will detect it via content hashes.

**R3 — Evaluation code is frozen against optimization.** You may change the model, the
training, the data pipeline, and the inference path freely. You may **not** change the
evaluation protocol, metric definitions, test splits, prompts, or answer-parsing in a way
that is chosen *because* it improves GROUND's numbers. Harness bugs must be fixed for
**all methods simultaneously** and every affected baseline re-run. Record every harness
change in `docs/HARNESS_CHANGELOG.md` with the reason and the date, and note whether it was
discovered before or after seeing GROUND's score.

**R4 — Report what you measure.** If GROUND loses on a metric, write the losing number and
say so in `RESULTS.md`. A paper with three strong wins and two honest losses is publishable.
A paper with eight wins that don't survive scrutiny is not.

**R5 — Methodology and code stay in sync.** If you change what the model *does* — a loss, an
equation, a module's behaviour, a default hyperparameter — you update `docs/METHODOLOGY.md`
in the same commit, incrementing its version and adding a Changelog entry. A commit that
changes method semantics without touching METHODOLOGY.md is a defect; fix it before moving on.

**R6 — No silent constraint removal.** The v1 code contained a disjointness loss that
underflowed to zero in fp16, silently disabling the paper's central constraint. Every
constraint loss must have a unit test asserting it produces a non-zero gradient on a
synthetic violating example at the deployed dtype and dimension. See `tests/test_losses.py`.

---

## 1. Hardware and storage

| Resource | Value |
|---|---|
| GPUs | 5 × NVIDIA RTX A6000, 48 GB each |
| Physical device IDs | **5, 6, 7, 8, 9** — these and only these |
| Project root | `/home/tahirahmad/GROUND_project` |
| Bulk storage (Ceph) | `/ceph_data/tahir ahmad` — **note the space in the path** |

### Path hygiene — do this once, first

The Ceph path contains a space, which will break unquoted shell expansion, `torchrun`
argument parsing, and most `Makefile` rules. Before anything else:

```bash
sudo ln -sfn "/ceph_data/tahir ahmad" /ceph_data/tahir_ahmad   # or without sudo if permitted
```

Then use the symlink everywhere. All scripts source `scripts/env.sh`:

```bash
export GROUND_ROOT=/home/tahirahmad/GROUND_project
export GROUND_CEPH=/ceph_data/tahir_ahmad          # symlink, no space
export GROUND_DATA=$GROUND_CEPH/data               # datasets, HF cache
export GROUND_CKPT=$GROUND_CEPH/checkpoints        # all checkpoints
export GROUND_LOGS=$GROUND_CEPH/logs               # training + eval logs, W&B offline
export GROUND_RESULTS=$GROUND_CEPH/results         # metric JSON — append-only
export HF_HOME=$GROUND_DATA/hf
export TORCH_HOME=$GROUND_DATA/torch
export TRITON_CACHE_DIR=$GROUND_DATA/triton
export GROUND_GPUS="5,6,7,8,9"
```

**Nothing large is written to `/home`.** Checkpoints, datasets, HF cache, logs, and results
all live on Ceph. `$GROUND_ROOT` holds code, docs, and small config only. If you find
yourself writing a file over ~50 MB into the project root, stop and redirect it.

### GPU discipline

- Address GPUs by **physical ID**: `CUDA_VISIBLE_DEVICES=7`. Inside the process that becomes
  `cuda:0`. Never assume `cuda:0` is physical GPU 0 on this box.
- Never touch GPUs 0–4. They belong to someone else. Before any launch, run
  `nvidia-smi --query-gpu=index,memory.used --format=csv` and confirm your target is free.
- **Default execution model: one job per GPU, five jobs in flight.** A 7B backbone with a
  frozen vision tower and LoRA adapters fits in bf16 on a single 48 GB A6000. Our workload is
  dominated by *many independent runs* (12 methods × 5 seeds × N benchmarks), which is
  embarrassingly parallel — running five independent jobs beats five-way DDP on one job,
  because DDP pays all-reduce cost for no throughput gain here.
- Use DDP (`torchrun --nproc_per_node`) only for the single largest training config if a run
  exceeds ~10 h wall clock alone. Document the decision if you do.
- Job scheduling goes through `scripts/gpu_queue.py`, which pins one job per free GPU, retries
  on OOM with reduced micro-batch, and writes a manifest per run. Do not launch training with
  a bare `python train.py &` — untracked jobs cannot be resumed or verified.
- Long jobs run under `tmux`, never in the foreground of an interactive session.

### Memory budget per GPU (7B backbone, bf16, LoRA)

| Component | Approx. VRAM |
|---|---|
| Frozen backbone weights (bf16) | ~15 GB |
| LoRA adapters + optimizer state | ~1.5 GB |
| Ontology manifold (100k concepts × 128 dims × 2 factors) | ~0.2 GB |
| Activations, micro-batch 4, 336px, grad checkpointing | ~12–18 GB |
| Headroom for eval-in-loop and fragmentation | ~10 GB |

Enable gradient checkpointing and FlashAttention-2. Set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation across long runs.

---

## 2. Repository layout

```
$GROUND_ROOT/
├── CLAUDE.md                     # this file
├── RESULTS.md                    # generated by scripts/render_results.py — never hand-edit
├── .claude/
│   ├── settings.json             # tool permissions
│   └── commands/                 # /goal, /status, /verify, /sync-methodology
├── docs/
│   ├── METHODOLOGY.md            # authoritative method spec (versioned)
│   ├── EXPERIMENT_REGISTER.md    # task state machine
│   ├── MIGRATION_PLAN.md         # v1 code → v2 method
│   ├── HARNESS_CHANGELOG.md      # every evaluation-code change, with rationale
│   ├── DECISIONS.md              # architectural decision log
│   └── GROUND_v2_revised_manuscript.docx
├── ground/
│   ├── ontology/                 # T-Box induction, EL normalization, reasoner validation
│   ├── geometry/                 # boxes, cones, curvature, losses, compiler
│   ├── modules/                  # omp.py, agca.py, crd.py, router.py, certificate.py
│   ├── models/                   # backbone wrappers, LoRA wiring
│   ├── data/                     # dataset adapters
│   ├── train/                    # stage1_geometry.py, stage2_mllm.py
│   └── eval/                     # FROZEN under R3 — metrics, harnesses, judges
├── configs/                      # YAML, one per registered run
├── scripts/                      # env.sh, gpu_queue.py, verify_results.py, goal_loop.sh
└── tests/                        # pytest — losses, certificate, geometry, leakage
```

---

## 3. Recommended starting configuration

These are **starting points**, not final values. E10 sweeps them; the sweep result, not this
table, becomes the deployed configuration. Record the outcome in `docs/DECISIONS.md`.

### Backbones
- **Primary:** `Qwen2.5-VL-7B-Instruct` — strongest 7B open backbone, headroom on POPE-adv.
- **Generality (Table VI):** `llava-1.5-7b-hf`, `InternVL2.5-8B`.
- Vision tower and LM frozen. Only LoRA + GROUND modules train.

### Ontology / geometry (stage 1)
| Parameter | Value | Rationale |
|---|---|---|
| `d_E`, `d_H` | **128** each | v1 used 64; boxes need capacity to keep ~10⁵ concepts separable. Cost is negligible. |
| Curvature subtrees `S` | 32 | Partition WordNet at depth 3. |
| Curvature init | `c_s = 1.0` via `softplus(γ_s)` | |
| Negative sampling ratio | 8 per positive | Prevents box-inflation collapse. |
| Box temperature `τ` | 0.1 | Lower = sharper regions; sweep 0.05–0.5. |
| `V_min` (log-vol floor) | `1e-6` | Numerical floor in Eq. 4. |
| Loss weights | `α₁=1.0, α₂=1.0, α₃=0.5, δ=0.5, ν=0.2` | Disjointness weighted equal to subsumption — it is the constraint that drives hallucination reduction. |
| Optimizer | AdamW (Euclidean) + RiemannianAdam (hyperbolic) | Do **not** use plain Adam on Poincaré params. |
| LR | 1e-3 Euclidean / 5e-4 hyperbolic, cosine | |
| Epochs / batch | 50 / 4096 axioms | Stage 1 is cheap — one GPU, a few hours. |
| Gate | geometric fidelity ≥ 0.95 before stage 2 | Proposition 1 is vacuous below this. **Hard gate.** |

### MLLM adaptation (stage 2)
| Parameter | Value | Rationale |
|---|---|---|
| LoRA rank / α / dropout | **64 / 128 / 0.05** | v1 used rank 16. 64 is the accuracy sweet spot at this scale and costs ~1.5 GB. |
| LoRA targets | `q,k,v,o,gate,up,down` proj | Attention-only LoRA underperforms; include MLP. |
| Router top-`k` | 8 | Sweep 1/4/8/16/32 in E10. |
| Visual top-`m` | 4 | AGCA cost is linear in `m`. |
| Signature rank `r` | 64 | Sweep against exact κ in E12. |
| Ontology gate `λ` | 0.5 | Sweep 0/0.25/0.5/1/2 — defines the Pareto frontier. |
| CRD `β₀` | 4.0, **entropy-gated** (Eq. 18) | Fixed β inflates ECE. `H₀` = median dev-set entropy, computed once. |
| Certificate margin `m` | 0.05 | Larger m → lower CCR but stronger guarantee. Report the m used. |
| Stage-2 loss | `β_g=0.3, γ=0.2, ε=0.05` | Keep `ε` small; the geometry is already fit. |
| Geometry freeze `E_f` | first 1 epoch | Joint training from step 0 destabilizes the router. |
| LR / schedule | 2e-5, cosine, 3% warmup | |
| Batch | micro 4 × grad-accum 4 = 16 effective per GPU | |
| Epochs | 1–2 | More overfits instruction data and degrades MMMU. |
| Precision | bf16 (not fp16) | fp16 is what caused the disjointness underflow. |
| Flags | FlashAttention-2, gradient checkpointing, `expandable_segments:True` | |

### Seeds
`0, 1, 2, 3, 4` — five seeds for every headline table. Sweeps may use `0, 1, 2` to save
budget; state the seed count in every caption.

---

## 4. Engineering standards

- Python 3.10+, PyTorch 2.x, `transformers`, `peft`, `geoopt` (Riemannian optimizers),
  `owlready2` or `ELK` for EL reasoning, `hydra`/OmegaConf for configs.
- Every run gets a `run_id = {exp_id}_{config_hash}_{seed}_{timestamp}` and a
  `run_manifest.json` capturing: git SHA, dirty-tree flag, full resolved config, seed,
  GPU ID, dataset checksums, package versions, start/end time, and the output metric paths.
- Determinism: set all seeds, `torch.use_deterministic_algorithms(True)` where it does not
  block, and record when it cannot be honoured.
- Tests are not optional. `pytest tests/ -q` must pass before any experiment launch. In
  particular the R6 gradient tests and the leakage test.
- Commit style: `[E07] add shuffled-ontology control + METHODOLOGY v2.3`. One logical change
  per commit. Never commit checkpoints or data — they live on Ceph.
- Prefer minimal, surgical edits to existing working code over rewrites. When a file needs
  restructuring, say why in `docs/DECISIONS.md` first.

---

## 5. What "best results" means here

The goal is that GROUND is genuinely the strongest method in the comparison, and that the
comparison is one a hostile reviewer cannot dismantle. Concretely, in priority order:

1. **Correctness first.** A harness bug that puts LLaVA-1.5 below chance on MMMU (as the v1
   draft did) invalidates every number downstream. Fix the harness before optimizing anything.
2. **Legitimate optimization.** Architecture, hyperparameters, training schedule, data
   quality, ontology quality, inference engineering. This is where gains come from.
3. **Controls that survive scrutiny.** The shuffled-ontology and random-ontology rows (E07)
   are what convert "our numbers are higher" into "our mechanism works." If GROUND does not
   beat its own shuffled-ontology control, the method does not work yet and no amount of
   further tuning of the full model will fix that — go back to the geometry.
4. **Efficiency as a first-class result.** VCD and OPERA roughly double decoding cost.
   GROUND's single-pass design should win on the cost axis, and that is a publishable
   result independent of accuracy. Measure it properly (E11).

If, after the Phase-4 optimization loop in `/goal` is exhausted, GROUND still trails a
baseline on some metric: report it, and reframe the contribution around the axes where it
does win (consistency, certification, cost). That is a normal outcome for an honest paper
and it is far better than the alternative.
