# Architectural Decision Log

One entry per non-obvious choice. Keeps `/goal` from relitigating settled questions across
sessions and gives the paper's Methods section its rationale.

Format:

```
## ADR-NNN: <title>   (YYYY-MM-DD)
**Context:** what forced a decision
**Options:** what was considered
**Decision:** what was chosen
**Consequences:** what this costs and what it rules out
**Evidence:** run IDs, if empirical
```

---

## ADR-001: One job per GPU rather than five-way DDP   (bootstrap)
**Context:** 5 × A6000 48 GB; ~400 independent runs.
**Options:** (a) DDP across all 5 for each run, sequentially; (b) one independent job per GPU.
**Decision:** (b), via `scripts/gpu_queue.py`.
**Consequences:** A 7B backbone with frozen towers and LoRA fits on one 48 GB card, so DDP
would buy latency per run while paying all-reduce cost — and our bottleneck is total
throughput across many runs, not latency of any one. Reserve DDP for a single config only if
it exceeds ~10 h alone.

## ADR-002: `d_E = d_H` raised 64 → 128, LoRA rank 16 → 64   (bootstrap)
**Context:** v1 defaults were conservative for a ~10⁵-concept vocabulary.
**Decision:** 128-dim manifold, LoRA rank 64 targeting attention + MLP.
**Consequences:** ~1.5 GB extra VRAM, negligible against 48 GB. Boxes need capacity to keep
10⁵ concepts separable; attention-only LoRA at rank 16 underfits at this scale.
**Evidence:** to be confirmed by E10.

## 2026-09-04 — v2 migration inventory (MIGRATION_PLAN Step 1)

**v1 tree**: `src/ground/` (kept read-only as reference; v2 lives in `ground/`).
- Geometry: `src/ground/modules.py` — GeometricOntologyPrior (d_E=d_H=64, single global
  curvature), box_membership_energy, poincare ops in `manifolds.py`.
- Disjointness: v1 `ontology.py::violation_matrix` + axiom losses used product-form overlap →
  confirmed underflow class described in METHODOLOGY §3.3.
- Router: ConceptRouter (top-k=8) inside OMP; N≈5,000 concepts (WordNet only, 23 seed
  disjoint pairs + 1-level hyponym expansion — far below v2 spec).
- AGCA: `AGCALayerV2._compat_bias` materializes [B,K,Nv] per pair via python loops; the
  earlier "category violation matrix" work built a dense 5000×5000 → violates v2 §5.
- CRD: `crd_v2.HybridCRDProcessor._penalty` loops per batch over the FULL vocabulary
  ([B,V] penalty each step) → violates v2 §6 complexity bound.
- Precision: v1 trained bf16 (not fp16) but geometry ops were force-cast fp32 in places.
- MMMU parsing: unified scorer (letter resolution) fixed 2026-07-08; LLaVA-NeXT still ~17.7
  (below chance) → harness bug remains for that backbone. E02 must fix (chat template).

**Deviations from scaffold (recorded per CLAUDE.md §4):**
1. Ceph path on this box is `/ceph_data/tahirahmad` (no space). No symlink needed.
   v2 tree: `/ceph_data/tahirahmad/GROUND_v2`. v1 artifacts untouched under `GROUND/`.
2. HF_HOME stays at `~/.cache/huggingface` — already holds all datasets + backbones;
   re-downloading MuSLR previously required hours of IP-rate-limit retries.
3. v1 outputs/ (37 GB) archived to `GROUND/_archive_pre_v2/outputs` with a symlink at
   `$GROUND_ROOT/outputs` so v1 Table-2 artifacts stay reproducible.
4. Root-level superseded instructions/scripts archived to `GROUND/_archive_pre_v2/`.

## ADR-003: MMHal judged by a local open model, not gpt-4-0314   (2026-09-04)
**Decision.** MMHal-Bench responses are judged by Qwen/Qwen2.5-7B-Instruct
(greedy, max_new_tokens=384) using the official eval_gpt4.py template
byte-for-byte. Judge model + HF revision recorded in every run manifest.
**Why.** No OpenAI API access on this cluster; the official judge is
gpt-4-0314 which is additionally deprecated upstream.
**Consequence.** Our MMHal scores are NOT comparable to published numbers and
will be footnoted as such; they are valid only for comparing methods evaluated
under the same judge — which is the only use E03 makes of them. Judge shares
a model family with one backbone (Qwen2.5-VL); risk noted: any family
self-preference applies equally to every method judged, including baselines.

## ADR-004: Deployed GROUND = modules-only (no LoRA)   (2026-09-05)
**Decision.** The paper's "GROUND" rows use the frozen backbone + trained
GROUND modules; "+LoRA" appears as an ablation row.
**Why.** E07 grid: LoRA on the small instruction mixture overfit
(train loss →0) and cost 1.5–11 accuracy points across benchmarks;
modules-only beats the baseline on 9/11 metrics with significant paired
bootstrap CIs on POPE and GQA, and enlarges the consistency wins
(OCR_in +6.7, OVC −20%). Selection made on the ablation grid, not on any
tuned-on-test procedure; all rows evaluated under the frozen E02 harness.
**Consequence.** Cheaper training (modules only), stronger and honest main
table; the LoRA row documents that naive fine-tuning is counterproductive.
