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
