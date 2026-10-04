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

## ADR-005: GROUND-X — entity-centric TBox+ABox pullback grounding   (2026-09-18)
**Decision.** Stop tuning the v3 architecture. The 5-seed LAR result (Concept-F1 12.3 vs
0.0, yet LAR ≈ backbone ≈ random-router on every task metric; shuffled control ≈ real)
is the hard-stop condition of CLAUDE.md §5/Phase 4. Following the external audit
(`Suggestion.txt`), GROUND is rebuilt so the ontology is *structurally necessary* for
prediction. Three headline components; everything consumes one image-specific symbolic
state.

**1. Image ABox (visual entity grounding).**
- Region-concept router `q(C | v_i)` on the frozen backbone's visual-token states at
  layer L (selected on the grounding DEV split only), trained on COCO-train instance
  boxes mapped to visual-token cells (Qwen2.5-VL grid from `image_grid_thw`), with a
  hierarchy-aware loss: gold concept and its `⊑*` ancestors positive, closed-disjoint
  concepts hard negatives, null for background cells. VG attributes/relations later.
- Entities `e_k` = connected token groups sharing a top concept above threshold (plus the
  null background). ABox `A_I = {C(e_k)}` ∪ spatial relations from cell geometry
  (`left_of, above, near`). Local ontology `T_I` = closure over concepts in `A_I`
  (K_local ≈ 10²–10³), so every downstream product is `[·, K_local]`, not `[·, 30k]`.
- Grounding dev split: 5,000 COCO-train images (seed 0) never used to train the router;
  POPE-style presence queries and CHAIR captions on these images drive every selection
  (layer, pooling, τ, γ, η₀). COCO-val (POPE/CHAIR/AMBER pool) is touched once, at the end.

**2. POES — Pullback Ontological Energy Steering (replaces OMP write-back).**
- `ξ_t = P(h_t)` (existing box/cone projection). Energy conditioned on the ABox:
  `E_O(ξ_t | A_I) = E_box(ξ_t, C_{e(t)}) + Σ_{D ∈ Disj*(C_{e(t)})} E_repel(ξ_t, D)
  + Σ_{D ⊒* C_{e(t)}} E_box(ξ_t, D)`, where `e(t)` is the entity the token attends to
  (argmax of entity-aware attention) and the sums run over `T_I`.
- Update `h'_t = h_t − η_t ∇_h E_O / (‖∇_h E_O‖ + ε)`, `η_t = η₀ · g_vis(e(t)) · g_unc(t)`,
  `g_vis` = router evidence of the entity's concept, `g_unc` = 1 − router abstain `p_t`.
  `∇_h E_O = J_Pᵀ ∇_ξ E_O` in closed form (P linear) — one small matvec, no autograd at
  inference. **No learned write-back matrix**: the correction direction is the pullback of
  the ontology energy, so permuting the T-Box permutes the energy and the direction.
- Trainable: `P`, `η₀`, gate MLPs. Geometry frozen from stage 1. Losses: task CE + span
  energy on true mention spans (v3.5 mention trie) + null; no legacy all-answer loss.

**3. Certified claim formation.**
- Entity-aware AGCA: κ (v3.7, with the declared-disjointness term) between the token's
  routed concept and each visual cell's entity concept, exact on `T_I`; text→visual
  attention bias ↑ for `⊑*`-compatible, ↓ for disjoint.
- S-CRD: decode state `S_t = (e_t, C_t, span-prefix)`; the mention trie forms assertions
  `C(e_t)` at span completion; penalty at the first token of a candidate span =
  `γ_O · E_O(C(e_t) | A_I)` (entity-scoped disjointness / subsumption) `+ γ_v · (τ − ê)⁺`
  (visual evidence deficit on `e_t`'s cells). Yes/no claims: parse `∃e: C(e)`, score
  `s(q) = ê(C) − λ E_O(∃e: C(e) | A_I)`, shift `l_yes += α s(q)`, `l_no −= α s(q)`.
- Certificate: v3.7 local exact ∧ visual evidence `ê(C, e) ≥ τ`; report CCR_assertion and
  CCR_generation. Independent check: an EL reasoner (owlready2/ELK) re-derives every
  certified entailment/refutation on a 200-assertion sample.
- AIS (axiom-intervention sensitivity): `T' = T − {α} + {α'}` (e.g. zebra ⊑ animal →
  zebra ⊑ vehicle), weights/image/prompt fixed; `AIS = Δ(dependent claims) / Δ(all)`.
  Shuffled ontology must fail it.

**Go/no-go gate before any 5-seed run (seed 0, dev splits).** (a) region-router presence
AUC ≥ 0.85 on grounding-dev (current lens 0.80, geometry 0.58); (b) real − shuffled ≥ 2 pts
on POPE-adv (dev-style queries) and CHAIR_s (dev captions); (c) AIS: ≥ 80% of prediction
changes on dependent claims, ≤ 10% on unrelated; (d) GQA-dev / MMMU within 1 pt of the
backbone; (e) CCR_assertion > 0 with reasoner agreement. Fail → fix the mechanism, not the
metric.

**Why.** Every earlier gain was capacity: the write-back `W_b` could reinterpret any
correction; CRD acted on single tokens; disjointness was applied at scene scope; the
visual signal was unsupervised. **Consequence.** Stage-2 retraining for every row of
Tables III–V; LAR2-era cells become the "v3 (pre-redesign)" reference; all AGCA-bearing
results predate the κ fix and are superseded.

## ADR-006 (2026-09-19) — Headline comparisons are backbone-matched

**Decision.** Every headline table (III, IV, ablations, efficiency) compares *methods* on
one backbone — Qwen2.5-VL-7B — evaluated on the same benchmark files, by the same harness,
with the same five seeds. Rows that are different backbones (LLaVA-1.5, LLaVA-NeXT,
InternVL2.5-8B, mPLUG-Owl3) are rendered in a separate reference block, are never marked
"best", and never enter Δ or significance computations. Cross-backbone claims are made only
in the generality table, where GROUND is applied to each backbone and compared with that
backbone's own baseline.

**Why.** A method row and a backbone row measure different things; "InternVL2.5 beats
GROUND on POPE-rand" compares a stronger backbone with a method on a weaker one. All six
compared methods (VCD, OPERA, SPIN, MR-MKG, KG/Ontology-RAG, post-hoc DL verifier) wrap
`VLM("qwen2_5_vl_7b")` in `ground/baselines/` and were run by the same harness.

**What this does not change.** R3/R4 stand: baselines run at their paper settings; a
matched-block loss is reported as a loss. "GROUND is best" is the target of legitimate
optimisation (ontology quality, claim path, DEV-selected inference settings, seeds), not a
rendering choice.

## ADR-007 (2026-10-02) — POES scale stays η = 0 after the E50 DEV sweep

Context: E50 swept the POES scale η ∈ {0, 0.25, 0.5, 1, 2} × trained η₀ on the deployed checkpoints (seeds 0–2),
DEV only (GQA-dev n=500, presence-dev n=600; Table XXVII, fig_sweeps).
Evidence: GQA-dev is flat (76.1 ± 1.4 at η=0 vs 76.3 / 75.9 / 75.9 / 76.1); presence-dev F1 rises from 93.1
(η=0, one seed) to 93.3 / 93.4 / 93.5 / 93.8 (3 seeds; sd 0.2–0.4), i.e. ≤ +0.7 F1 against a single-seed
reference. The test-side POES-on cells already in Table VII (`ground_gx23_poeson`, 3 seeds) show POPE-adv F1
88.0 vs 87.7 and CHAIR_s 34.3 vs 32.4 / OCR-in 42.7 vs 43.7, i.e. a caption cost. With η > 0 the identity fast
path is off, so every token runs the full OMP step (E43b: +91% FLOPs per token; E11 pre-fast-path 120 ms/token).
Decision: keep η = 0 (identity) in the deployed configuration; report the sweep as a sensitivity result, not as a
re-tuning. Re-opening this would require re-running the headline tables at the new η under R3/R5.

## ADR-008 (2026-10-03) — Conflict score corrected to the bounded entity-scoped maximum (G06)

Context: the paper's Eq. (7) defines conflict_t(C,e) as a maximum in [0,1]; the runtime summed thresholded
disjoint evidence over hierarchy-lifted labels (unbounded; Figures 3/7 showed 3.96–23). Decision: implement
Eq. (7) exactly (METHODOLOGY 4.2.6), keep the legacy sum only behind GROUND_CONFLICT_REDUCE=sum for provenance,
label corrected-runtime results `ground_gx23c`, never overwrite v4.2.5 cells, re-fit DEV-only parameters that
consumed the conflict feature (claim fusion) before any test re-run, and report both configurations.

Addendum (2026-10-03 08:40): the corrected conflict is ≤ 1, so the deployed γ_O = 1 (selected on DEV with the summed
score) no longer produces the S-CRD effect (DEV seed 1: OCR-in 29.5 vs 40.0). γ_O is re-selected on DEV only
(G06g4/8/16, 3 seeds, same criterion as §IV-F); E54 cells are reported at γ_O = 1 and at the DEV-selected value.

Addendum (2026-10-03 10:40) — DEV re-selection result (G06g*, captions DEV n=200, seeds 0–2, criterion of §IV-F:
OCR-in / OVC / CHAIR on DEV):

| config | CHAIR_s | CHAIR_i | OCR-in | OVC |
|---|---:|---:|---:|---:|
| legacy sum, γ_O=1 (v4.2.5 deployed) | 33.3 ± 2.8 | 17.2 | 40.8 ± 0.8 | 1.06 |
| Eq. 7 max, γ_O=1 | 34.2 ± 1.9 | 16.4 | 32.5 ± 2.6 | 1.31 |
| Eq. 7 max, γ_O=4 | 35.0 ± 1.3 | 17.1 | 42.5 ± 4.3 | 1.08 |
| Eq. 7 max, γ_O=8 | 31.8 ± 5.3 | 16.5 | 48.5 ± 3.3 | 0.88 |
| Eq. 7 max, γ_O=16 | 31.8 ± 2.0 | 18.8 | 48.7 ± 2.8 | 0.90 |

γ_O = 8 is selected (γ_O = 8 and 16 tie on OCR-in/CHAIR_s; γ_O = 8 has the lower OVC and CHAIR_i; both far above γ_O ≤ 4). Frozen corrected-method envs: `$GROUND_CKPT/gx23c_frozen_config_A.env`
(unchanged from A) and `gx23c_frozen_config_B.env` (= A + GROUND_SCRD=0.3,2,8). Test cells: `ground_gx23c` (γ_O=1,
deployed-weights corrected run) and `ground_gx23c8` (DEV re-selected), both reported in Table XXX. Test data were not
used for the selection.

## ADR-009 (2026-10-04) — Same-entity support and conflict in the existence claim (G07)

Finding: the deployed claim rule (v4.1.7 "image" mode, METHODOLOGY Eq. 22) is s = ê(C) − λ_c·min_k conflict(C, e_k).
ê(C) may come from the spatially unbound top-k-cell fallback (in 842 of 961 POPE claims of E24 the queried
concept has no ABox entity) and the minimum runs over ALL entities, so the term that is subtracted can be the
conflict of an entity that is not the witness. The paper's Eq. (14), s∃(C) = max_k [q(C|e_k) − λ_c conflict_t(C,e_k)]
with the empty-entity case 0, is same-entity by construction; and Figure 7 displayed per-entity conflicts of
non-witness entities (car ⊓ tree on a tree entity) as if they were the claim's conflict term.

Pre-registered decision rule (before any DEV run): the three rules — image (deployed), entity (E33: same entity +
pooled fallback), entity_strict (Eq. 14 verbatim) — are fitted and 2-fold cross-validated on the 600 presence-dev
questions with the corrected Eq. 7 conflict (`scripts/diag/claim_fusion.py`, λ_c ∈ {0, 0.5, 1}). The same-entity
rule `entity_strict` is adopted as the deployed claim rule unless its fused DEV accuracy is more than 0.5 pp below
the deployed rule at the best λ_c; otherwise `entity` is adopted under the same criterion; otherwise the deployed
rule is kept and the paper's Eq. (14) is rewritten to the rule actually deployed. In every case the regenerated
Figure 7 shows the witness entity, its own conflict, and marks conflicts of other entities as not used. Test data
are not consulted for the choice.

ADR-009 outcome (2026-10-04 03:55; `G07/claim_fusion_{image,entity,entity_strict}_dev`, 600 presence-dev, 2-fold CV,
corrected Eq. 7 conflict):

| rule | conflict fired | cross-entity term used | fused acc λ=0 / 0.5 / 1 | evidence-only |
|---|---:|---:|---|---:|
| image (deployed v4.1.7–4.2.6) | 31 | 31 of 31 | 94.50 / 94.33 / 94.33 | 90.83 |
| entity (E33, pooled fallback) | 189 | 136 | 94.33 / 93.67 / 93.67 | 90.67 |
| entity_strict (paper Eq. 14) | 189 | 0 | 94.00 / 93.50 / 93.50 | 84.00 |

In the deployed rule every firing of the conflict term was cross-entity (pooled evidence combined with the minimum
conflict over unrelated entities, e.g. banana vs trunk, person vs road in E24). entity_strict is 0.50 pp below the
deployed rule at the best λ_c — not more than 0.5 pp — so by the pre-registered rule it is **adopted** (v4.2.7,
method `ground_gx23s`). λ_c = 1 is kept by the 4.1.7 convention (the axiom channel stays open; DEV cost 0.5 pp vs
λ_c = 0, equal to the deployed rule's own λ_c = 1 cost of 0.17 pp). Fusion coefficients from the strict fit at λ_c = 1:
GROUND_FUSION=0.7005,0.8221,1.1399; GROUND_CLAIM_MODE=entity_strict (`gx23s_frozen_config_A.env`). Config-B (S-CRD)
cells are unaffected and remain `ground_gx23c8`. The paper's Eq. (14) now describes the deployed computation verbatim.
