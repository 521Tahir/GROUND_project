# GROUND V1 — methodology (version V1.0, 2026-10-12)

Companion documents: FORMAL_DEFINITIONS.md (objects, fragment F, error notions), THEORETICAL_RESULTS.md (P1–P7), ALGORITHM_SPECIFICATION.md
(pseudocode and DEV selection), NOVELTY_COMPARISON.md (claims and non-claims).

## 1. Two systems, one primary identity (W8)

| | **GROUND-ONTO (primary contribution of V1)** | **GROUND (trained MLLM; supporting component)** |
|---|---|---|
| What it is | Compile-then-verify interface: a user T-Box in fragment F is compiled to leaf sets; per-leaf visual evidence is cached once per image; answers are a calibrated max over the compiled leaves with three-valued semantics | Frozen Qwen2.5-VL-7B with trained region lens / image-ABox, claim fusion and S-CRD (checkpoints gx23_s0–4, v4.2.7) |
| Trained? | No training. DEV-fitted calibrators (logistic, 3 parameters per leaf with pooled shrinkage) and a threshold | Region lens/ABox heads trained (5 seeds) |
| Role in V1 | All OntoControl results, the W1/W4/W5/W6/W7/W10 analyses | Supplies the region-lens evidence term ê(c) in the fused leaf score. Its standard-benchmark results (POPE/CHAIR/AMBER) are reported separately and are not claimed as ontology effects |
| Ablation that separates them | plain-Qwen verify-only (no GROUND evidence): 95.1 / 92.4 / 93.9 on o1 / o2 / WordNet vs 95.0 / 92.6 / 94.2 with GROUND evidence | – |

Conclusion recorded for W8: the controllability results are a property of GROUND-ONTO's interface. They do **not** depend on the trained GROUND
modules (the plain-Qwen ablation is within ±0.3 pt). The trained GROUND improvement track (Stage 6 of the revision plan) was not pursued,
because no DEV ablation identified a component of trained GROUND that changes OntoControl accuracy (NOVELTY_ANALYSIS, vNext). Retraining would
consume GPU time without a hypothesis.

## 2. Task and evaluation target
Given `(I, Q, T_u)`, output `y_T(Q,I)` (FORMAL_DEFINITIONS.md), or UNKNOWN when (A1) fails. Accuracy is measured against the exhaustive COCO
gold (LVIS: federated-verified leaves).

## 3. Method (V1 changes are marked ★)
1. **Compile** `T_u` with the fragment-F compiler (exact; P1). ★ Validation: cycles, contradictory edits, edits outside V and unsupported
   operators are rejected as INVALID; undefined operands make the concept PARTIAL.
2. **Leaf evidence** per image, computed once and shared across ontologies: the fused MLLM margin `s(c)`, plus ★ the OWLv2 detector score `d(c)`.
3. ★ **Calibration (A4)**: `p(c) = σ(w_c·[s, d, 1])` with per-leaf offsets on a pooled DEV model (L2 shrinkage). It is fitted on 150 DEV images
   × 80 leaves. TEST leaf ECE is 0.004.
4. **Aggregate**: `max_{c∈L(Q)} p(c) > τ` (τ from DEV). The noisy-OR (A2) and set-size-aware threshold (A3) alternatives were evaluated and **not**
   selected on DEV. Leaf false positives are positively dependent within an image (dispersion 1.39), so independence-based aggregation
   is not justified.
5. ★ **Three-valued answer**: YES if some compiled leaf is certified positive; NO only if the concept is fully compiled and every leaf is
   scored and below τ; otherwise UNKNOWN. An optional DEV-chosen abstention band gives a risk–coverage curve.
6. ★ **Sequential evaluation**: leaves are visited in DEV-prevalence order, and evaluation stops at the first certified positive. The answers are identical to
   exhaustive evaluation (P5), with 32–35% fewer leaf queries.

## 4. Baselines (all receive the same leaf vocabulary; the strongest use the same evidence)
B0 no definition (prior probe) · B1 rules in context (KG/Ontology-RAG with oracle retrieval) · B1-c member list in context · B2 LLM compile
(Qwen2.5-VL-7B, Qwen2.5-32B, Qwen2.5-32B with CoT and self-check) + the *same* leaf evidence and decision rule · ★ direct multimodal CoT
(Qwen2.5-VL-7B and Qwen2.5-VL-32B, on pre-registered 800-question subsets) · ★ Qwen2.5-VL-32B in-context · OWLv2 detector-only · plain-Qwen
verify-only.

## 5. Protocol
DEV (150 images) for every fitted quantity and every selection; TEST (300 images; LVIS: 300 val2017 images) is reported once. Statistics:
image-clustered paired bootstrap (10,000 resamples), exact McNemar, Holm correction over the pre-declared non-trivial family. Five
evidence seeds (gx23_s0–4) for GROUND-evidence rows; baselines are deterministic (greedy) single runs.

## Changelog
- V1.0 (2026-10-12): calibrated two-source aggregation (A4, DEV-selected); validated fragment compiler with INVALID/PARTIAL; three-valued
  answers; sequential certified-positive evaluation; formal error taxonomy (ontology / prior-consistent / name-attributable); new baselines
  (direct multimodal CoT, VL-32B); external Open Images hierarchy; neutral renaming control; rule-style variants.
- V1.1 (2026-10-12, after the preliminary review):
  - **Fragment F:** pairwise leaf disjointness is now an explicit axiom, needed for P1 under open-world semantics.
  - **Scene-level Boolean layer F_B:** has(C), not, and, or, scene refs, acyclic.
    - Compilation substitutes compiled leaf sets.
    - Decisions use min/max (Gödel) scoring of calibrated leaf probabilities with one DEV threshold.
    - Missing evidence is handled by Kleene three-valued evaluation.
  - **Selective second source (optional):** answer with the MLLM-only A1 rule; run the detector on an image only if a query has a leaf within ±δ of τ1 (δ from DEV).
