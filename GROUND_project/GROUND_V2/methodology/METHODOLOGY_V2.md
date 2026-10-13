# GROUND V2 — Methodology (version 2.0, 2026-10-13)

This is the authoritative description of what the V2 system **does**.

- Formal definitions: `FORMAL_SEMANTICS_V2.md`.
- Proofs: `MATHEMATICAL_PROOFS_V2.md`.
- Pseudocode: `ALGORITHM_V2.md`.
- Differences from V1: `V1_V2_METHOD_COMPARISON.md`.

Every component below has exactly one implementation, under `GROUND_V2/code/ground_onto/`.

## 0. Systems

| System | Role in V2 | Trained? |
|---|---|---|
| **GROUND-ONTO V2** | Primary contribution: compile-then-verify answering under a user ontology | No (calibrator only: logistic regression on DEV leaf labels) |
| GROUND MLLM (V1, `gx23s`/`gx23c8`) | Secondary. It supplies the historical region-lens evidence and has its own diagnosed results (M10, `results/GROUND_BASELINE_GAP_ANALYSIS.md`) | Yes (V1, unchanged) |

## 1. Inputs and outputs

- **Inputs:** an image `I`, a user ontology `T_u` in the supported language (FORMAL_SEMANTICS Def. 1–2), and a query concept `Q`.
- **Output:** one of YES, NO, UNKNOWN or REJECTED, plus a certificate.

## 2. Layer 1 — visual evidence (cached per image × leaf × source × calibrator version)

1. **MLLM margin.**
   - The frozen MLLM is asked: "Is there a/an {c} in the image? Answer yes or no."
   - The image prefill is cached once; each leaf adds only the question tokens.
   - The margin is `m(c|I) = logsumexp(yes-token logits) − logsumexp(no-token logits)`.
2. **Detector.** OWLv2 max box score `d(c|I)` for the text query `c`.
3. **Calibrator A4.**
   - Pooled logistic `z0 = β·[m, d, 1]`.
   - Per-leaf correction `z_c = a_c z0 + b_c`, with an L2 penalty of 5.0. It is used only when a leaf has ≥ 3 DEV positives.
   - Probability `p = σ(z_c)`.
   - Fitted on DEV leaf labels only.
4. **Evidence variants.**
   - **Historical** results (o1, o2, WordNet, Open Images, LVIS, o1-Bool) use the V1 evidence: the margin fused with the trained GROUND region lens (`s_f = 0.7005·m + 0.8221·ê + 1.1399`).
   - **Confirmatory** results (Retail, Bool-V2) use **A4-plain**: the plain Qwen2.5-VL-7B margin + OWLv2. It is fitted on the historical DEV leaf labels and applied unchanged to the fresh images. It contains no trained GROUND component.

## 3. Layer 2 — leaf decisions

`δ(c, I) = T if p > τ_hi; F if p ≤ τ_lo; U otherwise, or if no evidence exists`.

- Missing operands of partial concepts are always `U`.
- `(τ_lo, τ_hi)` and the forced-answer policy for `U` (YES/NO) are selected on DEV by accuracy:
  - `τ_lo` comes from 25 quantiles (0.80–0.99) of DEV leaf probabilities;
  - `τ_hi` comes from {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1 − τ_lo}, with `τ_hi > τ_lo`;
  - ties are broken by first occurrence.
- `τ_lo = τ_hi = τ` is the unbanded rule. For flat concepts with complete evidence it equals V1's `max p > τ` (P2).

## 4. Layer 3 — compilation

- **Validating compiler.** It is memoised, and statuses are ok / partial / rejected (with a reason).
  - Object concepts compile to `L(Q)`, with `L(Q) = (∪ L(C_i) \ R) ∪ A`.
  - Scene concepts compile to leaf-level formulas.
- **Incremental update.** `Compiler.apply({"op": "set"|"delete", "concept", "definition"})` recompiles only the reverse-dependency closure of the edited concept and returns `(changed, affected)`. The result is identical to full recompilation (P10).

## 5. Layer 4 — one evaluation semantics

`val(f, δ)` is the exact three-valued value (supervaluation): `T` / `F` if every completion of the `U` leaves gives true / false, `U` otherwise. It is computed as follows:

1. strong-Kleene pass;
2. if the result is determinate, or the formula is unate, return it (P8c);
3. otherwise enumerate the `U` literals (≤ 16; above that, return the sound Kleene value).

The same function serves primary accuracy, missing evidence, sequential evaluation and certificates.

## 6. Certificates (`certificate.py`)

- **YES/NO.** A greedily minimised set `W` of leaf decisions (each with its score, source and threshold) such that every completion outside `W` gives the answer.
- **UNKNOWN.** The undetermined leaves and missing operands, plus two completions with different values.
- **REJECTED.** The compiler's reason.

Every certificate carries the ontology hash. `verify()` re-derives the formula from the **raw** definitions, without the compiler, and re-checks the certificate. It fails if any decision or definition was altered (P11).

## 7. Sequential evaluation

- Operands are visited in DEV-prevalence order.
- Disjunction short-circuits on `T`, conjunction on `F`.
- The exact check runs for non-unate formulas whose Kleene value is `U`.
- The result is identical to exhaustive evaluation (P5), and the number of leaf evaluations is `≤ |L(Q)|`.

## 8. Partial concepts (open vs closed reading)

- **Closed.** The user restricts the concept to its groundable members. Gold is computed from the exhaustive labels.
- **Open.** Unmapped members are external names, so the concept is partial. The answer is YES with a positive witness and UNKNOWN otherwise, never NO (P7).

## 9. Model selection and data use

- Every threshold, band, policy and calibrator is selected on DEV.
- The historical TESTs were examined in V1 and are labelled *historical*.
- The fresh val2014 TEST is confirmatory: the protocol was frozen before any output existed (`experiments/manifests/CONFIRMATORY_PROTOCOL.md`).

## Changelog

- **2.0 (2026-10-13).** First V2 specification. Relative to V1:
  - Boolean rule replaced by banded leaf decisions + exact value (P12: V1's rule is banded strong-Kleene with a symmetric band; it equals the exact value on unate formulas);
  - strict `> τ_hi` threshold everywhere;
  - compiler statuses with reasons;
  - partial concepts;
  - incremental compilation;
  - certificates;
  - A4-plain evidence for the confirmatory data.
