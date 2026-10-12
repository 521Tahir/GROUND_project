# CHANGELOG — GROUND V1 (NAACL revision)

## 2026-10-12
### Framing
- The paper is re-titled and re-framed around **ontology-conditioned grounding** with a compile-then-verify interface. The previous "definition-induced hallucination" (DIH) wording is replaced by three separated error notions: ontology error, prior-consistent error (observational) and name-attributable change (interventional).
- The paper no longer claims an accuracy advantage over strong prompted compilers. After the parser fix below, B2-32B-CoT with identical evidence is tied on o1, o2 and Open Images.
- GROUND-ONTO is the primary contribution. The trained GROUND MLLM is reported separately (§8.3) and is shown not to be needed for the OntoControl results.
- No appendix; all material is in the main paper (sections 01–15).

### Method (GROUND-ONTO V1)
- Validating compiler for fragment F, with status OK, PARTIAL or INVALID (`code/v1_fragment_compiler.py`).
- Calibrated two-source leaf evidence: MLLM fused score plus OWLv2, per-leaf offsets on a pooled DEV logistic model. Selected on DEV among A0–A4 (`code/v1_aggregation.py`).
- Three-valued decision: YES with a witness, NO only with full scored coverage, otherwise UNKNOWN.
- Sequential certified-positive evaluation. Its answers are identical to exhaustive evaluation (P5).
- Propositions P1–P7 with proofs (`methodology/THEORETICAL_RESULTS.md`).

### Benchmarks
- New: Open Images V4 hierarchy split (external; 21 categories; built after the design freeze).
- New: neutral renaming control (`_neu`, `_o2_neu`).
- New: four rule-wording variants of o1 (para, shuf, verbose, neg).

### Baselines
- New: direct multimodal CoT (Qwen2.5-VL-7B, Qwen2.5-VL-32B 4-bit) on pre-registered 800-question subsets.
- New: Qwen2.5-VL-32B in context (B0/B1/B1-c) on the same subsets.
- B2 compilers are now also scored with the V1 evidence, so they receive the same evidence as GROUND-ONTO.

### Harness fix (affects baselines only; discovered after seeing GROUND-ONTO scores)
- The B2 compile parser matched multi-word COCO classes by their last word ("teddy bear" → "bear", "hot dog" → "dog"). It now matches the longest name first, with masking.
- All stored compiler outputs were re-parsed from their saved raw text; originals are preserved in `ontocontrol/_superseded_parser_v1/`. Every analysis and table was re-run.
- Effect: the baselines rise. For example, B2-32B-CoT compiles 20 → 25 of 29 o1 categories exactly and 19 → 21 of 21 Open Images categories. Logged in `docs/HARNESS_CHANGELOG.md` of the vNext code tree.

### Instrumentation (no semantic change)
- `oc_llm_compile.py` records per-category generation seconds, tokens and model-load time.
- `oc_baselines.py` records per-call wall seconds.
- `oc_baselines.py` has a pre-registered subset option (`OC_SUBSET`).

### Audits
- Provenance, leakage (ids + SHA-1 bytes), baseline fairness and reproducibility documents are under `analysis/`.
- Leakage sensitivity is now produced by a saved script (`code/v1_leakage_sensitivity.py`). The earlier inline computation has been replaced.

### Corrections made during V1 (wording)
- The "no ranking changes" leakage claim is corrected: two orderings within 0.1 points swap on o2.
- The adaptive-verification saving range is corrected to 32–35%.

### After the preliminary independent review (same day)
The review is in reviews/V1_NAACL_REVIEW_preliminary.md and scored the draft 2/5. Changes made in response:
- **Proposition 1:** leaf disjointness added to fragment F, and the proof rewritten (the previous proof was invalid under open-world semantics). Proposition 4 now has a proof.
- **Statistics:** a two-way (image × category) bootstrap and a TOST equivalence test vs B2-32B-CoT (`code/v1_equivalence.py`). The "tied" wording is replaced with equivalence statements.
- **New experiments:**
  - an instruction-strengthened in-context prompt (`OC_STRONG`);
  - renaming draws, including misleading-present names (`build_lexical.py` `OC_LEX_DRAW`/present);
  - the scene-level Boolean fragment and benchmark;
  - the compiler stress set (deep, inherited removals, invalid, OOV);
  - selective second-source verification;
  - a matched-coverage abstainer;
  - class-conditional ECE;
  - sequential evaluation with A4.
- **Harness:** a Bool formula normaliser for all compilers (LaTeX/code fences/escapes), and a 32B-CoT 2,400-token re-run. Each step raised the baseline.
- **Text:**
  - Overclaims removed: properties shared by the B2 pipeline are no longer attributed to compilation.
  - The decomposition effect is acknowledged as the source of most of the in-context gap.
  - E3 is renamed "random label-flip noise".
  - The legacy OCR metric is disclosed, and the risk-coverage non-monotonicity on o2 is stated.
  - Earlier-draft self-references are removed from the body; internal labels in the reused GROUND tables (configuration and runtime versions, GROUND-TL) are explained in the text.
  - "Pre-registered" is replaced by "fixed in advance".
