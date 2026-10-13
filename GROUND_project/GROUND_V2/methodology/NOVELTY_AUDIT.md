# Novelty audit — GROUND-ONTO V2 against the closest prior work (Agent C)

**Rule followed:** we do not claim any of the following as new: deterministic reasoning, Boolean or three-valued logic, calibration, subclass aggregation, short-circuiting, or abstention. Each is a known technique. A claim is listed only if a V2 experiment tests it.

## 1. What prior methods do (verified capabilities)

| Method | Ontology / definition input | Who interprets it | Visual decision | Unknown / abstention | Certificates | Ontology change | Relation to GROUND-ONTO |
|---|---|---|---|---|---|---|---|
| NS-VQA (Yi et al., 2018) | none (fixed DSL) | learned program generator | symbolic executor over a parsed scene | no | program trace | no | shares "symbolic execution over perception"; no user ontology |
| VisProg (Gupta & Kembhavi, 2023) | instructions in natural language | LLM writes a program | calls vision modules | no | program + intermediate outputs | re-prompt | our B2 baselines are this paradigm for ontology queries |
| ViperGPT (Surís et al., 2023) | query only | LLM (Codex) writes Python | calls vision APIs | no | program | re-prompt | same paradigm as B2 |
| Logic-LM (Pan et al., 2023) | natural-language problem | LLM translates to a solver language | symbolic solver (text-only) | solver error handling only | solver output | re-prompt | text-only; same "LLM compiles, solver executes" split as B2 |
| CHiLS (Novack et al., 2023) | class names (+ optional hierarchy) | LLM generates subclasses, or a given hierarchy | CLIP scores, max over subclasses × superclass reweighting | no | no | no | closest mechanism (max over sub-labels); faithfully adapted as a V2 baseline (name-only and hierarchy variants) |
| Description-based classification (Menon & Vondrick, 2023; CuPL, Pratt et al., 2023) | LLM-generated descriptions of *familiar* classes | LLM | CLIP over descriptions | no | descriptors | no | uses the model's prior; we test definitions that contradict it |
| Ontology / graph-RAG (e.g. OG-RAG, Sharma et al., 2025; GraphRAG) | retrieved ontology/graph text | the (M)LLM reads it in context | the MLLM itself | no | retrieved context | re-retrieve | our B1 / B1-c with oracle retrieval |
| Selective prediction (Geifman & El-Yaniv, 2017); conformal risk control (Angelopoulos et al., 2024) | – | – | any classifier | confidence-based abstention with guarantees under exchangeability | no | no | our UNKNOWN is *coverage-based*, not confidence-based; confidence abstention is compared at matched coverage |
| Incremental DL reasoning (e.g. ELK, Kazakov & Klinov, 2013) | OWL EL ontologies | DL reasoner | none (no perception) | – | justifications | **yes**: incremental classification | our incremental compiler applies the same idea to a much smaller fragment; we do not claim incremental reasoning as new |
| Proof-carrying code (Necula, 1997) | – | – | – | – | checkable certificates | – | the inspiration for "certificate + independent verifier"; our verifier checks entailment of the answer from leaf decisions, not code safety |

## 2. What V1 already had
- Compile-then-verify with max aggregation.
- DEV calibration.
- UNKNOWN for missing coverage (flat concepts only).
- Sequential evaluation.
- Renaming intervention.
- Equivalence analysis against a 32B compiler.

## 3. V2 contributions that are genuinely different (each tied to evidence)

| # | Contribution | Why it is not the same as prior work | Evidence (V2) |
|---|---|---|---|
| C1 | **Single, verified decision semantics for user ontologies under uncertain and missing evidence.** It covers banded three-valued leaf decisions, exact (supervaluation) evaluation, Kleene completeness for unate formulas, and the Gödel-threshold ⇔ banded-Kleene equivalence (P12). | The individual pieces are known. The contribution is the *specification and proof* that V1's two incompatible rules (fuzzy scoring, crisp missing evidence) are one family; that Kleene is exact exactly on unate formulas; and that the system therefore never asserts NO without evidence for every relevant leaf. Prior visual program/CHiLS pipelines have no notion of undetermined evidence. | MATHEMATICAL_PROOFS_V2 P2–P8, P12; 15 property tests (14 + 1 added after review); `m3_semantics.json` (fuzzy = banded Kleene on 1,974/1,974 questions; crisp vs fuzzy cost) |
| C2 | **Answer certificates with an independent verifier.** | Visual programs return traces, but nothing checks that the final answer is *entailed* by the ontology version and the evidence. Our verifier re-derives the formula from the raw definitions and is tamper-evident. | P11; `test_certificates_sound_and_tamper_evident`; held-out certificate statistics |
| C3 | **Versioned ontology changes with evidence reuse.** Incremental recompilation is proved equal to full recompilation, and cached leaf decisions are keyed by evidence, not ontology. | Incremental DL reasoning exists, but not coupled to *cached visual evidence*. Prompted compilers (VisProg / B2) must re-run on every change; we measure the fair incremental LLM alternative. | P10; edit streams (4 ontologies × 30 edits); `edits.json` |
| C4 | **External, independently authored ontology and a fresh confirmatory image set** (Google Product Taxonomy on val2014), plus an independent Boolean formula population with held-out templates. | V1 used generated ontologies and mapped hierarchies only. | `heldout.json`; CONFIRMATORY_PROTOCOL (frozen before results) |
| C5 | **Measured comparison of what a strong compiler gets wrong**: silent lists for invalid definitions, omissions, formula errors. | Prior work evaluates final accuracy only. | `stress.json`, `bool.json`, held-out compiler correctness |

## 4. Not claimed
- That GROUND-ONTO is more accurate than a 32B chain-of-thought compiler on flat member-list definitions. It is not (equivalence analysis).
- Any guarantee that leaf decisions are visually correct.
- Any distribution-free risk guarantee: no conformal method is used for the main results.

## 5. Disposition of the candidate contributions (V2 file §3.3–3.7)

| Candidate | Decision | Reason (evidence) |
|---|---|---|
| A. Proof-carrying ontology-grounded decisions | **Kept → C2** | Certificates (minimal witness set, or two disagreeing completions for UNKNOWN) and an independent verifier that re-derives the formula from raw definitions. Soundness is proved (P11). Tamper-evidence is tested (`test_certificates_sound_and_tamper_evident`). |
| B. Risk-aware verification | **Narrowed → part of C1** | The banded three-valued rule gives selective answers. On o1-Bool, 95.14% of questions are determinate, with 94.62% accuracy on them (`m3_semantics.json`). The V1 risk–coverage curve is in `aggregation.json`. *No* distribution-free risk guarantee is claimed: conformal risk control was not used for the main results, so B is not presented as a separate contribution. |
| C. Incremental ontology change with evidence reuse | **Kept → C3** | P10 is proved and tested (incremental = full). Edit streams on o1, o2, WordNet and Retail: on average only 1.5–2.9 concepts are recompiled per edit, and 1–9 new leaf queries are needed over 30 edits (`edits.json`). The comparison against fair incremental LLM recompilation is job V2E. |
| D. Adaptive evidence acquisition | **Not a separate contribution** | Two V1 mechanisms already cover it, and both are reported as properties rather than novelty: (i) sequential evaluation, proved exact (P5), which visits ≤ \|L(Q)\| leaves; (ii) a selective detector call (`selective.json`: on o1, calling OWLv2 for 51.7% of images gives 96.24 vs 95.93 for always calling it). No learned acquisition policy was built. Whether one could pay off depends on the per-leaf share of end-to-end cost, measured in `COST_MEASURED.json` (job V2COST); see COST_ANALYSIS.md. |
