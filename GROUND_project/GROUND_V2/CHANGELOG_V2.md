# GROUND V2 — changelog

All dates are 2026-10-12/13 (UTC). Commits are in this repository (`GROUND_V2/`) and in the vNext worktree (`scripts/vnext/`, `docs/HARNESS_CHANGELOG.md`).

## Method (GROUND-ONTO V2; methodology/METHODOLOGY_V2.md, version 2.0)
- **One decision semantics.** Banded three-valued leaf decisions followed by the exact (supervaluation) value. Strong Kleene is used when exact (unate formulas); otherwise up to 16 undetermined leaves are enumerated. V1's fuzzy Boolean rule is proved to be a special case (P12).
- **Compiler statuses.** ok / partial / rejected, with reasons, in the single code path. "Rejected" means outside the fragment, not inconsistent.
- **Partial concepts.** External names make a concept partial; the open reading never answers NO.
- **Incremental recompilation** over the reverse-dependency closure (P10). Cached evidence is reused across ontology versions.
- **Certificates.** A minimal witness, or two disagreeing completions, checked by an independent verifier that works from the raw definitions (P11).
- **Thresholds.** Strict `> τ_hi` everywhere.
- **Confirmatory evidence.** A4-plain: plain MLLM margin + OWLv2, with no trained component.

## Theory (methodology/MATHEMATICAL_PROOFS_V2.md)
- P1–P8 corrected to match the code: exact compilation with A0, partial and rejected cases; conditional conformance; renaming invariance; P4 split into three statements; sequential exactness; Fréchet/Boole bounds; UNKNOWN semantics; Boolean soundness and unate completeness.
- New: P10 (incremental compilation), P11 (certificate soundness), P12 (Gödel threshold = banded Kleene).
- Complexity is now stated with the output term.
- The 15 property tests pass (one added after review: the verifier checks scores against bands).

## Experiments (V2 GPU jobs, queue `vn89`, GPUs 8 and 9 only)
| Job | Purpose | Script |
|---|---|---|
| V1VDRx, V1VDRxlex | VL-32B direct-CoT outputs truncated at 320 tokens, re-generated with 1,024 (M4) | oc_direct_cot.py (OC_RETRY_TRUNC) |
| V1Vxoi, V1VDxoi | VL-32B in context and direct CoT on Open Images (M4) | oc_baselines.py, oc_direct_cot.py |
| V2L, V2W | Fresh-image evidence: plain 7B margins (80 leaves, stage timings) and OWLv2 | oc_v2_leaves.py, oc_owl.py |
| V2Br, V2Bb | B0/B1/B1-c on Retail and Bool-V2 | oc_baselines.py, oc_bool_gpu.py |
| V2Cr/Gr/Tr, V2Cb/Gb/Tb | B2 compilers (7B, 32B, 32B-CoT) on Retail and Bool-V2 | oc_llm_compile.py, oc_bool_gpu.py |
| V2Dr, V2Db | Direct CoT 7B on Retail and Bool-V2 (1,024 tokens) | oc_direct_cot.py, oc_bool_gpu.py |
| V2CH | CHiLS-style name-only subclasses (32B) | oc_chils_subclasses.py |
| V2E | Fair incremental 32B-CoT recompilation over edit streams | oc_v2_edit_compile.py |
| V2COST | Measured end-to-end workloads (7B; VL-32B with prefill) | oc_v2_cost_measure.py |

## New data (ontocontrol/v2/)
- **Fresh images.** 600 val2014 images (200 DEV / 400 TEST). They exclude the CHAIR/POPE images and every OntoControl image; 5 LVIS-overlap images are dropped in the analysis.
- **Retail.** The Google Product Taxonomy (3 versions) mapped to COCO through LVIS synonyms: 25 concepts.
- **Bool-V2.** 64 scene concepts; TEST templates are never seen on DEV.
- **Edit streams.** 30 edits each for o1, o2, WordNet and Retail.

## Analyses (code/evaluation/)
- **Semantics and calibration:**
  - `v2_m3_semantics.py`: M3;
  - `v2_m7_calibration.py`: M7;
  - `v2_ablation.py`: component replacement.
- **Baselines:**
  - `v2_m4_directcot.py`: M4 completion audit;
  - `v2_rerun_v1_with_retries.py`: V1 tables affected by the retries, written to the V2 directory;
  - `v2_chils.py`: CHiLS, historical.
- **Confirmatory evaluation:**
  - `v2_heldout.py`: confirmatory; H1–H3 with Holm; TOST; CHiLS on Retail; H3;
  - `v2_edits.py`: edit streams;
  - `v2_certificates.py`: certificates at scale.
- **Checks and audits:**
  - `v2_gold_check.py`: gold equals the compiled ontology for every question of every benchmark;
  - `v2_leakage.py`: leakage.
- **Generators:**
  - `v2_render_docs.py`, `v2_build_numbers.py`, `v2_build_v1_tables.py`, `v2_make_figures.py`;
  - `verify_v2_numbers.py`;
  - `build_artifact.py`.

## Harness and data corrections (all methods; docs/HARNESS_CHANGELOG.md)
1. **Direct-CoT truncation.** Found after GROUND-ONTO's scores were seen. Truncated outputs were re-generated with 1,024 tokens. This helps baselines only.
2. **Bool-V2 operand definitions.** Five names shared by o2 and WordNet had the WordNet definition in the shipped file but the o2 definition in the gold labels. Fixed before any job read the file. A gold-consistency guard was added.
3. **Fresh-image exclusion gap.** Five images also occur in the V1 LVIS split (COCO 2017 keeps the 2014 ids). They are dropped for every method.
4. **`oc_bool_gpu.py` vocabulary path.** The script crashed at start-up, so there was no output. The jobs were re-queued.
5. **`v2_heldout.py`.** The `LEAVES_` ordering bug was found in a dry run on random evidence, before any real output.

## Protocol
- `experiments/manifests/CONFIRMATORY_PROTOCOL.md` was frozen in commit efd908f.
- Errata were appended for the counting slip, the LVIS overlap and the Bool-V2 definitions, and for the CHiLS/H3/Holm code, which was added before any output existed.
- One early aggregate exposure is logged: a single edit-stream accuracy computed on partial evidence.
