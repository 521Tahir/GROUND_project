# Responsible NLP checklist — draft answers for the GROUND V3 submission (authors must confirm before transferring to the ARR form)

**A. For every submission**
- A1. Limitations described? **Yes**, section "Limitations" after the conclusion (language fragment, vocabulary, ontology sources, perception not certified, band as an operating point, baselines/quantisation, heuristic acquisition, cost, data overlap).
- A2. Potential risks discussed? **Yes**, "Ethical Considerations": harmful definitions are followed exactly; ontologies need review; no concept over attributes of people.
- A3. Abstract and introduction summarise the claims? **Yes**; negative findings are stated in the abstract.

**B. Scientific artifacts** — **Yes.**
- B1. Creators cited: COCO, Google Product Taxonomy, WordNet, Open Images (hierarchy, historical benchmarks), Qwen2.5-VL, Qwen2.5, OWLv2, PySAT/CaDiCaL, Z3.
- B2. Licences: COCO annotations CC BY 4.0, images under Flickr terms; taxonomy releases are public files used unmodified; models and solvers under their released licences.
- B3. Intended use: research evaluation only; released benchmarks (PartialMix, Bool-V3) are for research.
- B4. Personal/offensive content: COCO images contain people; no person attributes are modelled; no personal data collected.
- B5. Documentation: Appendix "Benchmark Construction" (domains, English category names, generation templates, gold derivation, verification).
- B6. Split statistics: images (200 DEV / 400 TEST), questions and concepts per split are given in §4 and the appendix.

**C. Computational experiments** — **Yes.**
- C1. Model sizes (7B bf16; 32B 4-bit NF4), two shared 48 GB A6000 GPUs, measured costs (§5.6, appendix).
- C2. Every band, threshold and policy chosen on DEV; grids stated (appendix "Protocol"); greedy decoding; token budgets (1,024 direct CoT; 2,400 compiler CoT).
- C3. 95% bootstrap intervals over images × concepts; one-sided bootstrap tests with Holm over the five pre-registered hypotheses; post-hoc analyses labelled.
- C4. Packages: PyTorch, transformers, bitsandbytes, PySAT (CaDiCaL 1.5.3), z3-solver, numpy, matplotlib; versions in run manifests.

**D. Human annotators / subjects** — **No.** Gold labels derive from COCO annotations via the compiled ontology; no user study (stated as a limitation).

**E. AI assistants** — **Yes**: an AI coding assistant was used for code and drafting under the authors' direction; all numbers are generated from program outputs by scripts. *(Authors must confirm.)*
