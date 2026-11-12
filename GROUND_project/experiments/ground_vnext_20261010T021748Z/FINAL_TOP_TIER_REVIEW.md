# Final top-tier review (critical, 2026-10-11)

Numbers come from the generated tables and JSON named in brackets. KG/Ontology-RAG is excluded from every table by author decision; its runs exist on disk.

## Verdict
The defensible paper is about ontology-controllable grounding: a multimodal model must obey a user ontology it could not have learned.
On that task the evidence is strong, consistent and statistically clean. On the classic hallucination and reasoning benchmarks, GROUND is not the strongest method.

## Novelty — 6/10
- **What is new.** The ontology is compiled by entailment into grounded leaves, and the image is queried once per leaf. The backbone never interprets the ontology.
- **What it shows.** The design beats every prompt-based and LLM-compiled way of injecting an ontology. On redefinitions, prior conflicts and misleading names it wins by 7 to 38 points.
- **Weakness.** The mechanism is simple: a set closure plus a max over verifier scores. Reviewers will call it "obvious in hindsight". The paper must sell the capability and the failure analysis of current interfaces, not the algorithm.

## Mathematical correctness — 7/10
- **Exactness.** The decision rule is exact with respect to the user ontology given the leaf decisions. The supported fragment (union, remove, add over leaves) is stated.
- **Compiler check.** The closure compiler matches the stored compilations exactly on both ontologies [SCALING.json correctness].
- **Spec mismatches.** The legacy GROUND method sections had 21 spec/code discrepancies. They are now recorded in METHODOLOGY.md §E, and the final LaTeX follows the code.

## Architectural originality — 5/10
- **Trained modules contribute little to GROUND-ONTO.** Verify-only matches the fused variant on Qwen, and plain LLaVA and InternVL work without GROUND training [GENERALITY.json].
- **Implication.** The contribution is the interface, not the trained GROUND modules.
- **Standard-benchmark nulls.** AGCA is inert, S-CRD has mixed effects, the cones are saturated and the T-Box barely affects standard benchmarks [fig_I2_standard_coverage].

## Experimental rigor — 8/10
- **Protocol.** OntoControl uses two independently generated ontologies and 300 untouched TEST images. Thresholds are fitted on DEV only, and there are 5 Stage-II seeds.
- **Breadth.** Three backbones, a shuffled control and dose-response curves for corruption, coverage and evidence noise are included.
- **Further controls.** It also covers object-size strata and a lexical-ambiguity variant.
- **Lexical result.** Misleading names drop B1-compiled from 90.0 to 57.2 (o1) and from 90.7 to 57.3 (o2). B2 drops from 87.0 to 57.4 and from 88.1 to 69.5. GROUND-ONTO is unchanged at 95.5 and 93.2 by construction [LEXICAL.json].
- **Standard benchmarks.** All tables are regenerated from runs, with 5 seeds for headline rows.
- **Weak spots.**
  - The routing table has 3 seeds on the v4.2.5 runtime.
  - The geometry variants have seed 0 only.
  - The ablation table mixes runtime versions, with labels.

## Statistical validity — 8/10
- **OntoControl.** Paired image-clustered bootstrap with B = 10,000, Holm over 48 comparisons. All 48 favour GROUND-ONTO [statistics/FINAL_STATISTICAL_ANALYSIS.md].
- **Standard benchmarks.** The Table 13 family uses B = 10,000 with Holm over 70.
- **Caveat.** Seed SDs on OntoControl are tiny because evidence is dominated by the frozen backbone. They show stability, not training robustness.

## Baseline fairness — 6/10
- **Fair by construction.** Every comparison uses the same backbone (Protocol A) or is a labelled native model (Protocol B). B2 receives the same grounded evidence as GROUND-ONTO.
- **Dropped baseline.** Removing KG/Ontology-RAG, the closest ontology baseline, will be questioned. A reviewer can ask for it; its runs exist.
- **Reused compilation.** LLM compilation on LLaVA and InternVL reuses the Qwen-compiled lists.
- **InternVL setting.** InternVL uses one 448-pixel tile for every method.

## Reproducibility — 8/10
- **Generated end to end.** Every table and figure is produced by scripts from run outputs (scripts/generate_all_paper_artifacts.py, README_REPRODUCE.md).
- **Code state.** The code is committed on branch vnext, and pytest passes 153 tests.
- **Untraceable runs.** verify_results.py reports 22 errors, all in runs that feed no table.

## Efficiency — 7/10
- **Decode cost.** GROUND decodes at 29.4 ms/token (config A) and 35.5 ms/token (config B), against 25.1 for the backbone, 50.0 for VCD and 66.1 for OPERA [efficiency.tex].
- **GROUND-ONTO.** Compiling a 100,000-category ontology takes 0.79 s, and each decision takes 3.4 µs. Leaf evidence takes 6.3–14.1 s per image for 80 leaves on shared cards and is reused across ontologies.
- **Pending.** Allocated-versus-reserved VRAM re-profiling (VNEF2) is waiting for an idle GPU.

## Related-work differentiation — 6/10
- **Contrast to draw.** The paper must contrast VisProg and ViperGPT (LLM program synthesis), KG/ontology RAG, MR-MKG, post-hoc verifiers and open-vocabulary detection with user taxonomies.
- **Novelty check.** A literature search has not been redone this session. The earlier novelty audit (NOVELTY_AUDIT.md) is the reference.

## Venue fit — 6/10
- **Best fit.** A capability, benchmark and analysis paper fits EMNLP/ACL Findings, NAACL, or a CVPR/ICCV workshop or main track if the benchmark is extended.
- **Main-track risk.** For NeurIPS/ICML main track, novelty is the risk.

## Remaining limitations
1. **Standard-benchmark losses.** GROUND loses CHAIR to OPERA, AMBER to VTI and MMHal to ASD/AOD. A-OKVQA, OK-VQA and ScienceQA are at parity or slightly below.
2. **Self-built benchmark.** OntoControl and its ontologies were generated by us. A third-party ontology or human-written ontologies would strengthen external validity.
3. **Limited fragment.** Relations, attributes and counting are outside the supported fragment.
4. **Depth prediction not supported.** GROUND-ONTO's lead does not grow with depth.
5. **Open efficiency item.** VNEF2 allocated-versus-reserved VRAM is still pending.
6. **Dropped baseline.** KG/Ontology-RAG removal must be justified in the paper or the method reinstated.

## Overall top-tier readiness — 6/10 as reframed; 3/10 if the paper keeps claiming state-of-the-art hallucination reduction
