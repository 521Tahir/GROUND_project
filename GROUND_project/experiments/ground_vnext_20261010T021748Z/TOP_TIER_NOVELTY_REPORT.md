# Top-tier novelty report — GROUND vNext (2026-10-10)

Every number below is read from a result file named in brackets. KG/Ontology-RAG is excluded from all tables by author decision (runs retained).

## Central novelty (one sentence)
GROUND-ONTO turns a user-supplied description-logic ontology into a decision procedure over cached, grounded leaf evidence. The model then obeys ontologies it never saw, including ones that contradict world knowledge, and needs no retraining or further visual passes per ontology.

## Architecture novelty
- **The ontology is the decision structure, not prompt text.** The reasoner compiles each queried concept into its set of groundable leaves before the image is seen.
- **The image is queried once per leaf, and that evidence is reused across all ontologies.** The leaf evidence fuses the backbone's yes/no margin with GROUND's image-ABox evidence.
- **Unlike prompt-based baselines, the backbone never interprets the ontology.** So a redefinition cannot be overridden by the backbone's prior.

## Mathematical novelty (modest, stated honestly)
- **Entailment-defined extension.** A query concept's grounded extension is defined by entailment over the user ontology. The decision is a max over leaf scores against one threshold fitted on development images.
- **What is exact.** Conformance is exact with respect to the ontology given the leaf decisions. All errors are attributable to leaf grounding.
- **What is not new.** The decomposition itself is simple. The contribution is the architecture and the capability it enables, not new mathematics.

## Differences from the closest methods
1. **VisProg / ViperGPT (LLM program synthesis).** These compile with an LLM. Our same-evidence LLM-compiled baseline (B2) shows that LLM compilation fails on redefinitions. On ontology 1 it gets 63.6% on prior-conflict questions versus 93.2% for GROUND-ONTO [ontocontrol/FIVE_SEED_RESULTS.json].
2. **KG/Ontology-RAG (rules in context).** The backbone must apply the rules itself. This method is excluded from the paper tables by author decision.
3. **MR-MKG (multimodal KG adapters).** It learns from a fixed KG, so it cannot adopt a new ontology at test time.
4. **Post-hoc DL verifiers.** They check outputs after generation but do not define the decision.
5. **VCD, OPERA and VTI (decoding-time hallucination control).** They have no ontology interface.

## Why it is not simple module integration
The behaviour that matters is obeying an altered ontology. The LLM-compiled and member-list-in-context baselines receive the same evidence or the same member lists, yet they fail. A rules-in-context baseline also failed, and it is now excluded from the tables by author decision.

## Causal evidence
- **Shuffled ontology.** Same leaves, permuted mapping: accuracy collapses to 53.6 on ontology 1 and 59.0 on ontology 2 [FIVE_SEED_RESULTS{,_o2}.json].
- **Dose response.** Accuracy falls monotonically as members are corrupted: 95.0 at ρ=0, 73.7 at ρ=0.5, 55.4 at ρ=1 on ontology 1. It also falls as coverage drops: 67.9 at κ=0.25 [ontocontrol/ROBUSTNESS.json].
- **Control taxonomy.** With standard definitions, GROUND-ONTO ties the baselines. The gain therefore appears only where the ontology departs from the backbone's prior.

## Strongest results
- **Qwen2.5-VL-7B, 5 seeds.** Ontology 1: 95.0±0.0 versus best baseline 87.3, conflict 93.2 versus 63.6. Ontology 2: 92.6±0.2 versus 85.5, conflict 79.6 versus 28.7. The seed-0 paired difference against B2 on ontology 1 is +7.77 [+6.67, +8.91].
- **LLaVA-1.5-7B, plain public weights, no GROUND training.** Ontology 1: 92.1 versus 85.1 (B2), +6.91 [+5.56, +8.21]. Ontology 2: 89.9 versus 83.1, +6.86 [+5.89, +7.80]. Shuffled: 55.6 and 58.7 [ontocontrol/GENERALITY.json].
- **InternVL2.5-8B, plain public weights, one 448-pixel tile for every InternVL method.** Ontology 1: 94.6 versus 87.2 (B1-compiled, DEV-selected), +7.43 [+6.11, +8.81]. Ontology 2: 92.7 versus 85.2 (B2), +7.53 [+6.51, +8.50]. Conflict 84.1 versus 53.0 and 80.2 versus 30.0. Shuffled: 56.0 and 59.6 [ontocontrol/GENERALITY.json].
- **Lexical ambiguity.** Invented categories were renamed to misleading real object names, for example "donut" meaning other objects. On the renamed questions, B1-compiled falls from 90.0 to 57.2 on ontology 1 and from 90.7 to 57.3 on ontology 2. B2 falls from 87.0 to 57.4 and from 88.1 to 69.5. GROUND-ONTO is unchanged at 95.5 and 93.2, because its decision never reads the category name [ontocontrol/LEXICAL.json].
- **Visual uncertainty.** GROUND-ONTO leads in every object-size stratum on both ontologies. Small objects are hardest for all methods [ontocontrol/VISUAL_UNCERTAINTY.json].
- **Scaling.** Compiling 100,000 categories takes 0.79 s on CPU. Each decision takes 3.4 µs [ontocontrol/SCALING.json].

## Limitations (must appear in the paper)
- **Standard benchmarks.** GROUND-ONTO does not change POPE, CHAIR, AMBER or MMHal. On those, OPERA, VTI and ASD/AOD lead in CHAIR, AMBER and MMHal respectively.
- **New benchmark.** OntoControl was built by us, and both ontologies were generated by our scripts. External validity is unproven.
- **Restricted fragment.** The supported fragment is union, removal and addition over groundable leaves. Relations and attributes are not covered.
- **Leaf-grounding errors.** Conflict accuracy on ontology 2 is 79.6, because the leaves that decide those questions are harder to ground.
- **Depth prediction not supported.** The pre-registered prediction was that GROUND-ONTO's lead would grow with definitional depth. It does not. B1-compiled is the strongest baseline at depth 3 and comes close to GROUND-ONTO (94.5 versus 96.3 on ontology 1, 88.7 versus 90.3 on ontology 2), so the lead shrinks with depth. The gain is concentrated in redefinitions and prior conflicts.
- **Seed variance is tiny.** The evidence is dominated by the frozen backbone and the shared lens, so the five seeds do not measure training variance in a meaningful way.
- **GROUND's own modules are not essential.** Verify-only GROUND-ONTO matches the fused variant on Qwen, and it works on a plain LLaVA backbone. The contribution is the compile-then-verify architecture, not GROUND's trained modules.

## Likely reviewer objections and responses
- **"It is just a lookup plus a detector."**
  - Yes. It is a principled decomposition, and the paper should say so.
  - The finding is that prompt and LLM-compilation interfaces, which the field uses for ontology injection, fail on redefinitions by 30 to 50 points while this interface does not.
- **"The benchmark is synthetic."** Two independent ontology instances, an untouched test pool and DEV-only thresholds limit overfitting. A third-party ontology would strengthen the claim and is recommended.
- **"Why is the paper still called GROUND if the trained modules are not needed?"**
  - Reframe the paper around ontology-controllable grounding.
  - Report the trained modules' standard-benchmark results honestly as secondary.
- **"Baselines are weak."** B2 receives the same grounded evidence and differs only in how the ontology is compiled. It is the strongest fair control.

## Scores (critical)
| Criterion | Score /10 |
|---|---|
| Novelty | 6 |
| Technical depth | 5 |
| Empirical rigor | 8 |
| Reproducibility | 8 |
| Significance | 7 |
| Top-tier readiness | 6 |
