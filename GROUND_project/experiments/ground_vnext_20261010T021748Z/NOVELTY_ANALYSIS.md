# NOVELTY_AUDIT (critical; written after the vNext Stage A/B screens)

## What was tested for an ontology-specific contribution, and the outcome
| Mechanism | Ontology role | Control | Result |
|---|---|---|---|
| Claim fusion (released) | T-Box lift + same-entity conflict on visual evidence | evidence-only fusion (no lift, λ_c = 0) | tie on DEV, val2014 (POPE acc +0.14 [−0.86, +0.91]) and the untouched pool (acc +0.11 [−0.50, +0.81]) |
| S-CRD (released) | same-entity disjointness penalties | no S-CRD, backbone | CHAIR ties; recall −5.7 pp vs backbone (untouched pool) |
| Gated conflict-only S-CRD (v4.2.8-rc1) | entity-scoped conflicts | no S-CRD, backbone | ties everything; recall recovered vs released (+7.2 / +7.5 pp) |
| Hyperbolic factor / curvature | taxonomy geometry | zero / shuffle / constant | 0 changed outputs (300/300, 60/60) |
| Axiom intervention (E3, corrected) | removing a concept's parent edges | matched irrelevant removal | selective but label-inert log-odds shift (−0.15 / −0.18); caption content null |
| C1 belief repair (this run) | ancestor bound on the model's verifier | shuffled ontology | detection AUC worse than raw (−0.0145 [−0.025, −0.004]) |
| C2 sibling repair (this run) | T-Box repair space | shuffled ontology | rare on new captions; shuffled ≥ real; rejected |

## Answers required by the goal file
1. **Mathematically new?** Nothing that survived testing. The surviving gains come from (a) visual-evidence calibration of yes/no answers, (b) the backbone's own yes/no self-verification used to delete mentions, (c) task-LoRA capacity for reasoning. None is new relative to Woodpecker/LogicCheckGPT/LURE (self-verification), PPLM/ASD/VTI (steering), or MR-MKG (task adaptation).
2. **Architecturally new?** The released architecture (ABox + router + AGCA + CRD + POES + claim fusion inside a frozen MLLM) is new as a combination, but the measured components that matter do not depend on the ontology.
3. **New capability?** Entity-scoped conflict checking and a formal audit trail (verification, held-out axioms) are capabilities; they are not accompanied by a measured quality gain.
4. **Why not module integration?** Cannot currently be argued on evidence.
5. **Experiment that would prove novelty.** A control where replacing the T-Box by a shuffled/random one changes a primary metric with a CI excluding zero. All such controls run so far are null or favour the shuffled version, except E3's probability-level shift and A1's discriminative signal (which is weaker than the raw verifier).
6. **What falsifies the novelty claim?** Already observed: shuffled-ontology ≈ full model on the primary metrics; evidence-only fusion ≈ GROUND on POPE.

**Verdict:** the novelty gate is NOT passed by any tested GROUND-vNext candidate. Calling a configuration "GROUND-vNext" and claiming an ontology-driven gain would not be supported by the evidence.
| C4 context explaining-away (this run) | role-axiom implication + taxonomy-pooled bias | shuffled ontology / flat pooling | no AUC gain over the verifier margin; implication sign opposite to hypothesis |

**Cross-cutting finding.** For COCO-level concepts, the ontology (WordNet / ConceptNet / Visual Genome) encodes knowledge the 7B backbone already holds: every ontology feature tested is either redundant with the model's own verifier or noisier than it. An ontology can only add measurable quality where it carries information the backbone does not have.

## C5 GROUND-ONTO (controllable grounding under a user-specified ontology) — PASSES the gate on its benchmark (seed 0; 5-seed confirmation running)
| Control | Result |
|---|---|
| Shuffled user ontology | 95.0 -> 53.8 (causal dependence on the ontology content) |
| Same grounded evidence, LLM compiles the ontology (VisProg-style B2) | +7.8 pp [+6.7, +8.9]; +16.3 at depth 2-3; +29.6 on prior-conflict cases |
| Ontology in context (KG/Ontology-RAG, oracle retrieval) | +13.1 pp; conflict 93.2 vs 26.5 |
| Standard taxonomy the model already knows | tie (+0.2 vs B2, +1.3 [-0.1, +2.7] vs rules in context) |
1. Mathematically new: exact DL closure of a user T-Box compiled into grounded per-leaf evidence and aggregated by the ontology's logical form, with
   evidence cached per image so any number of ontologies can be queried without new model calls (lens variant: zero per-question passes).
2. New capability: the MLLM obeys redefinitions that contradict its prior (93.2% vs 26.5-63.6%), which in-context and LLM-compiled methods cannot.
3. Not simple integration: the gain is located precisely in the component a symbolic reasoner provides (depth and redefinition); with identical visual
   evidence the LLM-compiled pipeline loses 16-30 pp exactly there and ties elsewhere.
4. Falsifier (not observed): B2 >= GROUND-ONTO on depth >= 2 or conflict cases; shuffled ontology near the full model.
Limitation: this is a capability benchmark built on COCO categories; it does not change POPE/CHAIR/AMBER, where the ontology adds no information.

## 2026-10-10 update — GROUND-ONTO confirmation
5 seeds (gx23_s0-4) x 2 independently generated user ontologies (seeds 20261010, 777), 300 untouched TEST images.
Source: ontocontrol/FIVE_SEED_RESULTS{,_o2}.json. Claim status: CONFIRMED for the controllability benchmark only.
Standard benchmarks (POPE/CHAIR/AMBER/MMHal) are not changed by this result.


---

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
