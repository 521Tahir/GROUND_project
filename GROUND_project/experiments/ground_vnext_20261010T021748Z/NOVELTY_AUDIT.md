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
