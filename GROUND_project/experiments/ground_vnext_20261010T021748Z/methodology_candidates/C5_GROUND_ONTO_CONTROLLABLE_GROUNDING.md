# C5 — GROUND-ONTO: controllable grounding under a user-specified ontology

**Diagnosed problem.** For everyday concepts the ontology carries no information the 7B backbone lacks (C1, C2, C4 rejected). An ontology can only add
measurable quality when it encodes knowledge the model cannot have: application-specific categories, redefined categories, counterfactual relations.
**Task.** Given image I, a user T-Box T_u (EL: concept inclusions C ⊑ Q over named concepts, plus removals/additions that redefine standard categories),
and a query concept Q, decide whether I contains an instance of Q under T_u.
**Mechanism (implemented exactly as below).**
1. Symbolic compilation (offline, per query): leaves(Q) = {C ∈ V : T_u ⊨ C ⊑ Q}, V = visually groundable vocabulary (here the 80 COCO concepts).
   The reasoner, not the network, resolves depth (Q ⊑ Q' ⊑ ...), redefinitions (removed members drop out of the closure; added members enter it).
2. Grounded leaf evidence (cached once per image, independent of T_u): s(C | I) from (a) the backbone's own verifier margin m(C) [verify],
   (b) the image ABox lens evidence ê(C) from ONE prefill [lens], or (c) the released claim-fusion logit a·m + b·ê + c [fused].
3. Decision: Q present ⇔ max_{C ∈ leaves(Q)} s(C | I) > τ, τ fitted on DEV.
**Why it should beat ontology-in-context baselines.** The baseline must (i) parse the definitions, (ii) compose them across depth, (iii) override its own
prior when a definition contradicts world knowledge, and (iv) ground every member visually inside one forward pass. GROUND-ONTO assigns (i)-(iii) to an
exact reasoner and (iv) to grounded per-leaf evidence, so its accuracy should be invariant to depth and to prior conflict. Testable predictions:
P1 GROUND-ONTO > B1-rules on TEST (image-clustered CI excludes 0); P2 the gap grows with depth (F3 > F1) and on conflict cases;
P3 shuffled ontology collapses GROUND-ONTO to near chance (causal dependence on T_u); P4 GROUND-ONTO(lens) needs zero per-question forward passes.
**Ablation that isolates the reasoner.** B1-compiled gives the backbone GROUND's compiled member list; GROUND-ONTO − B1-compiled measures the value of
grounded aggregation, B1-compiled − B1-rules measures the value of symbolic compilation.
**Closest work.** Logic-LM / LINC (LLM → formal solver), ViperGPT / VisProg (program composition over visual calls), KG/Ontology-RAG (definitions in
context), Woodpecker (verification). Difference: a DL T-Box closure compiled into grounded leaf queries inside the MLLM, with entity evidence cached at
prefill; the user ontology can redefine standard categories and the reasoner — not the LM — guarantees the redefinition is respected.
**Novelty risk.** The aggregation is simple; the contribution is the formal-ontology controllability result and its measurement, not a new operator.
