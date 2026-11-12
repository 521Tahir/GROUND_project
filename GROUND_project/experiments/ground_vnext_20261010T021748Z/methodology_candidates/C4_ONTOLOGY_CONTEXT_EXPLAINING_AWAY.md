# C4 — Ontology Context Explaining-Away (OCEA) of grounded beliefs

**Diagnosis.** The MLLM's own yes/no verifier is the strongest hallucination signal (AUC 0.953), but its errors are context-driven: it affirms objects that the scene
implies (POPE adversarial/popular negatives; CHAIR co-occurrence inventions). Released GROUND raises yes-rate (+5.6) and loses POPE-A precision (88.1 vs 93.1).
**Principle.** A verifier's "yes" for C is evidence of C only to the extent it is not explained by contextual expectation. The T-Box makes the expectation explicit:
role axioms C atLocation X, X hasPart C, C usedFor X (lifted through ⊑) link C to the scene concepts X already established. Belief:
  logit P(C present) = a·m(C) + b·I(C|context) + c·β_C + d,   I = Σ_{X ∈ context} 1[∃ role axiom linking anc*(C) and anc*(X)] (specific X only),
  β_C = taxonomy-pooled concept bias (training-fold rates shrunk toward the T-Box parent, recursively).
The prediction is b < 0 (implied concepts need more visual evidence) — an explaining-away effect that cannot exist without the role/taxonomy structure.
**Registered Stage-A prediction (before the run).** 5-fold image-grouped cross-fitting on the DEV analysis set: AUC([m, I_real]) − AUC([m]) > 0 with image-clustered CI excluding 0,
and AUC([m, I_real]) > AUC([m, I_shuffled]) (role tails permuted among concepts, seed 0). Same for β (real hierarchy vs flat pooling vs shuffled parents).
If neither feature passes, C4 is rejected.

**RESULT (CPU, DEV analysis set): REJECTED.** AUC m 0.953; m+I_real 0.951 (−0.001 [−0.005, +0.001]); m+I_shuffled 0.953; m+bias_real 0.949 (vs flat −0.005 [−0.009, −0.002]). The implication effect has the opposite sign (implied objects are real more often: 11.8% vs 23.5% hallucinated) and is fully absorbed by the verifier margin.
