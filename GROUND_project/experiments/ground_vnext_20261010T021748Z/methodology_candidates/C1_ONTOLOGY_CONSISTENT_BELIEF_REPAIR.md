# C1 — Ontology-Consistent Belief Repair (OCBR) of grounded self-verification

**Diagnosed problem.** GROUND's decoder constraint does not reduce caption hallucination beyond the backbone (CHAIR ties on the untouched pool); its visual ABox score removes more gold objects than hallucinations. The model's own yes/no verifier m(C|I) is a far stronger detector (AUC ≈ 0.95), but using it alone is a generic, ontology-free post-hoc verifier.

**Proposal.** Treat the verifier outputs over concepts as a belief state and repair it to be a model of the T-Box before acting on it:
for C ⊑ D, P(C ∈ I) ≤ P(D ∈ I) (Fréchet bound) ⇒ b(C) = min( m(C), min_{D ∈ A(C)} m(D) ), A(C) = physical, non-abstract T-Box ancestors (depth ≤ 2).
Act on b (delete / back off / regenerate) instead of m.

**Falsifiable prediction (registered before the run).** AUC(halluc | −b) > AUC(halluc | −m) with an image-clustered CI excluding 0, AND AUC(−b) > AUC(−b_shuffled) (shuffled ontology control). If AUC(b) ≤ AUC(m), C1 is rejected.

**Closest work and difference.** ConCoRD (Mitchell et al. 2022; NLI-relation MaxSAT over a QA model's beliefs), LogicCheckGPT (logical closed-loop probing of LVLM hallucinations), Woodpecker/LURE (post-hoc correction). Difference: relations come from a coherence-checked DL T-Box and the beliefs are grounded per image. Novelty risk: moderate — belief-consistency repair is known in NLP; the formal-ontology + multimodal instantiation is the contribution only if it measurably helps.

**Cost.** |A(C)| extra yes/no queries per mention (≈ 1–3), each one forward over the image prompt.

**Status.** Stage A diagnostic VNA1 (DEV analysis set, 1,506 mentions). Result: see runs/A1_ancestor_bound/{metrics,analysis}.json and the ledger.

**RESULT (VNA1, 1,506 mentions / 250 hallucinated): REJECTED.** AUC raw 0.953, repaired 0.939, shuffled 0.480. repaired − raw = −0.0145 [−0.025, −0.004]; the bound binds on 616 mentions, mostly gold. Ancestor questions are answered with lower confidence than the specific question, so the T-Box bound injects noise.
