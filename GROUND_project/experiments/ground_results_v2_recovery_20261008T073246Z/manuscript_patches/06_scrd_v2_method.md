# Patch 06 — Decoder constraint (S-CRD) revision: entity-gated, bounded, conflict-only span penalties — NEW VARIANT (DEV-selected; confirmation pending)
Code: ground/modules/scrd.py::SpanCRDv2 (env GROUND_SCRD_V2), ground/models/ground_vlm.py (per-generation CRD state reset).
Implemented equation (replaces Eq. 13 d_t for the new variant). For a candidate token t with readings C(t) = {concepts whose surface form
starts with t}, an in-scope entity e_k (if any) and link confidence g = q(C_cur | e_k):
    gate(k)   = 1[g >= q_min]                                          (q_min = 0.5; exactly 0 without a resolved entity)
    d_c       = gamma_o · conflict(c, e_k) · gate(k)                    (conflict = Eq. 7 max over declared-disjoint D of q(D|e_k), or 1 if D(e_k) asserted)
    abstain   if conflict(c, e_k) > 0 and q(c|e_k) >= tau               (both sides supported -> possible link/ontology error, no penalty)
    pen(t)    = min( U_max, min_{c in C(t)} d_c )                       (a shared prefix is penalised only by what every reading deserves)
    cumulative penalty per (e_k, c) within one mention <= C_max; each (e_k, conflicting D) proof applied once per mention.
    gamma_v = 0: no visual-absence term (detector non-detection is not treated as falsity).
Selected on DEV: gamma_o = 8 with U_max = 1.0, C_max = 2.0 (gamma_o = 4 gives identical outputs because the cap binds); finalist 2 gamma_o = 16,
U_max 2, C_max 4. Everything else of the deployed model (checkpoints, lens, claim fusion, geometry) unchanged; inference-only.
What it certifies: nothing new — it is a bounded relative-odds adjustment, Δ log-odds(t) ∈ [−U_max, 0] per step; its effect on factuality is an
empirical claim measured by CHAIR / object recall, not a guarantee. Locality assumption: conflict is evaluated on one entity e_k; cross-entity
co-occurrence is never penalised.
Distinctive vs the released version: (i) exact-zero abstention below the link gate, (ii) prefix-min policy, (iii) deduplicated, capped proofs,
(iv) removal of the absence penalty. Novelty claim: a confidence gate and a penalty cap are not new ideas; the contribution is the diagnosed
failure mode (65% of penalties hit present objects; 42% absence-only; 79% partial-prefix tokens) and the matched-control evidence.
