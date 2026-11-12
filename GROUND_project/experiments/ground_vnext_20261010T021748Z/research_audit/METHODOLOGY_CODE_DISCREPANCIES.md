# METHODOLOGY.md vs deployed v4.2.7 code (found while writing FINAL_GROUND_VNEXT_METHODOLOGY.tex, 2026-10-10)
The final LaTeX follows the CODE in every case. docs/METHODOLOGY.md must be corrected to match (R5) before submission.

1. Deployed gx23_s* checkpoints have no_lora=True (verified in ground_modules.pt cfg; 0 LoRA tensors): backbone fully frozen. The paper already states "No LoRA adapter"; only CLAUDE.md §3 is outdated.
2. Stage-2 loss in code = L_task + 0.5 L_route + 3.0 L_mem; L_ground off under anchored router, L_cons not implemented, geometry term never runs (geometry frozen through stage 2).
3. Attention bias (AGCA) runs at layers 25-26 before the ABox layer 27 and only during prefill; the "entity-aware AGCA" never executes; bias uses the visual router top-4.
4. Bias is row-standardised with lambda=0.5, so learned lambda_A cancels; METHODOLOGY Eq.13 unstandardised.
5. Eq.15 shows tanh(<phi,phi>); code uses a signed form with a second Gram term and per-concept biases.
6. Consistency decoding uses a crisp indicator (token concept in Ref(C_cur)), not exp(-E_box); H0 defaults to 1.0 (never set to median DEV entropy).
7. Region-lens calibration in checkpoint: alpha=1.4212, z0=4.3675, tau_e=0.71 (doc: 1.452, 4.311, 0.67); null probability is constant sigma(-10).
8. Span-level visual penalty is clipped: gamma_v*min((tau - e)+, 1); doc Eq.24 unclipped.
9. Span-level "entity in scope" = last confirmed concept, not reset at mention boundaries or between generations in 4.2.7.
10. Assertion history S_t in the conflict term (Eq.7) is filled only by certify.py; empty during deployed generation.
11. e_hat(C) in code = max(max_k q(C|e_k), pooled top-8 cell posterior); doc defines only the first.
12. Cone aperture: curvature-aware form in code; doc writes the c=1 form.
13. Training-only energy steering: role axioms use the target box without translation b_r.
14. Stage-1 LR code defaults 1e-2/5e-3 (CLAUDE.md 1e-3/5e-4); deployed geometry ran 100,000 steps (default 4,000).
15. Worktree name tokenisation includes the 4.2.8-rc1 whitespace fallback by default (affects LLaVA, almost never Qwen).
16. Certificate evidence condition (tau_ev=0.5) applied in eval/certify.py, not modules/certificate.py.
17. GROUND-ONTO leaf lists come from set closure (build_ontocontrol.py), equivalent to EL entailment for this fragment (verified: oc_scaling.py correctness check).
18. GROUND-ONTO reuses config-A (a,b,c) but b multiplies image-level e_hat with no conflict term.
19. GROUND-ONTO fast path encodes the question in a separate pass, so the attention bias does not reach question tokens (validated vs slow path: mean |dm| 0.07, 1/720 sign flips).
20. Lens-only GROUND-ONTO variant uses logit(clip(e_hat)) with -9 for missing evidence, not a=0.
21. METHODOLOGY.md header says v4.2.8-rc1; deployed release is 4.2.7.
Unused at deployment (excluded from the final method): POES steering (eta=0), learned write-back/CAOC, evidence brake, additive yes/no shift,
abnormality claims (medical only), SCRD_V2, diagnostic switches, ABox spatial relations, hyperbolic coordinate at inference.
