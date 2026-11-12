# Replacement patches for GROUND_Tahir (6).pdf — no LaTeX source is on disk

The reviewed manuscript exists only as a PDF (and an older .docx of a previous version). This file gives exact
replacement text, table/figure artefacts and location-specific instructions. Nothing here has been compiled.
Numbers in the replacement tables come from `tables/` (every cell has provenance in `tables/*/provenance.json`).
Status: DRAFT — Part B (results text) is finalised only after E2/E3/E4/E6/E9 land; Part A (structural/editorial
corrections) is final now.

## Part A — structural and editorial corrections (final)
A1. Related work §II-B, first sentence: "oss-modal semantic relationships using multimodal knowledge graphs [10]" is a
    broken sentence. Replace with: "MR-MKG models cross-modal semantic relationships with multimodal knowledge graphs [9]."
A2. References [9] and [10] are the same MR-MKG paper. Keep one entry; renumber.
A3. Reference [12] is cited as ODL-TempLLM but the entry is Jackermeier et al., Box2EL (duplicate of [22]). Replace with
    the actual ODL-TempLLM publication after verifying it against its primary source; if it cannot be verified, delete the
    ODL-TempLLM sentence rather than keep an unverified citation.
A4. Table 7 caption: "Computed on the same responses as Table ??" → "Computed on the same caption responses as Table 5".
A5. §V-L: duplicated paragraph headings "a: Scaling with ontology size." / "b: Scaling with ontology size." → keep one.
A6. Figure 2 title and Figure 5/6 legends contain internal labels ("E52 / E37 audit v4", "pre-4.2.3 path", "E12"). Replace
    with descriptive labels: "router audit on 500 development captions", "earlier implementation (zero steering step
    computed explicitly)", "attention-bias scaling benchmark".
A7. Naming: use "GROUND" for the system throughout; the method variants are "GROUND (deployed)" and "GROUND (legacy
    runtime)"; use "S-CRD" (span-level consistency-regularised decoding) consistently where the paper alternates CRD/S-CRD.
A8. §III-E-b (entity tracking) describes an attention-scored link with development-selected score and separation
    thresholds. The released code links every completed assertion to the entity with maximal cached evidence for the
    current concept and never abstains (ISSUE I21). Replace the paragraph with the implemented rule and add to Limitations.
A9. §III-E-a, Eq. (12) and the sentence "The applicability gate p_t is applied after standardization so that its effect is
    not canceled": the code multiplies p_t into the routed weights before the compatibility model and the per-row
    standardisation (ISSUE I27). Replace with: "B_tj = λ Std_j(b_tj) with b_tj computed from the gated routing weights
    p_t r_t(C); because the standardisation is per text row, a per-row scalar gate is largely removed by it."
A10. §IV-E-b (ontology-validation implementation) is a template with bracketed placeholders. Replace with the text in
    Part B.1 (automated filters only; no human review performed; HermiT check).
A11. Abstract and §I: "highest reported mean on all seven hallucination measures" and "highest reported mean on six
    multimodal reasoning benchmarks" are not supported by the regenerated Tables 2 and 3 (OPERA leads CHAIR, VTI leads
    AMBER, ASD/AOD ties MMHal; MR-MKG leads five of six reasoning benchmarks and GROUND equals its backbone). Replace with the
    supported statements in Part B.2.
A12. §V-C and Table 4: the medical rows (55.3 → 56.1, 53.0 → 54.5) do not match the runs (backbone 56.3 / 53.0; best
    same-backbone baseline 56.3 / 54.4; GROUND 56.1 / 54.5, Δ −0.2 / +0.1). Either report Table XVII as rendered (with the
    zero-shot-lens and general-T-Box rows) or drop the transfer claim from the main conclusions. Recommended: appendix only.
A13. §V-I: "β0 = 4 gives the highest OCR_in ... β0 = 1 the lowest CHAIR_s" — the β0 = 4 row of Table 12 was the TEST
    main-result row pasted by mistake; with the DEV values (Table 12b) the sweep is flat (OCR-in 40.7–41.3, CHAIR_s 32.8–33.7).
A14. §V-G: "The full product geometry reaches fidelity 0.957 ... box-only and cone-only reach 0.784 and 0.310": state
    that 0.957 is the mean of five Stage-I fits (deployed seed-0 = 0.954), that the no-cone and fixed-curvature fits are
    identical to the full fit per seed (E7), and that cone-only has no box predicate (fidelity n/a).

## Part B — content replacements (draft; finalised after remaining experiments)
B.1 Ontology validation paragraph → see tables/table1/table1.md notes (automated filters; 1 inconsistent + 19
    unsatisfiable-concept pairs dropped; HermiT consistency and 30,000 named-concept satisfiability checks; T_new sizes).
B.2 Results claims → see tables/table2, table3 (+ paired statistics when E39b lands).
B.3 Table 6 → tables/table6 (with linking-rule disclosure). Table 7 → tables/table7 (both conventions; deployed row).
B.4 Table 11 → tables/table11. Tables 8/9/10/12 → tables/table8..12.
B.5 New: E2 matched controls under v4.2.7, E3 axiom interventions, E4 POES factorial, E5 coverage, E6 oracle diagnosis,
    E7 geometry coupling, E8 T_new, E9 LLaVA — sections to be written from experiments/*/results.md.

## Part B additions (2026-10-07, after E2 partial / E5 / E5b)
B.6 POPE class behaviour (new appendix table from experiments/E2_matched_controls): deployed GROUND answers "yes" to 46.6% of
    POPE questions vs 41.0% for the backbone (adversarial partition: precision 88.1 vs 93.1, recall 88.5 vs 80.5); the F1 gain
    is a recall gain. Text must say so and must not describe the effect as reduced over-affirmation.
B.7 Figure 3 → figures/fig3_scrd_support.pdf: suppression split by COCO support (supported tokens: mean drop 0.091, 25%
    suppressed, 79% still emitted; unsupported: 0.077, 29%, 52% emitted). Replace "systematic downward shift for contested
    tokens" with: "the penalty lowers contested-token probability regardless of gold support; unsupported tokens are less often
    emitted (52% vs 79%) but supported tokens are suppressed at least as strongly".
B.8 Figure 6 caption: disclose the benchmark shapes (d_E = d_H = 64, 4 curvature subtrees, rank 64, synthetic top-m vectors,
    fp32 on one A6000) — it is a kernel benchmark at a smaller dimension than the deployed d = 128; end-to-end cost is in
    Figure 5 / Table 11.
B.9 Table 13 (tables/table13): deployed GROUND vs frozen backbone, image-clustered paired bootstrap, matched seeds, Holm over
    62 comparisons: POPE accuracy +2.38 pp [1.42, 3.33] (p_Holm < 1e-4), F1 random +4.18 [2.78, 5.74], popular +3.71 [2.32, 5.19],
    adversarial +1.91 [0.44, 3.42] (raw p = 0.014, p_Holm = 0.29 — not significant after correction); vs VCD/OPERA on the adversarial
    partition: +0.52 [−0.81, 1.85] / +1.37 [−0.15, 2.91], n.s. Reasoning: all six benchmarks non-inferior at 1 pp (Δ within ±0.3 pp).
    Replace "GROUND improves POPE-adversarial F1 from 86.3 to 88.3 … descriptive improvements" with the CI-based statements.

B.10 E2 DEV fits (experiments/E2_matched_controls/dev_fits.md): evidence-only fusion reaches 93.8–94.0% DEV accuracy vs 94.0% deployed; the ontology's marginal DEV contribution is ≈0.2 pp. The abstract/intro must not attribute the POPE gain to ontology structure unless the E2 TEST comparison supports it.
B.11 Figure 5 / §V-L (tables/table_runtime, figures/fig_runtime.pdf): add the deployed v4.2.7 config-A row (29.4 ms/token, 32.1 tok/s, prefill 341 ms, 17.0 GB; shared card, upper bound) and the nonzero-POES row (111.5 ms/token, 8.8 tok/s, prefill 470 ms). State that the deployed path is η = 0 (no gradient computed) and that a nonzero POES step would cost ≈3.8× decode latency; report batch 1, 20 COCO images, 256 new tokens, bf16 backbone / fp32 geometry, GPU-synchronised, 3 repeats, and whether the card was idle (E11: yes; E11b: no).

B.12 E3 (experiments/E3_axiom_intervention, figures/fig_e3_intervention.pdf): with weights, geometry, images, prompts and decoding fixed, deleting the target concept's parent edges (closure verified changed) flips 1/315 dependent-ancestor answers (|ΔP(yes)| 0.001) and nothing else; irrelevant removal and restoration are exact no-ops. State as a null result: the deployed binary path does not depend causally on the T-Box hierarchy; the lexical lens scores ancestors directly. Caption-path (S-CRD, config B) intervention reported separately when the queued run lands.

B.13 Table 9 → experiments/E6_oracle_diagnosis/results.md: replace the oracle rows by the defined oracles (gold concept support 89.9 acc / 87.9 adv-F1; gold-box ABox 90.5 / 88.2; both 90.5 / 88.4; deployed 90.0 / 88.3; seeds 0-2). Text: oracle concept support and oracle entities do not improve POPE beyond seed noise; the gold ABox trades recall for precision; the earlier conclusion that oracle routing 'underperforms learned routing' came from inert rows and is withdrawn. Residual distribution mismatch: gold boxes give q = 0.95 / null 0.05 per cell (not the lens's calibrated posteriors).

B.14 Table VI / §V generality → experiments/E9_llava_replication/results.md: LLaVA-1.5 + GROUND (v4.2.7, 5 seeds) POPE acc 86.1 vs 85.7, adv F1 82.6 vs 81.9, AMBER-d 76.4 vs 76.3 (all within seed SD). Replace any 'transfers across backbones' statement with: the improvement is specific to the Qwen2.5-VL instantiation in our experiments; LLaVA shows no measurable gain. Retrained transfer (per-backbone modules and fusion), not zero-shot.

B.12b E3 caption path (experiments/E3_axiom_intervention/captions_configB_divergence.json): under S-CRD, removing the target's parent edges changes 61.6% of captions (irrelevant removal 23.2%, restoration floor 13.7%), lowers mentions of the deleted ancestor by 4.1 pp [CI −7.6, −0.6] and raises mentions of the target concept by 3.2 pp [+0.3, +6.0] with gold-object retention unchanged. Report: the ontology is causally live in the span-decoding path (small, measurable) and inert in the binary claim path. Disclose the 13.7% restoration non-identity (bf16 nondeterminism of 96-token greedy generation) as the noise floor.

B.15 E2 TEST results (experiments/E2_matched_controls/results.md): evidence-only binary fusion (no hierarchy lift, no conflict term; same checkpoints; DEV-refit fusion) POPE acc 89.8±0.9, adv F1 88.2±2.2, AMBER-d 87.2±0.7 vs deployed 90.0±0.7 / 88.3±2.2 / 87.1±0.6; write-back control 89.9±0.6 / 88.0±3.4 / 87.2±1.2 (3 seeds); LoRA-only 87.9 / 84.4 / 85.8; backbone 87.6 / 86.3 / 87.4. Required rewrite: the POPE improvement is explained by matched visual calibration (cached visual evidence fused with the LM margin at the answer position); the Description-Logic constraints contribute ≤0.2 pp on POPE and nothing on AMBER-d. Title/abstract/contribution 1 must be re-centred (see Part C).

B.15b Paired CIs (tables/table13, E39b v2, Holm over 70 comparisons): deployed GROUND vs evidence-only fusion (no T-Box): POPE accuracy +0.14 pp [−0.26, +0.56], adversarial F1 +0.07 [−0.50, +0.62]; vs write-back control +0.00 [−0.66, +0.68]. The ontology's contribution to the binary path is indistinguishable from zero on 5,000 paired questions.

B.12c E3 seed-1 claims replication: 0/318 dependent-ancestor flips, 0 elsewhere, restoration identical — the binary-path null holds across two Stage-II seeds.

B.16 E4 POES factorial (experiments/E4_poes_factorial/results.md): all four arms are within seed noise on POPE (90.0 / 89.9 / 90.0 / 89.8 accuracy), CHAIR (32.8 / 32.9 / pending) and certification (1.9 / 2.0 / 2.2); the train-OFF projection (membership hinge only, untrained step size) matches the deployed model. Replace §III-D 'Why the pullback matters' and the POES paragraphs of §V-F with a short negative analysis: POES defines a direction but neither the training-time step nor any DEV-selected inference step changes outcomes; the deployed scale is 0 and the nonzero step costs 3.8x decode (E11b). Remove POES from the contributions; keep its definition in an appendix with Prop. 4's scope note.

B.17 Table 14 (tables/table14/table14.txt): add Baseline, LoRA-only and Post-hoc columns; LoRA-only (same data, 3 seeds) reaches 66-76% at every depth vs GROUND = backbone (49-63%) and VCD (43-60%). Replace §V-K's 'advantage across shallow and deeper subsets' with: GROUND equals its backbone at every depth; the matched LoRA control is 7-17 pp higher; the VCD comparison is uninformative about symbolic reasoning. LLaVA (E9): captions CHAIR 48.9 vs 49.1; cost +23% decode / +160% prefill — add to Table VI / Fig. 5.

B.18 Table 4 → tables/table4/table.md (experiments/T04_medical): backbone 56.3 / 53.0; GROUND medical under the current claim rule 55.6±0.1 / 53.1±0.1 (5 seeds; n = 451 / 1,061); best same-backbone baseline OPERA 55.2 / 54.4; legacy abnormality-claim variant 56.1 / 54.5 (not re-run under v4.2.7). Replace '+0.8 / +1.5' with the measured differences (−0.7 / +0.1 vs backbone) and move the table to the appendix; drop 'preliminary cross-domain evidence' from the conclusions.

B.19 Figure 2 → add figures/fig2b_abstention.pdf and state: the abstention gate fires on 98.3% of mention positions and 58.8% of non-mention positions (abstention precision 0.99, recall 0.41; AUC 0.81; ECE 0.43 as a mention predictor); top-1/5/8 retrieval at mentions 51.3 / 75.8 / 79.6% (300 DEV images, 6,697 mentions). Remove 'routing is not sufficiently accurate to be treated as symbolic supervision without abstention' unless rephrased to say that abstention is largely inactive on non-mention tokens.

B.20 E3b (experiments/E3b_recompilation/results.md): full controlled recompilation (geometry refit on the edited T-Box, fidelity 0.958; signatures refit; trained modules fixed) flips 1/315 dependent answers; the same-ontology seed-7 recompilation control flips 0/1,860 (|ΔP| ≤ 0.002). Report alongside E3: neither the symbolic channel nor a recompiled geometry makes the binary path depend on the T-Box hierarchy; recompilation noise is negligible.

B.21 Figure 4 (figures/fig_coverage.pdf; experiments/FW_perturbation_fixed_weights): with weights fixed, swapping the consumed T-Box for the 25/50/75% coverage or 10/20% corruption variants leaves POPE (89.8-90.2 vs 89.9) and GQA (59.8 = 59.8) unchanged over 3 seeds; the reviewed drops are retraining effects. Rewrite §V-H accordingly and label the retrained bars 'single seed, Stage-II retrained per T-Box'.

B.22 Figure 6 / Table 12 (scaling): replace the d=64 benchmark with experiments/E12b_agca_scaling_d128 (figures/fig_scaling.pdf): dense OOM at ≥10k concepts, sparse ≈81 ms flat, rank-r 0.3-0.55 ms up to 100k at d=128, bf16, kernel-only, single process; disclose these in the caption.
