# G06 — manuscript patches (apply to the LaTeX of GROUND_V1)

1. **§III-C, after Eq. (7)** — add: "The implementation computes this maximum per entity with threshold
   τ_dj = 0.2 and includes completed, entity-linked assertions through S_t; the raw score is therefore bounded by
   one. Weighted terms (γ_O·conflict in Eq. (13), λ_c·conflict in Eq. (14)) may exceed one and are always reported
   separately from the raw score."
2. **§V-F(2) "Mechanistic Effect of Consistency-Regularized Decoding"** — replace the numbers: "Across the
   COCO-checkable contested events, the mean probability reduction is 0.201 and the median reduction is 0.106"
   → "Across the 14,892 contested candidates (p ≥ 0.05) the mean probability reduction is 0.099 (median 0.072);
   of the 293 COCO-checkable contested tokens, 23% name an object absent from the gold annotation and 77% a
   present one, so the penalty also suppresses correct mentions." Add: "Raw conflict scores are bounded by one;
   the displayed penalties are γ_v[τ−ê]_+ + γ_O·conflict with γ_O = 1."
3. **Figure 3 caption** — replace "the examples ... including cases in which strong ontology-conflict penalties
   suppress otherwise high-probability candidates" with "Right: largest reductions among candidate objects absent
   from the gold annotation, each with the raw Eq. (7) conflict (∈ [0,1]) and the maximising disjoint concept, the
   weighted term γ_O·conflict, and the total penalty. (Analysis on 60 development captions with the corrected
   conflict implementation, METHODOLOGY 4.2.6.)" Use `reports/figures/paper/fig_scrd.pdf`.
4. **Figure 7 caption** — replace "conflict evidence" with "the raw Eq. (7) conflict of the queried concept on the
   named entity with its maximising disjoint concept, and the claim-fusion term λ_c·min_k conflict (Eq. 14)".
   Use `reports/figures/paper/fig_qual_pope.pdf`.
5. **§V-M first paragraph** — "Across the 966 examples ... changes 38 backbone decisions: 31 changes correct an
   error and seven introduce a new error; both systems are incorrect on 98 examples and correct on 830" →
   "Across the 961 bare existence questions of this seed-level diagnostic, GROUND changes 38 backbone decisions:
   32 correct an error and six introduce one; both systems are incorrect on 97 and correct on 826."
6. **§IV-E / reproducibility** — add one sentence: "An audit of the released diagnostics found that an earlier
   implementation summed lifted disjoint evidence instead of taking the Eq. (7) maximum; all reported figures and
   the tables marked v4.2.6 use the corrected implementation."
7. **Tables 1, 2(unchanged), 4, 5, 6 GROUND rows** — replace the GROUND-X cells by the `ground_gx23c8` cells
   (deployed v4.2.6; Table XXX in reports/manuscript_tables.txt): POPE F1 random / popular / adversarial
   89.6 ± 1.7 / 88.3 ± 1.1 / 88.0 ± 2.4, POPE accuracy 89.3 ± 0.5, CHAIR_s 32.8 ± 1.7, CHAIR_i 17.8 ± 0.9,
   AMBER-d F1 87.6 ± 0.5, MMHal 3.9 ± 0.1, OCR-in (strict) 70.2 ± 2.2, OVC 0.45, CCR 1.9 ± 0.6 (5 seeds each). State in §IV-E that γ_O = 8 was selected on
   development data for the corrected conflict (ADR-008) and add one sentence in §V-A that the correction leaves
   the yes/no benchmarks unchanged within noise and trades +1.2 CHAIR_i / +2.3 AMBER-g CHAIR for +1.8 OCR-in.
8. **Figure 8** (caption qualitative panel) and the inference-time caption ablations of Table 6 were produced under
   the summed runtime; label them "v4.2.5 runtime" or regenerate them under γ_O = 8.

# G07 — additional patches (same-entity claim, METHODOLOGY 4.2.7)

9. **§III-F, Eq. (14)** — keep the equation; replace the paragraph after it with: "Eq. (14) is evaluated per
   candidate witness e_k: the evidence q(C|e_k) and the conflict conflict_t(C, e_k) always refer to the same
   entity, and an image whose ABox contains no entity receives score zero. The spatially unbound cell fallback
   ê(C) of §III-C is not used in the claim score. (An earlier implementation combined the image-level evidence
   with the minimum conflict over all entities; it was replaced after the audit of Figure 7, see §IV-E.)"
10. **§IV-E** — add: "The claim rule of Eq. (14) and its fusion coefficients were selected on development data
    against the earlier image-level rule (pre-registered margin 0.5 pp; development accuracy 94.0 % vs 94.5 %)."
11. **Figure 7 caption** — "Blue solid box: the witness entity e* whose evidence q(C|e*) and conflict
    conflict_t(C, e*) enter Eq. (14). Grey dashed boxes: other entities; their conflicts with C are listed for
    reference and are not used by the score. Rows without an entity witness state that the claim receives no
    entity evidence." Use the regenerated `reports/figures/paper/fig_qual_pope.pdf`.
12. **Tables 1 / 4 / 6 and §V-A, §V-M** — GROUND POPE F1 random / popular / adversarial 91.1 ± 1.5 / 89.5 ± 1.3 /
    88.3 ± 2.2, POPE accuracy 90.0 ± 0.7, AMBER-d F1 87.1 ± 0.6, MME-hal 92.5, HallusionBench 66.3 ± 0.1 (E55,
    `ground_gx23s`, Table XXX row 4); captions / AMBER-g / MMHal / CCR stay `ground_gx23c8` (item 7). §V-M counts:
    961 claims, 48 corrected / 15 broken / 81 both wrong / 817 both right (`E24_gx23s_pope_analysis_s0`).


# G08 — additional patch (claim-fusion ablation row of Table 6)

13. **Table 6, row "w/o claim fusion"** — the current full-model row must carry the current numbers (the 24.4 CHAIR_s
    and 61.4 GQA are stale legacy cells); the ablation is inference-only (same checkpoints, same frozen environment,
    only the fusion coefficients removed). Captions are byte-identical with and without the claim branch (0 of 500
    differ in each of 3 seeds), so write "= full" in the CHAIR_s column, as the S-CRD row already does, and take the
    POPE / AMBER-d / GQA / MMMU cells from Table XXXI: w/o claim fusion = POPE acc 87.5 ± 1.2, POPE-adv F1 85.7 ± 3.5,
    AMBER-d 87.2 ± 0.5, CHAIR_s "= full", GQA 59.8 ± 1.5, MMMU 52.9 ± 0.4 (3 seeds). Replace the sentence "Removing
    claim fusion reduces POPE-adversarial F1 from 87.7 to 85.7 and increases CHAIRs from 24.4 to 32.7, while GQA
    decreases from 61.4 to 59.8" with: "Removing claim fusion lowers POPE accuracy by 2.4 points and POPE-adversarial
    F1 by 2.0 points on matched seeds, leaves AMBER-d within one seed standard deviation (+0.5), and does not change
    captions, GQA or MMMU: the branch attaches only to bare existence questions (0 activations on caption prompts)."

14. **§IV-G(a)** — add: "Claim fusion, AGCA and S-CRD are disabled at inference on the deployed checkpoints (no
    retraining); POES-off is the deployed setting. The claim branch attaches only to bare existence questions and
    never to caption prompts (activation counts in §V-F)."
