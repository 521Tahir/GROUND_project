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
