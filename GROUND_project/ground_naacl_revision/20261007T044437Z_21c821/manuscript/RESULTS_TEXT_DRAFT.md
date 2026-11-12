# Draft replacement text for finalised sections (numbers from tables/ with provenance; v4.2.7 identities)

## §IV-E-b Ontology-validation implementation (replaces the placeholder paragraph)
Ontology construction uses WordNet 3.0 (nltk), Visual Genome v1.4 (objects, attributes, relationships) and ConceptNet 5.7
assertions. Concepts are WordNet noun synsets with a visual-frequency-ranked, sense-disambiguated name (COCO names forced
to their mapped synsets). Candidate axioms were generated from in-vocabulary hypernym edges (35,648 unique), sibling pairs
under shared parents with 2–60 children plus curated sortal-root pairs and ConceptNet Antonym/DistinctFrom edges (165,842
unique), and WordNet part-meronyms plus ConceptNet UsedFor/AtLocation/PartOf/MadeOf edges (18,594 unique). Admission was
decided by automated filters only: sense agreement for subsumption; WordNet relatedness, person-role exclusion, a Visual
Genome frequency floor (≥5) and the within-image co-occurrence criterion (θ_dj = 0.02) for disjointness; a ConceptNet
weight ≥ 2 for roles. No human semantic review was performed; a blinded 300-axiom packet is prepared (HUMAN_REVIEW_REQUIRED).
Coherence was checked by the project's EL⊥ closure (1 inconsistent and 19 unsatisfiable-concept disjointness pairs dropped)
and re-verified with HermiT (owlready2 0.50, JDK 21): T_train is consistent and all 30,000 named concepts are satisfiable;
of the held-out axioms, 34 ⊑, 1 ⊥ and 103 role axioms are entailed by T_train (identical counts from the closure and the
reasoner), leaving T_new = 875 / 828 / 2,423 genuinely unseen axioms. Table 1 reports the deduplicated decisions; the frozen
T-Box has sha256 c5f2d199… (full) and the deployed training split sha in the protocol lock.

## §V-A Hallucination (replaces the first two paragraphs)
On POPE the deployed configuration obtains the best F1 on all three partitions among same-backbone methods (91.1 / 89.5 /
88.3, five Stage-II seeds), with image-clustered paired differences reported in Table 13. It does not lead the other four
measures: OPERA has the lowest CHAIR (17.6 / 12.3 vs 32.8 / 17.8), VTI the highest AMBER-d F1 (88.5 vs 87.1), and ASD/AOD
ties the best MMHal score (4.1 vs 3.9). The deployed caption path (S-CRD) leaves CHAIR within seed noise of the backbone
(32.8 ± 1.7 vs 33.4 ± 2.1) while lowering COCO object recall from 68.5 to 60.8 (Table E5); OPERA's CHAIR advantage comes
with 47% shorter captions and recall 47.1. We therefore claim an improvement in object-presence discrimination, not in
open-caption hallucination.

## §V-B Reasoning (replaces the paragraph)
GROUND's reasoning accuracy equals the frozen backbone on every benchmark (paired differences within ±0.3 pp, all
non-inferior at a 1 pp margin; Table 13). MR-MKG, which retrieves external knowledge, leads five of six benchmarks; the
Stage-II mixture includes the training splits of A-OKVQA, OK-VQA, GQA, ScienceQA-IMG and MuSLR, so these evaluations are
supervised same-dataset results, not zero-shot transfer; MMMU is the only unseen benchmark.

## §V-D Ontology consistency and activated constraints (replaces Table 7 text)
Under the strict checker the deployed captions reach OCR-in 70.2 ± 2.2 and OVC 0.4 (Table 5). Among caption responses that
exercise a held-out disjointness family, the deployed configuration has the lowest opportunity-normalised violation rate
(1.14 ± 0.24% per opportunity, mean of per-run ratios; 1.145% as a ratio of means) and the highest conditional consistency
(96.5%), versus 1.41% / 92.6% for the backbone and 1.23% / 94.4% for KG/Ontology-RAG (Table 7). The legacy runtime's 1.45%
reported in the reviewed version did not beat the backbone on this normalised rate; the two conventions are both shown.
Subsumption activations remain rare (≤ 0.8 per 500 captions) and role axioms are not evaluable from text.

## §V-G Geometry (replaces the fidelity paragraph)
The deployed geometry satisfies 95.5% of subsumption, 100% of disjointness and 93.5% of role-translation predicates exactly
(overall 0.954; the five independent fits average 0.957; Table 11). The no-cone and fixed-curvature fits are identical to
the full fit per seed because the cone term touches only the hyperbolic parameters and the loss is additive (verified by a
gradient test); the hyperbolic factor therefore contributes nothing to box fidelity and enters generation only through the
compatibility target's hierarchical term. Cone-only has no box predicate and no fidelity. Downstream differences among the
gate-passing variants (Table 10) are Stage-II retraining noise on an identical Euclidean geometry.

## §V-I Development sweeps (replaces the β0 sentences)
All three sweeps are flat within seed noise on development data (GQA-dev 76.0–76.3; OCR-in 40.7–41.3, CHAIR_s 32.8–33.7
across β0); the deployed values are operating choices, not optima.

## Table 6 text
Every response yields extracted assertions (C_ext = 100%); the deployed linker never abstains, so C_link = C_elig = 100% by
construction; 1.9 ± 0.6% of linked assertions pass the local check at margin 0.05 and no response passes joint verification
(P_joint = 0 in all five runs): the certificate is a diagnostic, not a deployed guarantee.

## Limitations (replacement list; each item backed by a file in this run)
1. The POPE improvement is a recall gain from binary claim fusion (yes-rate 46.6% vs 41.0%; adversarial precision drops 93.1 → 88.1) and, on development data, evidence-only fusion without any T-Box reasoning reaches 93.8–94.0% vs 94.0% for the deployed rule (E2 DEV fits); on the test set the deployed rule beats evidence-only fusion by +0.14 pp accuracy [95% CI −0.26, +0.56] and +0.07 adversarial F1 [−0.50, +0.62] (5,000 paired questions, image-clustered bootstrap): the ontology's contribution to the binary path is indistinguishable from zero (E2, Table 13).
2. The caption path does not improve the quality–coverage trade-off: CHAIR is within seed noise of the backbone while COCO object recall falls from 68.5 to 60.8; the span penalty suppresses supported tokens at least as strongly as unsupported ones (E5, E5b).
3. The mention-to-entity linker never abstains (every completed assertion is attached to the max-evidence entity), so the certificate's eligibility is 100% by construction; 1.9% of linked assertions pass the local check and no response passes joint verification (Table 6).
4. 19% of lens-derived ABox entities (POPE seed-0 traces, 22,436 entities) carry a non-physical label under the strict mask — the determiner 'a', colours ('yellow', 'red'), materials ('leather', 'plastic'), 'sky', 'water' — so entity evidence is partly lexical noise (E6 entity-quality audit).
5. The hyperbolic factor does not affect box fidelity (identical fits with and without cone loss) and the deployed POES scale is 0; neither contributes to the deployed numbers.
6. The earlier oracle-routing and oracle-ABox rows were inert for POPE/captions (gold-answer-text concepts; key mismatch); they are replaced by defined oracles (E6).
7. Reasoning benchmarks except MMMU are supervised same-dataset evaluations; GROUND equals the frozen backbone; MR-MKG leads.
8. No human validation of axioms, assertions, entity links or visual support has been performed; three blinded packets are prepared.
9. One backbone family at scale (Qwen2.5-VL-7B); LLaVA-1.5 replication under the current rule is reported in E9 when complete.
10. Timing of the nonzero-POES path (E11b) is measured on cards shared with other users and is an upper bound.
