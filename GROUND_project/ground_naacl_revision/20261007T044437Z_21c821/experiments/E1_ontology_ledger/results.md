# E1/T01 — Table 1 candidate ledger (instrumented rebuild)

| Axiom type | Proposed | Accepted | Rejected: semantic (automated) | Rejected: coherence | Unresolved |
|---|---|---|---|---|---|
| Subsumption C ⊑ D | 35,648 | 31,130 | 4,518 | 0 | 0 |
| Disjointness C ⊓ D ⊑ ⊥ | 165,842 | 4,147 | 161,675 | 20 | 0 |
| Existential C ⊑ ∃r.D | 18,594 | 12,639 | 5,955 | 0 | 0 |
| Total | 220,084 | 47,916 | 172,148 | 20 | 0 |

- All 'semantic' decisions are AUTOMATED admission filters (sense-mapping, WordNet relatedness, person-role exclusion, VG min-count >= 5, VG within-image co-occurrence <= theta_dj=0.02, ConceptNet weight >= 2, curated NON_DISJOINT root list). NO human semantic review was performed: HUMAN_REVIEW_REQUIRED (blinded packets prepared under annotations/).
- Coherence rejections = TBox.validate(): 1 declared pair inconsistent with the hierarchy + 19 pairs that made a retained concept unsatisfiable; the validator is the project's own EL⊥ closure checker, not an external reasoner (E1 re-checks with HermiT via owlready2).
- Candidates 'proposed' = unique unordered pairs/triples emitted by any generator BEFORE filtering; sibling pairs under parents with > 60 children (54 parents, 726,800 pairs) were never proposed by the generator (scope exclusion, not a rejection).
- Frozen artifact check: concepts, subsumption and role axioms are reproduced exactly by the instrumented rebuild; disjointness reproduced exactly as an unordered set (frozen file stores 4,148 entries = 4,147 unique pairs; (animal, plant) appears in both orientations). The curvature-subtree label assignment (subtree_of) of the frozen file is NOT reproduced by the current builder (different partition) — provenance of that field is UNVERIFIED; it affects only which concepts share a learned curvature, not the axioms.
- Unresolved = 0 because the pipeline has no pending-review state; this is a statement about the automated pipeline, not evidence of exhaustive validation.
