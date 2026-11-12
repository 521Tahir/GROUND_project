# ROOT_CAUSE_ANALYSIS — why GROUND does not lead every metric (all statements backed by runs)

| Weak metric (gap vs best same-backbone) | Cause class | Evidence | Consequence for vNext |
|---|---|---|---|
| CHAIR_s −15.2 / CHAIR_i −5.5 vs OPERA | (a) decoding-length trade-off of the baseline; (b) genuine limitation: GROUND's decoder constraint does not reduce hallucinations beyond the backbone | OPERA: 81 words, recall 47.1; GROUND/backbone: 153 words, recall 61-70. Released S-CRD: CHAIR ties backbone on the untouched pool and costs 5.7 pp recall; 65% of its penalties hit present objects; visual ABox score cannot separate hallucinated from gold objects; the LM's own yes/no margin can (Cursor: margin < −4 → 21/23 hallucinated on DEV) | the hallucination signal must come from grounded verification, not from the lens; ontology must add something on top to count |
| AMBER-d −1.4 vs VTI | limitation | claim fusion = evidence-only fusion; AMBER relation/attribute questions are outside the existence-claim branch | needs a mechanism for non-existence claims |
| MMHal −0.2 vs AOD | noise-level | 96 questions, judge variance | low priority |
| Reasoning −1.2 to −7.1 vs MR-MKG | capacity / training mismatch, not ontology | deployed GROUND trains 20.7M module params; GROUND-TL (LoRA r=64 + modules, same data/epochs as MR-MKG) reaches MR-MKG (wins MMMU +0.2, MuSLR +1.0; ties within 0.2 elsewhere; loses A-OKVQA −1.0) | adopt task-LoRA base; but it costs POPE-A (85.8) and CHAIR (35.2) |
| Ontology-specific value | limitation | E3 axiom intervention: selective but label-inert fused log-odds shift (−0.15/−0.18); caption path null; shuffled/random ontology ≈ full on most metrics; hyperbolic factor has zero effect | the paper's central claim needs a mechanism where removing the ontology changes outputs |
Implementation faults found and fixed (no longer causes): CRD state carry-over, hidden axiom copy in the E3 swap, LLaVA first-token collapse, dummy/identity-mixed table values.
