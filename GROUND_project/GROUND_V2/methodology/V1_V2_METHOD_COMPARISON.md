# V1 → V2 method comparison

| Aspect | V1 | V2 | Why it changed (reviewer issue) |
|---|---|---|---|
| Decision rule, flat concepts | `max_{c∈L(Q)} p(c) > τ` | Banded leaf decisions + exact three-valued value. Equals V1 when `τ_lo = τ_hi = τ` (P2) | One semantics everywhere (M3) |
| Decision rule, Boolean concepts | Gödel min/max score `> t` | The same banded rule. V1's rule = banded strong-Kleene with band `[t, 1−t]` and U→YES (P12); equal to the exact value only on unate formulas, and V2's DEV-selected band need not be symmetric | V1 used different rules for accuracy and for missing evidence (M3) |
| Missing evidence | Crisp rule, inconsistent with the Boolean scoring | `U` leaves under the same exact value | M3 |
| Compiler statuses | `v1_fragment_compiler.py`: ok / invalid / partial. "Invalid" was described as "outside F **or inconsistent**" | ok / partial / **rejected** with a reason, in the single code path used by every result. Rejected = outside the implemented fragment, explicitly *not* a claim of inconsistency (a cyclic definition is satisfiable). Scene formulas carry missing operands as leaves | M2 (the P1 statement and the meaning of invalid) |
| Partial ontologies | Status existed in `v1_fragment_compiler.py`, but no benchmark contained partial concepts | External names → partial, in every result path. Open reading (never NO) is evaluated on Retail (H3) | M5 (realistic ontologies contain ungroundable members) |
| Ontology change | Stated in prose ("an edit recompiles only the edited concept and its dependants"), with no proof, test or measurement | Incremental over the reverse-dependency closure; cached evidence reused (P10) | M1 (candidate C) |
| Output | Answer | Answer + certificate, with an independent verifier (P11) | M1 (candidate A) |
| Monotonicity claim (P4) | "Increasing a leaf probability, or adding a member to L(Q), can change the answer only from NO to YES" (flat concepts). This is false once evidence can be missing (a new member without evidence gives UNKNOWN), and edits can also remove members | Three separate statements: flat monotonicity; information monotonicity; edits are not monotone | M2 |
| Complexity claim | `O(|T_u| + Σ|operands|)`, which ignores the size of the output sets | Linear in input + output size; output can be `Θ(|N_u||V|)` | M2 |
| Calibration reporting | Pooled ECE; positive-class ECE presented as miscalibration | Class-conditional ECE with recall framing, AUROC, reliability diagrams, source disagreement, shift test on fresh images | M7 |
| Evaluation data | Generated o1/o2, WordNet, Open Images, LVIS (TEST examined) | + external Google Product Taxonomy on fresh val2014 images, Bool-V2 with held-out templates, edit streams; frozen confirmatory protocol | M5, M9, test reuse |
| Evidence for new results | Fused with the trained GROUND region lens | A4-plain (plain MLLM + detector); no trained GROUND component | Isolates the ontology layer |
| Equivalence margin | ±1 point chosen after seeing the data | Labelled *historical*; a ±1.0 margin pre-stated in the frozen protocol for the new data | M6 |
| Trained GROUND MLLM | Main system in V1-era drafts | Secondary; gaps diagnosed and scope revised (no new win claimed) | M10 |
