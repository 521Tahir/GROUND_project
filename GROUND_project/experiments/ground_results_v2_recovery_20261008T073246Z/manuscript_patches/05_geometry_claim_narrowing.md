# Patch 05 — Mixed-curvature geometry claim (Abstract, §III-B, §V-G Table 10/11, Limitations) — CLAIM NARROWING
Evidence: geometry_dependency_audit.json (code-level + P4), results/P4_geometry_dependency/*, tests/naacl/test_geometry_coupling.py.
1. Table 10: identical fidelity for full / single-space / fixed-curvature is a property of the box metric and loss (the cone term touches only
   the hyperbolic parameters; Euclidean parameters receive identical gradients). It is NOT evidence for mixed-curvature superiority; present
   the three rows as one, or drop the comparison, and say why.
2. P4 (fixed deployed weights, seed 0): setting every Poincaré point to the origin, or permuting the concept→point assignment, leaves 300/300
   DEV binary answers and fused probabilities, the AGCA bias statistics (mean |b| 0.310, max 9.875) and 60/60 DEV captions byte-identical
   (curvature-constant ablation: pending). The hyperbolic factor is therefore not load-bearing on the deployed inference path (η = 0): the
   only consumers are the POES energy (inactive) and the offline-fitted compatibility signatures.
3. Rewrite: the method's operative geometry at deployment is the Euclidean box factor (membership, certificate margin, closures) plus the
   rank-r signature target; the product-manifold formulation is retained as a training-time regulariser whose downstream contribution we
   could not detect. Move "mixed-curvature" out of the contribution list; add to Limitations.
