# Advisor-round figure and table index (Suggestion-2.txt → artefact)

Generated artefacts live in `reports/figures/paper/` (PDF + PNG, one style: `scripts/figures/style.py`). Every number
in a figure is read from a metrics JSON under `$GROUND_RESULTS`; regenerate everything with
`scripts/figures/make_all.sh`. Register rows: E45–E53 (`docs/EXPERIMENT_REGISTER.md`); prose: `docs/RESULTS_DRAFT.md`
§5.25–§5.31; tables: `reports/manuscript_tables.txt` XXVII–XXIX.

| # | Advisor suggestion | Artefact | Status |
|---|---|---|---|
| 1 | Latent-space visualisation (PCA / t-SNE / UMAP, backbone vs GROUND, 5 categories) | `fig_latent` + Table XXIX [E45] | done |
| 2 | Poincaré cone visualisation before / after training | `fig_poincare` (disc + cone test over all ⊑ axioms) | done |
| 3 | Euclidean box visualisation (subsumption, disjointness, roles) | `fig_boxes` | done |
| 4 | Hidden-state movement under projection (cosine before / after) | `fig_poes` + Table XXIX [E47] | done |
| 5 | Attention heat-maps (original vs ontology-biased) | `fig_attention`, `fig_attention_stats` + Table XXIX [E48] | done |
| 6 | Decoder probability shift (CRD) | `fig_scrd` + Table XXIX [E49] | done |
| 7 | Hallucination examples with ontology explanation | `fig_qual_pope` (8 POPE cases), `fig_qual_captions` (4 caption cases); more in `reports/qualitative_cases.md` | done |
| 8 | Failure cases | rows marked "failure" in `fig_qual_pope` / `fig_qual_captions` | done |
| 9 | Complexity table (params / FLOPs / training / inference) | `reports/complexity_table.md`, Table XI-b | done; FLOPs attribution rows pending (E43fl_*) |
| 10 | Memory overhead | `fig_runtime` (peak GB panel), `reports/complexity_table.md` | done |
| 11 | Runtime (ms/token, tokens/s, latency) | `fig_runtime`, Table XI | done |
| 12 | Scalability with ontology size | `fig_scaling` (E12, 1k–100k concepts) | done |
| 13 | Ontology-size sensitivity | `fig_coverage` (E09 coverage 25–100% and corruption; E41 fidelity) | done |
| 14 | Router top-1 / top-5 / top-k accuracy | `fig_confusion` (right panel) + Table XXIX [E52] | done |
| 15 | Component analysis (all combinations) | `fig_components`, Table XXVII; retrained ablations Table VII | 4 of 6 grid cells landed |
| 16 | Hyper-parameter sensitivity (β, λ, η, top-k, dimension) | `fig_sweeps` (λ, k, β₀; η pending), `fig_dims` + Table XXVIII (d = 64/128/256; pending E51 chain) | partial |
| 17 | Geometry comparison (Euclidean / hyperbolic / product) | `fig_geometry` (E08 variants) | done |
| 18 | Reliability diagrams | `fig_reliability` (ScienceQA / A-OKVQA / MMMU; backbone, GROUND-X, VTI) | done |
| 19 | Concept confusion matrix | `fig_confusion` (left panel) | done |
| 20 | Statistics (CIs, effect sizes, bootstrap) | `fig_forest` (E39 clustered CIs, Holm), Table XIII / XXII | done |
| — | Extra baselines (BLIP-2, InstructBLIP, Kosmos-2, Molmo, MiniCPM-V, Phi-4) | not run (optional in the advisor list); existing: LLaVA-1.5/NeXT, InternVL2.5, mPLUG-Owl2, VCD, OPERA, SPIN, VTI, AOD, MR-MKG, KG-RAG, post-hoc verifier | deferred |

Honest outcomes a reader will see in these figures: the ontology projection does not increase category separability
(E45); AGCA barely changes attention (E48); S-CRD penalises present objects more often than hallucinated ones
(E49); the hyperbolic cones are saturated (E46, Limitation 13). These are reported, not hidden (CLAUDE.md R4).
