# GROUND-ONTO ACL revision — final report

Date 2026-10-23. Branch `ground-v2`. Every number below is copied from a program-written file named in brackets; the manuscript cites the
same values through macros. Deliverables are listed in section F.

## A. Weakness resolution summary
Full detail per weakness (original issue, change, evidence, files, verification, status, remaining limitation): `GROUND_V5_Weakness_Resolution_Report.md`.

| W | Final status | One-line evidence |
|---|---|---|
| W1 novelty | partly resolved | literature audit (47 works): nothing new in isolation, five "new in combination" claims; pre-registered extension (decision family, UNKNOWN kinds, certified tier, detector-conditioned acquisition) with its own fresh confirmatory round |
| W2 exactness | resolved as a guarantee; negative as an accuracy claim | stress suite 58 + 7 xfail; Kleene undetermined where exact is determinate in 15.2 % of random non-unate cases; on the benchmark HV5-4 fails (0.49 % differ) |
| W3 contradictions | resolved | both were hand-altered cells; 11 altered blocks reverted; V3 JSON recomputed, 0 differences |
| W4 generalisation | partly resolved | third fresh round (600 new images, 72 concepts, T11–T12); out-of-domain data remain a limitation |
| W5 NL interpretation | resolved as a boundary | translators re-scored by SAT equivalence; controlled comparison; translation is an entry point, not certified |
| W6 certificates | resolved | 23-test certificate audit; verifier independence proven; one robustness gap documented (malformed inputs raise instead of REJECTED) |
| W7 latency | resolved as a trade-off | MLLM-only batched ≈ B1-c cached (W1) and cheaper (W2–W4); two-source pays the detector pass |
| W8 organisation | resolved | one structure, one Limitations section, architecture figure, 0 unresolved refs/cites |
| W9 reproducibility | resolved (URL placeholder) | protocol + reproducibility reports, registry (4,448 rows), one-command strict build |

## B. Experimental comparison (TEST, deterministic inference; intervals are two-way 95 % bootstrap)
| Setting | Original GROUND-ONTO V3 (frozen) | GROUND-ONTO V5 (this revision) | Strongest baseline | Logical validity | Evidence cost | End-to-end latency | Uncertainty |
|---|---|---|---|---|---|---|---|
| PartialMix (Stage A, 2,273 q, three-state) | 94.5 % [v3_heldout.json] | 97.2 % post-hoc [v5_confirmatory_v3.json] | crisp own variant 96.6 (V3) / WMC 95.8 | every V3 answer certified; V5: certified subset reported | proof-guided 12.6 queries (Bool-V3) | V3 1.03 s W1 vs B1-c cached 0.26 s [cost_fair] | Δ vs controls ≥ +41 [+30, +53] |
| Bool-V3 (Stage A, 3,196 q, forced) | 90.3 % | 92.5 % post-hoc | WMC 91.6 (beats V3 band, −1.25 [−2.57, −0.03]); B2-32B-CoT 87.0 | as above | eig_det 8.6 vs proof 12.6 (post-hoc) | as above | HV3-3 Holm ≤ 0.0005 |
| PartialMix-V5 (Stage B, 2,400 q, three-state, confirmatory) | — | **97.75 %**, 64.5 % certified at 98.5 | best control 60.6; WMC 97.75 (tie); crisp 97.6 | certified subset with bound \|leaves\|·0.05 | — | two-source 4.59 s W1 / MLLM-only 0.24 s vs B1-c cached 0.22 s [v5_cost.json] | HV5-1 Holm 0.001; HV5-2a 0.001, HV5-2b 0.0032 |
| Bool-V5 (Stage B, 3,200 q, forced, confirmatory) | — | **94.38 %**, 90.2 % certified at 95.9 | B2-32B-CoT 87.75 (44/72 exact formulas); B1-c 67.9; WMC 94.38 (tie) | as above | eig_det 8.47 vs eig 11.50 vs proof 12.25 queries (HV5-5 holds) | W4: two-source 5.37 s, MLLM-only 1.15 s, B1-c cached 2.83 s | HV5-3a/b Holm 0.001; HV5-4 fails (p = 1.0) |

## C. Novelty evaluation
New only in combination (never claimed otherwise in the paper): (1) the end-to-end contract user ontology → exact three-valued verdict over
perceptual unknowns and definitional free names → independently verified certificate keyed to the dependency closure; (2) the derived
definitional/perceptual UNKNOWN taxonomy; (3) a decision family that lets calibrated probabilities drive YES/NO while UNKNOWN stays a semantic
verdict (bounds over free names), member chosen by DEV-only cross-validation under a pre-registered order; (4) a certified tier composing
conformal leaf guarantees through exact logic with the bound |leaves(f)|·α; (5) a prior-free proof-guided acquisition order with an
answer-preservation theorem. Established prior work credited: Bruns–Godefroid thorough semantics, CLEVR-POC possible-answer sets, Eiter et al.
2022 calibrated-perception-to-ASP, Logic-LM/LINC/SatLM, Scallop/aProbLog/LTN semiring and t-norm families, Maua–Cozman credal bounds,
CRC/LTT and COLEP/TRON, ELK incremental reasoning, certifying algorithms. Not novel: independent verifier, incremental recompilation,
ERROR-on-budget, prefix caching/batching, information-gain ordering, detector priors. Details: `GROUND_V5_Novelty_Assessment.md`.

## D. Manuscript changes
Structural: one body (Abstract, Introduction, Related Work, Problem, System, Guarantees, Protocol, Results Stage A, Results Stage B, Post-hoc,
Discussion, Ethics, one Limitations, Conclusion) + appendices A–G (algorithms, prompts, protocol/deviations/audit, first confirmatory round,
historical benchmarks, separately trained generator, extra tables); 86 pages; the architecture figure exists and is referenced; all 26 missing
citation keys resolved; 0 unresolved references. Methodological: Stage-B method, guarantees (Prop. reduce/special/partial/mono, Thm bound,
Prop. deffinal with the audit's qualifications), protocol and hypotheses. Numerical: every number a macro from program output; 11 altered table
blocks reverted; checker fails the build on any typed numeral. Presentation: "new only in combination" framing, propositional-fragment wording,
negative results in the abstract, results, "What did not improve", discussion and limitations.

## E. Final readiness assessment
See `GROUND_V5_Final_ACL_Review.md` for the independent review (scores and blockers). Author-side assessment: the manuscript compiles cleanly,
every quantity is traceable, both confirmatory rounds are pre-registered, and the negative results are reported. Known blockers for ACL: length
(83 pages; a conference version needs a hard cut to the main body with appendices), the public artifact URL, and the reviewer's likely
objection that the extension is incremental and that out-of-domain generalisation is untested. Independent review scores (out of 5): novelty 3, technical soundness 3, mathematical rigor 4, experimental validity 3, baselines 3,
significance 3, generalization 2, clarity 2, reproducibility 4; **overall 3 (borderline)**. The reviewer's blockers, in their order: (i) the
86-page document has a ~45-page main body; an 8-page ACL version must be cut and forces a choice between the V3 and V5 stories; (ii) the A5
calibrator and the conformal thresholds share the development leaf instances, so the certified-tier bound's exchangeability assumption holds
only approximately (now stated as a caveat in Guarantees and Limitations); (iii) generalization: 80 COCO classes, one taxonomy publisher, no
human-authored ontology, Qwen-only, no operating-point transfer test; (iv) incremental novelty is a plausible rejection ground. Minimal next
steps the reviewer names: the 8-page version keeping the negatives; split DEV between calibrator and conformal fitting (or re-scope the
theorem); a learned decision rule over the same leaf probabilities as a variant; an operating-point transfer test across benchmarks on cached
evidence; one human-authored ontology or a small human three-state labelling study. The paper is therefore not yet a 4/5 submission; it is a
correct, fully traceable long-form manuscript from which the conference version must be cut.

## E2. Second-round review (conference version)
Scores round 1 → round 2: novelty 3→3, soundness 3→3, rigor 4→4, experimental validity 3→3, baselines 3→4, significance 3→3, generalization 2→3,
clarity 2→3, reproducibility 4→4; **overall 3 → 4 (weak accept), conditional** on four corrections that have since been applied (executed
selection rule disclosed as a deviation; false sentence removed; V5 lock commit and decide.py deviation listed; Bool-V5 bound reported as
vacuous). The round-2b verification confirms all four conditions met: **final overall 4 (weak accept)**, criterion scores unchanged (`GROUND_V5_Final_ACL_Review_round2.md`). Remaining paths the reviewer names for a
clear accept: a non-Qwen evidence source and a ~200-question human three-state labelling study.

## F. Deliverables (`GROUND_V5_ACL_Revision/`)
`GROUND_V5_ACL_Revised.tex` (self-contained, 106 inlined inputs; figures in `release/figures/`, bib files in `release/`), `GROUND_V5_ACL_Revised.pdf`
(86 pp.), `GROUND_V5_Weakness_Resolution_Report.md`, `GROUND_V5_Experiment_Verification_Report.md`, `GROUND_V5_Novelty_Assessment.md`,
`GROUND_V5_Methodology_Verification.md`, `GROUND_V5_Experimental_Protocol.md`, `GROUND_V5_Reproducibility_Report.md`,
`GROUND_V5_Final_ACL_Review.md`, `audit/` (stage-1 audit, table provenance, block diffs, prose audit, drafts), `tests/` (125 + 7 xfail),
`registry/results_registry.csv`, `paper/` (sources, `build.sh --strict`, `flatten.py`). Originals untouched: `GROUND-Final.tex`, `GROUND_Paper.pdf`,
`GROUND_V3/`, `GROUND_V2/`, `GROUND_V1/`.
