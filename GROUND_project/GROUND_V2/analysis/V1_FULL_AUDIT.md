# V1 full audit (Stage A of the V2 revision)

**Scope.** The audit covers V1 PDF `GROUND_V1/paper/FINAL_GROUND_V1.pdf`, its sources (`GROUND_V1/paper/sections`), its 36 labelled tables and figures, every generator script (`GROUND_V1/code`, the vNext `scripts/`), and the saved predictions under `experiments/ground_vnext_20261010T021748Z/ontocontrol`.

**Reproducibility check.** Every V1 analysis script was re-run from saved predictions and all `results/TABLE_DATA/*.json` were hash-compared (`code/evaluation/v2_audit_rerun.sh` → `analysis/v1_rerun_hashes.txt`). Any difference is listed in §3.

**Common configuration** (unless a row says otherwise):
- Backbone: Qwen2.5-VL-7B-Instruct, frozen, bf16, greedy.
- GROUND evidence checkpoint: `gx23_s0` (region lens shared by `gx23_s0–4`).
- Images: 450 COCO-train2014 (150 DEV / 300 TEST).
- Thresholds and calibrators fitted on DEV.
- Statistics: image-clustered paired bootstrap (10,000 resamples, numpy seed 0) with Holm correction; exact McNemar.

## 1. Item-by-item audit

| V1 item | Research question | Model / checkpoint | Data / split | Config & prompt | Generator → artefact | Uncertainty | Reproducible | Fair? | V2 status |
|---|---|---|---|---|---|---|---|---|---|
| Tab. main_accuracy / main_conflict | In-context vs compiled vs per-leaf, 6 COCO-based splits | 7B; B2 compilers 7B / 32B / 32B-CoT (text, 4-bit); OWLv2 | o1, o2, WordNet, OI, o1/o2-misleading; TEST | B0/B1/B1-c prompts in `oc_baselines.py`; compile prompts in `oc_llm_compile.py` | `v1_main_results.py` → `main_results.json` | image bootstrap + Holm | yes (re-run) | yes: same evidence for B2; parser fixed for all | kept; V2 adds category-level CIs |
| Tab. paired_compiler | Where ONTO and 32B-CoT differ | as above | 6 splits | identical V1 (A4) evidence | `v1_paired_vs_compiler.py` | McNemar, image CI | yes | yes | kept |
| Tab. equivalence | Practical equivalence vs 32B-CoT | as above | 6 splits | ±1-pt margin | `v1_equivalence.py` | two-way bootstrap, TOST | yes | margin chosen **after** seeing results | relabelled **historical/exploratory**; V2 pre-registers a margin for new confirmatory data |
| Tab. strong_prompt | Does an instruction fix in-context failure? | 7B | o1, o1-misleading | `OC_STRONG` | `v1_strong_prompt.py` | image CI | yes | yes | kept |
| Tab. bool | Boolean scene concepts | 7B evidence; compilers 7B / 32B / 32B-CoT (2,400 tok) | o1-Bool (27 concepts, from o1) | V1 fuzzy min/max decision | `v1_bool.py` | image + two-way | yes | normaliser applied to all compilers | **decision rule replaced** by V2 three-valued semantics (M3); 27 concepts correlated → V2 adds the independent Bool-V2 population |
| Tab. lvis (reused) | Long-tail vocabulary | 7B + lens, A0 rule | LVIS val2017, per-question definitions | A0 | `oc_lvis_analyse.py` | image CI | yes | name-conflict family adversarial by construction | kept, with the adversarial construction stated |
| Tab. compute_matched | Large models / direct CoT | 7B, VL-32B (4-bit) | 800-q subsets (o1, o1-mis, OI) | direct CoT 320 tok → retry 1,024 | `v1_compute_matched.py` | McNemar | partially: VL-32B direct-CoT retry was still running; VL-32B on OI missing | budget unfair until retry | **completed in V2** (M4) |
| Tab. seeds | Checkpoint stability | gx23_s0–4 | 4 splits | calibrators refit per checkpoint | `v1_seeds_and_oi.py` | SD over 5 checkpoints | yes | checkpoints share the lens → not training variance | kept, relabelled |
| Tab. aggregation | A0–A4, sequential | evidence as above | 4 splits, DEV & TEST | A4 selected on DEV mean over o1/o2/WN | `v1_aggregation.py` | none (point estimates) | yes | Open Images untouched by selection | kept; sequential now reported for A4 |
| Tab. selective | Detector only when uncertain | A1 + OWLv2 | 4 splits | δ chosen on DEV | `v1_selective.py` | none | yes | yes | kept as adaptive-acquisition evidence (candidate D) |
| Tab. name_intervention, rename_draws | Name-attributable change | 7B; compilers | o1/o2 renamed questions; neutral ×3, misleading-absent ×3, misleading-present ×2 | original-DEV thresholds | `v1_name_intervention.py`, `v1_rename_draws.py` | image CI; two-way for draws | yes | yes | kept (core V1 strength) |
| Tab. style_robustness | Rule wording | 7B; 7B and 32B-CoT compilers | o1 | 4 styles | `v1_style_robustness.py` | image CI | yes | yes | kept |
| Tab. w6_symbolic / coverage / unions / corruption, Fig. w6 | Fragment boundaries, missing evidence | cached evidence | o1 TEST | closed world vs three-valued (flat) | `v1_difficult_cases.py` | 20 draws | yes | abstainer comparison at matched coverage added late | superseded by V2 unified semantics + property tests |
| Tab. stress | Compiler behaviour on invalid / deep definitions | 7B / 32B / 32B-CoT (text) | 30-concept stress set | INVALID allowed | `v1_stress.py` | counts only | yes | small (9 invalid) | V2 enlarges it and adds certificate checks |
| Tab. leakage | 41 OK-VQA-overlap images | – | 4 splits | – | `v1_leakage_sensitivity.py` | – | yes | – | kept; V2 adds a fresh val2014 confirmatory set |
| Tab. cost_scenarios, Fig. cost | Workload-dependent cost | units from different runs | – | composed totals | `v1_cost_model.py` | none | yes | **inconsistent units** (see §2) | **replaced** by measured end-to-end workloads (M8) |
| Fig. backbones (reused) | Cross-backbone | LLaVA-1.5-7B, InternVL2.5-8B, plain weights | o1/o2 | A0-style; B2 uses Qwen lists | `oc_generality_analyse.py` | image CI | yes | best baseline = best of B0/B1-c/B2-7B only | kept, wording narrowed |
| Fig. robust, Tab. noise (reused) | Ontology corruption, evidence noise | A0 | o1/o2 | – | `oc_robustness.py`, `oc_noise_robustness.py` (re-run after parser fix) | 10 draws × 5 ckpt | yes | yes | kept |
| Fig. examples (reused) | Qualitative | A0 | o1 TEST | – | `generate_all_paper_artifacts.py` | – | yes | compares only against B2-7B | V2 redraws against B2-32B-CoT |
| Tab. hall, reason, ontology, gablation, domain, muslr, gpaired; Figs. gap, gabl, pareto; Tab. eff (reused) | Trained GROUND MLLM | gx23 configs A/B; baselines VCD, OPERA, SPIN, VTI, ASD, AOD, MR-MKG, KG-RAG, DL verifier | POPE, CHAIR, AMBER, MMHal, GQA, SQA, MMMU, MuSLR, medical | earlier rounds (E26–E57) | `build_paper_tables*.py` | 5 runs, Holm over 70 | yes (earlier audits) | GROUND-TL is task-adapted | M10 diagnosis in V2 |

## 2. Inconsistencies found (investigated, not guessed)

1. **Cost table (M8).**
   - *Symptom.* B1-c with 7B costs 2,052 GPU-s on the o1 workload, while VL-32B costs 1,736 GPU-s.
   - *Cause.* The two totals mix different unit definitions.
     - The 7B in-context total adds a measured image prefill per image (2.61 s, which includes zip read, decoding and pre-processing in the profiling process) to 0.388 s per question.
     - The VL-32B unit (`s_B1_compiled` from `oc_baselines.py`) is the time of the *second and later* calls on an image, after the image prefix is cached, so it excludes the prefill. The VL-32B total therefore omits the prefill, which makes the 32B model look cheaper.
     - The 2.61 s 7B "prefill" is not comparable either to the 200 ms decode-time prefill in the GROUND MLLM efficiency table, which excludes image loading.
   - *V2.* All components are re-measured end to end in one process per model (`oc_v2_leaves.py` stage timings; `v2_cost_measure`).
2. **Direct CoT budget (M4).** At 320 tokens, 35% of VL-32B outputs were truncated. Retries with 1,024 tokens started in V1 and are completed in V2.
3. **Positive-class "ECE 0.23" (M7).** Within positives the outcome is always 1, so this quantity is `1 − E[p | y=1]`. It measures the positive-class confidence shortfall, which is driven by small objects, not calibration. Details in `results/CALIBRATION_ANALYSIS.md`.
4. **Boolean semantics (M3).** The V1 fuzzy min/max decision and the V1 crisp Kleene missing-evidence analysis used different rules. V2 proves the fuzzy rule *is* a banded Kleene rule (P12) and uses a single semantics.
5. **Monotonicity (M2).** V1 P4 is false in the three-valued system. The counterexample is now a unit test.
6. **Test reuse.** V1 TEST sets were inspected repeatedly. V2 treats them as *historical*, and all V2 claims are re-checked on a fresh, frozen val2014 confirmatory set (`ontocontrol/v2/images.json`, built before any model ran on it).

## 3. Re-run hash comparison (measured 2026-10-13 01:08 UTC)

**Result.** All 16 V1 analysis scripts were re-run, and the TABLE_DATA hashes were compared (`analysis/v1_rerun_hashes.txt`). Every file is byte-identical except these three:
- `compute_matched.json`
- `name_intervention.json`
- `cost_model.json`

**Why they differ.** All three read the direct-CoT outputs through `load()`. At re-run time, the 32B direct-CoT truncation retries (V1VDRx, V1VDRxlex) were still writing their retry files, so the inputs had changed.

**Conclusion.** The differences come from new inputs, not from non-determinism. The final V2 numbers for these rows are recomputed after the retries finish.
