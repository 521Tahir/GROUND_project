# Baseline fairness audit — GROUND V2 (M4)

This audit extends `GROUND_V1/analysis/BASELINE_FAIRNESS_AUDIT.md`, whose principles still apply:

- every baseline receives at least the information GROUND-ONTO receives;
- every scored baseline gets its own DEV threshold;
- generation is greedy;
- unparseable outputs are counted as errors and reported separately.

Prompts are quoted from the scripts in `scripts/vnext/` (worktree `experiments/ground_vnext_20261010T021748Z`).

## 1. Methods: what each one sees and how it decides

There are two kinds of systems, which are **not** interchangeable conditions:

- **(a) direct vision-language models**, which answer from the image and the definition;
- **(b) text-only compilers**, which turn the definition into a leaf list or formula that a separate visual verifier then scores.

| Method | Kind | Model / checkpoint | Sees the ontology as | Visual evidence | Decision | Prompt (source) |
|---|---|---|---|---|---|---|
| B0 no definition | (a) | Qwen2.5-VL-7B-Instruct (bf16) | name only | the model itself | DEV threshold on the yes/no margin | `Is there a "{Q}" in the image? Answer yes or no.` Retail: `Is there an item of the product category "{Q}" in the image? …` (`oc_baselines.py`) |
| B1 rules in context | (a) | same | the exact rules of Q and of everything Q depends on (oracle retrieval) | same | DEV threshold | rules text + the B0 question |
| B1-c compiled list in context | (a) | same | the **reasoner's exact** member list (oracle compilation) | same | DEV threshold | compiled text + the B0 question |
| VL-32B B0/B1/B1-c | (a) | Qwen2.5-VL-32B-Instruct, 4-bit NF4 | as above | same | DEV threshold (pre-registered 500-question DEV subset) | identical prompts |
| Direct CoT 7B / VL-32B | (a) | 7B bf16 / 32B NF4 | rules text | the model reasons over the image | parsed `Final answer: yes/no`; none = wrong | rules + question + `Use only the definitions above … Think step by step … finish with exactly 'Final answer: yes' or 'Final answer: no'.` (`oc_direct_cot.py`); 1,024 tokens (V1 started at 320/384, and truncated outputs were re-generated, see §3) |
| B2-7B / B2-32B compile | (b) | 7B text; Qwen2.5-32B-Instruct NF4 | rules text → model-generated list | **identical to GROUND-ONTO** | GROUND-ONTO's rule, own DEV threshold | `Using only these definitions, list every object from the following vocabulary that counts as "{Q}" …` (`oc_llm_compile.py`) |
| B2-32B-CoT compile | (b) | Qwen2.5-32B-Instruct NF4, 900 tokens | idem, with step-by-step expansion and a self-check | identical | identical | `OC_COT` prompt (`oc_llm_compile.py`) |
| B2 on Bool-V2 | (b) | same | rules → Boolean formula, parsed by the shared parser (HARNESS_CHANGELOG) | identical (A4-plain) | the **V2 banded rule** with its own DEV band and U-policy (`v2_heldout.py`) | `OC_BOOL_SFX` prompt |
| CHiLS-name (V2) | (b′) | Qwen2.5-32B-Instruct NF4, **name only, no definition** | LLM subclass list | identical | max subclass probability (× σ(B0 margin) in the `+rw` variant), own DEV threshold | `List every object from the following vocabulary that is a kind of "{Q}" or would usually be called "{Q}" …` (`oc_chils_subclasses.py`) |
| CHiLS-hier (V2) | (b′) | – | the compiled leaves (CHiLS given the true hierarchy) | identical | × σ(B0 margin); without reweighting it **is** GROUND-ONTO V1 | `v2_chils.py`, `v2_heldout.py` |
| OWLv2 only / plain-Qwen only | ablation | OWLv2 / 7B | compiled leaves | one source each | own DEV threshold | – |

**About the CHiLS rows.** They are a *CHiLS-style adaptation*, not the published CHiLS. CHiLS classifies among *K* classes with CLIP and a fixed label hierarchy. Here the task is a binary existence question under a user definition. We keep CHiLS's two mechanisms: superclass → subclass expansion (LLM-generated when no hierarchy is given) and best-subclass scoring with superclass reweighting. Every variant runs on the same calibrated leaf evidence as GROUND-ONTO.

## 2. Same questions, same gold, and paired analysis

| Comparison | Question set | Analysis |
|---|---|---|
| Historical main table | full TEST | paired image-clustered bootstrap with 10,000 resamples |
| Direct CoT and VL-32B | the identical pre-registered 800-question TEST subset (stratified by family × conflict; seed string fixed in the code before any run) | as above |
| Confirmatory (Retail, Bool-V2) | full fresh TEST, the same for every method | image-clustered **and** image × category two-way bootstrap, plus McNemar |

Gold is always computed from the exhaustive labels. It was checked against the shipped ontology for every question (`analysis/gold_check_v2.json`, 0 mismatches).

## 3. Generation budget and parsing (M4)

**Truncation in V1.** Qwen2.5-VL-32B is verbose. With a 320-token cap, 281 of 800 (o1) and 265 of 800 (o1-misleading) outputs stopped before `Final answer`, and they were scored wrong.

**Re-generation.** The truncated outputs were re-generated with 1,024 tokens. Decoding is greedy, so this is identical to a full re-run.

| Benchmark / model | At original cap | Re-generated | Still at 1,024 | Unparsed | Acc. (V1, capped) | **Acc. (complete)** | Mean tokens | Mean s/q |
|---|---|---|---|---|---|---|---|---|
| o1 / VL-32B | 281 | 281 | 0 | 0 | 59.50 | **90.12** | 297.6 | 15.5 |
| o1-misleading / VL-32B | 265 | 265 | 0 | 0 | 60.75 | **86.12** | 290.7 | 15.1 |
| o1 / 7B | 29 | 29 | 1 (repetition loop) | 1 | 80.25 | 83.00 | 174.5 | 5.9 |
| o1-misleading / 7B | 19 | 19 | 0 | 0 | 65.88 | 66.75 | 166.2 | 4.9 |
| Open Images / 7B | 0 | – | 0 | 0 | 87.25 | 87.25 | 123.4 | 3.4 |
| o1-Bool / 7B | 29 | 29 | 0 | 0 | 72.38 | 74.75 | 219.5 | 7.4 |
| Open Images / VL-32B | – | – | – | – | – | job V1VDxoi, 1,024 tokens from the start | – | – |

Source: `results/TABLE_DATA/m4_directcot.json`.

- **The one remaining 7B output at 1,024 tokens** is a non-terminating repetition loop: it lists the same objects again and again. A larger budget would not change it, so it is reported as a model failure and not as truncation.
- **Discovery.** The truncation was found after GROUND-ONTO's scores had been seen, and it is logged as such. The fix only *helps the baseline*.

**Compiler budgets.** No 32B-CoT compiler output was truncated:
- every flat compile (o1, o2, WordNet, Open Images, renamings, stress) ends with its `ANSWER:` line, and the stored answer text is at most 184 characters;
- the o1-Bool formula compiles stop at 1,768 tokens at most, with distinct lengths, so none sits at its cap.

## 4. DEV calibration

| Method | Selected on DEV |
|---|---|
| Every thresholded method (B0, B1, B1-c, B2 variants, CHiLS, ablations) | its own threshold, chosen by DEV accuracy |
| GROUND-ONTO V2 | the band and U-policy |
| B2 compilers on the confirmatory data | their own band and U-policy, by the same procedure (`v2_heldout.py::comp_ans`) |

Direct CoT has no threshold. This favours the thresholded methods and is stated in the paper.

## 5. Measured cost

- **Historical runs.** Per-question wall seconds are instrumented (`s_*` fields in the baseline files, `seconds` in the direct-CoT files, `gen_s` in the compile files).
- **End-to-end workloads.** These are measured on one GPU in job V2COST (`oc_v2_cost_measure.py`). That job includes the image prefill for the VL-32B rows, which V1's per-unit times excluded (M8, COST_ANALYSIS.md).

## 6. Known asymmetries

1. **Oracle information.** B1 and B1-c receive oracle retrieval and oracle compilation, which favours them.
2. **Model scale.** The 32B models are 4.5× larger than GROUND-ONTO's 7B evidence model, and they run in 4-bit NF4 because of the 48 GB memory limit. This may cost them a little accuracy.
3. **Prompt wording on Open Images.** B0 on Open Images uses the quoted question form, while direct CoT uses an article (V1 code, unchanged). This affects a baseline only, it was not chosen by looking at results, and it is noted for completeness.
4. **Calibrator under shift.** On the fresh data GROUND-ONTO's calibrator comes from historical DEV, so it is under distribution shift by design. The baselines are thresholded on fresh DEV, which favours the baselines.
