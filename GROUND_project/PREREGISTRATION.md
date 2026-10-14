# GROUND-V4 pre-registration

**Status.** Written and committed before any model output exists on the V4 images. The commit hash of this file, the analysis script
(`GROUND_V4/evaluation/v4_confirmatory.py`) and the benchmark files is recorded in the section *Lock* below by a second commit; the same
content is rendered to `preregistration_v4.pdf` for upload to a public timestamped registry (OSF / AsPredicted). Registry URL:
`<REGISTRY_URL — to be filled in by the authors after upload>`.

## 1. Data (frozen; hashes in `PREREGISTRATION_HASHES.json`)
- **Images.** 900 COCO images with LVIS v1 val annotations and Visual Genome attribute annotations, at least two COCO classes, appearing in
  no earlier artefact; split by `sha1("v4|id")` into DEV (300) and TEST (600). DEV is further split by `sha1("v4cal|id") % 2` into
  CAL-FIT (calibrator fitting, ≈150) and CAL-CONF (conformal calibration and operating-point selection, ≈150).
- **Benchmarks** (built by `GROUND_V4/benchmarks_v4/build_v4_benchmarks.py`; every gold label re-computed by an independent implementation,
  `verify_v4_gold.py`, 0 mismatches required):
  PartialMix-H (three-state; GPT taxonomy with its real open/closed status + 26 safety rules + 12 inventory rules written for this study),
  PartialMix-LVIS (three-state over 1,203 LVIS classes; LVIS federated leaf gold), Bool-V4 (Boolean, held-out templates T4–T10),
  Count-V4 (cardinality, three-state), Attr-V4 (colour attributes, three-state, Visual Genome gold with COCO authoritative for presence),
  PartialMix-W (questions on open GPT concepts whose formal gold is UNKNOWN; *world gold* resolves the external name "other kinds of X not
  listed" from LVIS annotations: TRUE if an LVIS-positive object is an unlisted kind of X; FALSE if every LVIS class that is an unlisted
  kind of X is verified absent (*LVIS-vocabulary world*: kinds outside LVIS's 1,203 classes are taken as absent — the same world in which
  ρ̂ is estimated); otherwise undetermined. A *strict* world gold, FALSE only when X's subtree is in addition fully covered by LVIS
  classes, is reported as a secondary column).
  Every scene concept carries a name condition (nonce / neutral / misleading), recorded per question.
- **Human-validation sample.** 600 PartialMix-H TEST items (200 per formal gold state) + 300 Bool-V4 TEST items; interface and instructions
  in `GROUND_V4/benchmarks_v4/annotation/`. If no human annotators can be obtained, a panel of three VLMs from different families
  (Qwen2.5-VL-32B, InternVL2.5-8B, Llama-3.2-11B-Vision) answers the same items with the same instructions; panel results are reported as a
  stand-in and never as human agreement.

## 2. Primary system (GROUND-V4 Claude)
1. **Evidence.** Per leaf: Qwen2.5-VL-7B yes/no margin (cached prefix), OWLv2-large max box score, Grounding-DINO-base max box score, and
   OWLv2-large on a 2×2 tiling (max over tiles). A per-leaf logistic calibrator (pooled weights + per-leaf offset, L2 1.0) is fitted on
   CAL-FIT leaf labels only.
2. **Certified tier.** Leaf decisions by Mondrian (per-leaf) conformal risk control on CAL-CONF at **α = 0.05** (false-T and false-F each
   ≤ α/2); the answer is the exact supervaluation value under these decisions (external names undetermined). Determinate answers are
   *certified* and carry the bound |leaves(f)|·α.
3. **Credal tier** (only for questions the certified tier leaves UNKNOWN). Leaf intervals: inductive Venn–Abers on CAL-CONF per leaf
   (pooled if a leaf has < 20 positives). External names of open concepts: hyponym expansion H(m) (≤ 20 hyponyms per open concept, generated
   once by Qwen2.5-32B-Instruct from the concept's name and listed members, greedy, cached) grounded with the same evidence sources; interval
   l_m = 1 − ∏(1 − p_lo(h)), u_m = min(1, 1 − ∏(1 − p_hi(h)) + ρ_X), with ρ_X estimated on DEV (see 2.4). Decision YES if P_min > a,
   NO if P_max ≤ b, else UNKNOWN; (a, b) selected on CAL-CONF by three-state accuracy over a 21×21 grid with a ≥ b; also reported at the
   fixed point a = 1 − α, b = α.
4. **Residual openness ρ_X.** For GPT concepts: on DEV images, the fraction of images in which an LVIS-annotated object that maps into
   X's taxonomy subtree but neither into L(X) nor into H(m) is present (LVIS positives), with a Wilson 95% interval; for policy categories
   (no taxonomy mapping) ρ_X = 1 (conservative). Sensitivity over ρ ∈ {0, 0.5ρ̂, ρ̂, 2ρ̂, 1}.
5. **Forced answers** (Bool-V4 and forced-accuracy reporting): undetermined answers resolved by the credal tier with a = b = t, t selected
   on CAL-CONF.
6. **Counting / attributes** (Count-V4, Attr-V4): count intervals from detector box counts (OWLv2-large and G-DINO at their CAL-FIT-selected
   thresholds) widened by conformal count residual quantiles on CAL-CONF at α; attribute existence from MLLM colour probes calibrated on
   CAL-FIT and decided by CRC on CAL-CONF; exact decision by the two-SMT-query fragment.
7. **PartialMix-LVIS** (1,203 LVIS leaves, too many for per-leaf calibration): one pooled logistic calibrator on (Qwen2.5-VL-7B margin,
   OWLv2-large score) fitted on CAL-FIT pairs carrying a federated LVIS label (positive or verified negative; unlabelled pairs unused);
   pooled CRC thresholds and pooled Venn–Abers on the labelled CAL-CONF pairs; external names at ρ = 1; (a, b) selected on PartialMix-LVIS
   CAL-CONF by three-state accuracy.
Ablations (not primary): V3 band, crisp threshold, WMC, strong Kleene, ρ = 1, ρ sensitivity, α ∈ {0.01, 0.02, 0.05, 0.1}, evidence-source
subsets, tiling on/off, Fréchet (dependence-robust) bounds.

## 3. Hypotheses (one-sided; Holm over H1–H4; H5 descriptive)
- **H1.** On PartialMix-H TEST (formal gold), GROUND-V4 three-state accuracy exceeds that of the best reasoning-tuned 32B model
  (Qwen3-32B thinking or DeepSeek-R1-Distill-Qwen-32B, whichever is better on CAL-CONF) given GROUND's evidence in the corrected open-world
  prompt with self-consistency (5 samples, majority). Two-way (image × concept) paired bootstrap. Secondary: the same comparison against the
  panel (or human) gold on the validation sample.
- **H2.** On TEST, the realised error rate of certified determinate answers is below the mean pre-stated bound at α = 0.05 (one-sided exact
  binomial test, alternative "less"; this p-value enters Holm). The opposite one-sided test (realised error significantly *above* the bound,
  which would falsify the guarantee) is reported alongside.
- **H3.** CEGTR (Qwen2.5-32B-Instruct, ≤ 5 rounds) yields more exactly-correct formulas than B2-CoT with the same model on the 72 Bool-V4
  scene concepts (full compilation to a formula over the 80 vocabulary items; correctness = exact SAT equivalence with the reasoner's
  compilation; exact McNemar over concepts); and the Bool-V4 TEST accuracy difference between GROUND with CEGTR formulas and GROUND with
  reference formulas lies within ±1 point (TOST, two-way bootstrap, α = 0.05). The same comparison with Qwen3-32B is secondary. Count-V4 and
  Attr-V4 translation (B2 / B2-CoT, a formula of the counting/attribute fragment over the defined categories, correctness = exact SMT
  equivalence under the T-box) is descriptive: CEGTR's necessary conditions are defined for Boolean formulas only.
- **H4.** On PartialMix-W TEST (world gold), credal supervaluation with ρ̂ has higher macro-averaged three-state recall (mean of the
  per-state recalls; plain accuracy is reported too, but the benchmark is UNKNOWN-heavy by construction, so plain accuracy rewards never
  answering) than with ρ = 1, **and** a lower
  unjustified-NO rate (NO answers whose world gold is not NO) than WMC at matched coverage (both one-sided, two-way bootstrap). The credal
  operating point (a, b) for these world questions is selected on PartialMix-W CAL-CONF against world gold by macro-averaged recall, separately
  for ρ̂ and for ρ = 1;
  the fixed point (1 − α, α) is reported as a secondary row. WMC here receives the same information as GROUND-V4 as point probabilities
  (calibrated leaf probabilities; external name m of X: p_m = 1 − (1 − ρ̂_X)·∏_h(1 − p̄_h), p̄_h the midpoint of hyponym h's Venn–Abers
  interval) and answers YES if P > 0.5 + d, NO if P ≤ 0.5 − d, with d chosen from predictions only so that its coverage matches GROUND-V4's.
  (Changed from PartialMix-LVIS before lock: there the external names have no world grounding, so the formal and world golds coincide
  and ρ cannot matter.)
- **H5** (descriptive). Agreement between formal gold and human (or panel) labels: Cohen's κ on determinate states and on UNKNOWN, with
  per-state confusion and a disagreement analysis by pattern.

## 4. Baselines (all run after this lock; every prompt states the three-state semantics with three worked examples)
In-context MLLMs: Qwen2.5-VL-7B, Qwen2.5-VL-32B (bf16, two GPUs), Qwen3-VL-8B — name only / rules / compiled definition / three-way; zero-shot
and 3-shot; direct CoT at 2,048 tokens. Reasoning-only LLMs (GROUND's evidence as text, no image): Qwen3-32B (thinking), DeepSeek-R1-
Distill-Qwen-32B, Qwen2.5-32B-Instruct, with the corrected open-world evidence statement ("over the N vocabulary object types; objects outside
this vocabulary may be present") and, as separate rows, the earlier closed-world statement; ≥ 4,096 thinking tokens; self-consistency ×5.
Translators: B2 and B2-CoT (Qwen2.5-32B, Qwen3-32B), Logic-LM-style (solver-feedback refinement), ViperGPT-style (Python over a detection
API), CEGTR. Probabilistic logic: WMC, noisy-OR, top-k. Abstention: confidence abstention at matched coverage, conformal selective prediction,
a trained three-way logistic head on DEV features. Upper bounds: oracle leaves; oracle leaves + LLM reasoning. Frontier API models are not
available in this environment (no keys) and are not run.

## 5. Statistics
Two-way (image × concept) paired bootstrap, 10,000 resamples, seed 0; Holm over H1–H4; TOST for equivalence (H3); exact McNemar for paired
concept-level comparisons; effect sizes with 95% intervals; the numbers of images and concepts are reported as effective sampling units.
The analysis script is run exactly once after all outputs exist; its stdout is archived.

## 6. What will not be done
No threshold, band, prompt, template, ρ or (a, b) is chosen on TEST. Any bug found after TEST outputs exist is fixed for every method, logged in
`docs/HARNESS_CHANGELOG.md`, and both results are reported.

## Lock
Filled in by the lock commit (see `PREREGISTRATION_HASHES.json` and `git log -- PREREGISTRATION.md`).
