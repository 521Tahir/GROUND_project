# Evaluation Harness Changelog

Rule R3: evaluation code is frozen against optimization. Any change to `ground/eval/` is
recorded here, applied to **all** methods, and followed by re-running every affected method.

The `Before/after seeing GROUND's score?` column exists because a harness change made after
seeing results is a different epistemic object from one made before, even when the change is
correct. Record it honestly; a reviewer who finds this file will trust the paper more, not less.

| Date | Change | Reason | Methods re-run | Before/after seeing GROUND's score? |
|---|---|---|---|---|
| | | | | |

## 2026-09-04 — v2 harness initial protocol (pre-E02 sign-off; discovered before any GROUND v2 score existed)
- MMMU/MC parsing rewritten: bare letter, punctuated letter, "answer is X",
  exact/unique option-text match; ambiguity → unparsed (counted, reported).
  Reason: v1 parse put LLaVA-NeXT below chance (17.7 < ~25 on 4-option MC).
- GQA switched to official strict normalized exact-match. Reason: v1 relaxed
  substring matching inflated GQA ~+10 for every method.
- OK-VQA switched to official VQA soft accuracy min(hits/3, 1) over the
  10-annotator list. Reason: v1 used first-answer relaxed containment.
- POPE now reported per split (rand/pop/adv) F1 + accuracy. Reason: v1 pooled
  the three sampling regimes; adversarial is the primary metric.
- Every model evaluated through ITS OWN chat template via
  processor.apply_chat_template. Reason: v1 fed llava-next a llava-1.5-style
  prompt (suspected cause of its collapse).
All changes apply to every method identically; no GROUND-v2 number existed
when they were made.

## 2026-09-04 — AMBER + MMHal adapters added (pre-E03; no GROUND v2 score exists)
- `ground/eval/amber.py`: generation ours; scoring is the OFFICIAL AMBER
  `inference.py` called verbatim via subprocess (spaCy en_core_web_lg,
  similarity 0.8, NLTK noun extraction) — zero re-implementation drift.
  Discriminative raw outputs normalized to the exact 'Yes'/'No' strings the
  official scorer string-matches (parse_yes_no; unparseable → '' = scored
  wrong, never scored right).
- `ground/eval/mmhal.py`: official eval_gpt4.py judging template verbatim
  (7-level scale, "rating: s" parse, ambiguous→0, hallucination = score<3,
  per-type means over the fixed 96-question order). JUDGE DEVIATION → see
  DECISIONS ADR-003.
Both additive; applied to every method identically.

## 2026-09-04 — GQA split corrected: val_balanced → testdev_balanced (during E02)
- Observed: GQA inflated for every model vs published refs (LLaVA-1.5 72.7 vs
  62.0 official; InternVL2.5 75.1 over sanity band). POPE/MMMU cells passed
  simultaneously, isolating the fault to the GQA loader, not parsing.
- Cause: loader used vikhyatk/gqa val_balanced; every published number is on
  testdev_balanced, and val runs ~10 pts hot for models trained on GQA train.
- Fix: lmms-lab/GQA testdev_balanced (12,578 q / 398 img) for ALL methods.
  Superseded val_balanced artifacts preserved unedited under
  $GROUND_RESULTS/E02/_superseded_gqa_val_balanced/ (R2); all GQA runs
  resubmitted. Discovered and fixed before any GROUND v2 score existed.

## 2026-09-04 — E02 SIGN-OFF (harness frozen under R3 from this point)
15/16 cells reproduce published numbers within tolerance. The one accepted
deviation: qwen2_5_vl_7b MMMU 52.7 vs reported 58.6. Diagnostics: parse
failures 0.9% (not parsing); resolution uncapped (qwen_vl_utils defaults);
direct-answer on the first-200 subject slice scores 58.0 (large per-subject
variance); a CoT regime is unscoreable under the frozen parser (65%
parse-fail) and per-model prompt tuning is prohibited. Our uniform
direct-answer protocol stands; the Qwen report's internal eval settings are
not fully replicable. All 12-method comparisons use this same harness, so
the gap affects no within-study comparison.

## 2026-09-08 — model-dispatch additions (no metric/protocol change)
- `ground/eval/amber.py`, `ground/eval/mmhal.py`: added `vcd` /
  `posthoc_verifier` model dispatch, mirroring captions.py, so Table III's
  AMBER + MMHal columns can be filled for those baselines. Metric
  computation, prompts, splits, and parsing untouched; applies identically
  to every method. Made before any VCD/post-hoc AMBER/MMHal score existed.
- `scripts/analyze.py`: added `--exp-a/--exp-b` so paired bootstrap can
  match runs stored under different experiment directories (E07 GROUND vs
  E03/E04 baselines). Scoring path unchanged (same frozen
  `score_records`).
- `ground/eval/calibrate.py` (new, 2026-09-08): ECE/MCE/Brier from the
  first-token letter distribution on MC benchmarks; Concept-F1 for router
  methods vs COCO gold objects. New metric module, added before any
  method's calibration score existed; identical protocol for all methods.
- `ground/models/ground_vlm.py`, `ground/train/stage2_mllm.py`
  (2026-09-08): LLaVA-1.5 backbone support for Table VI (image-token id
  read from model config; llava input prep branch; causal-mask synthesis
  when SDPA passes no mask). Qwen path byte-identical; no eval protocol
  change.

## 2026-09-09 — AMBER/MMHal image loading bug (affects LLaVA/InternVL rows)
- Observed: every LLaVA AMBER/MMHal prediction empty (AMBER F1 0.0; MMHal
  judged 3.0 on empty strings). Cause: both scripts passed image FILE PATHS
  to model.generate(); the Qwen wrapper accepts paths, the LLaVA/InternVL
  wrappers require PIL and raised AttributeError, silently caught per-item.
- Fix: both scripts open images as PIL for every method (Qwen re-verified
  unaffected: PIL accepted identically), and 100%-failure loops now abort
  loudly instead of writing garbage (same guard the harness has).
- All 30 affected LLaVA runs moved unedited to
  $GROUND_RESULTS/E03/_superseded_llava_pathbug/ and resubmitted. Qwen and
  GROUND rows unaffected (their runs passed PIL-compatible inputs).
  Discovered from the impossible 0.0/3.0-flat cells, not from any GROUND
  score; fix applies to all methods simultaneously.

## 2026-09-09 — VCD decode: greedy → sampling (baseline-fidelity fix)
- Observed: VCD long-form output degenerates under our greedy decode
  (repetition loops, off-distribution tokens; MMHal 1.41 vs backbone 3.8)
  — an artifact of greedy argmax on contrasted logits, not of VCD.
- Official VCD (Leng et al., CVPR'24) SAMPLES from the contrasted
  distribution (temperature 1, top-p 1). Our decode now does the same,
  seeded per run. This is a fix in the BASELINE's favour, made the moment
  its first long-form score landed, before any VCD row was compared in a
  table. All VCD runs produced under greedy decode are superseded
  (results/*/_superseded_vcd_greedy/) and re-run; every pending VCD job
  picks up the corrected decode.

## 2026-09-09 (2) — VCD stepped decode ran at mrope position 0 (root cause)
- Sampling alone did not fix the degeneration ("addCriterion"/"自动生成"
  loops). Root cause found in Qwen2_5_VLModel.forward: a decode-step call
  without `cache_position` falls back to delta=zeros, i.e. EVERY manually
  stepped token was rope-encoded at position 0; additionally rope_deltas
  is model-level state, so the noisy prefill overwrote the clean stream's
  delta. VCDQwen now passes explicit cache_position per stream and
  restores each stream's rope_deltas before its forward.
- Every VCD result generated before this fix is superseded
  (results/*/_superseded_vcd_greedy/, *_superseded_vcd_rope/) and re-run.
  Fix is in the baseline's favour; made before any VCD row was compared.

## 2026-09-10 — gqa_dev loader empty + E11 contention guard scope
- gqa_dev (E10 dev sweeps only, never a reported benchmark) drew from a
  fixed 200k offset, but vikhyatk/gqa train_balanced has 72,140 rows —
  every dev run scored n=0. New pool: complement of the exact GQA indices
  each training seed (0-4) drew, reconstructed by replaying the train-mix
  rng (gqa_train_ids). Affected E10 runs superseded and re-run.
- profile_cost's idle-GPU guard summed compute-app memory across ALL
  cards, so it could never pass on a busy node; now filters by the
  visible card's UUID. E11 jobs additionally get an exclusive card from
  the scheduler. Applies to all methods equally.

## 2026-09-11 — new baseline implementations (rows [13], [17])
- `ground/baselines/kgrag.py` — KG/Ontology-RAG (KAPING-style, Baek et
  al. [13]): entity-match the question against the concept lexicon,
  verbalize each matched concept's T-Box axioms, keep top-10 by lexical
  overlap, prepend to the prompt. Knowledge source = the SAME compiled
  T-Box GROUND uses. Deviation: lexical ranking instead of a dense
  retriever (none available on-cluster); recorded here.
- `ground/baselines/opera.py` — OPERA (Huang et al., CVPR'24 [17]):
  beam-5 decoding with the over-trust penalty (σ=50 scaled log-domain
  column product over a w=10 window of generated-token attentions,
  last layer, head-averaged) and retrospection-allocation (r=15;
  rollback realized as re-decode with the over-trusted token banned at
  its position — functionally the paper's cache rollback). ≤10
  rollbacks. Same mrope cache_position handling as VCD.
- Dispatch added to harness/captions/amber/mmhal for both; applies
  identically to every benchmark. Added before any score existed.

## 2026-09-11 (2) — SPIN + OPERA validation fixes; MR-MKG adapted row
- SPIN: three fixes before any score existed — (a) official Qwen config
  (layers 0-20, routed 0.7, mask 0.08; LLaVA params over-suppress Qwen to
  EOS), (b) exact official gating (pre-softmax image logits, std-norm
  softmax gate), (c) config must claim the recognized "eager" impl or the
  model builds masks for the wrong path (null-suppression control caught
  this). Null control now reproduces backbone behavior.
- OPERA: beam batch expansion tiled pixel_values (repeat_interleave on the
  flat patch tensor scrambled the image; observed all-"no" POPE).
- MR-MKG [12] realized as an ADAPTED row (LoRA on KG-augmented prompts,
  retriever identical to the KG-RAG row; labelled "adapted" in the
  manuscript). 5 trainings + eval handoff queued.

## 2026-09-13 — SPIN attention override was a no-op (major)
- Qwen2.5-VL text attention hardcodes `eager_attention_forward` when
  config._attn_implementation=="eager" and never consults
  ALL_ATTENTION_FUNCTIONS. SPIN registered its gated attention under
  "eager", so the override never executed: SPIN's head suppression was
  INACTIVE and every SPIN cell equalled the plain backbone (also OOMed on
  long sequences via the unchunked original). Fix: register under a custom
  impl name ("spin", != "eager") that resolves through the registry to the
  gated+chunked function; vision tower pinned to sdpa. Verified active via
  a null-suppression control (routed=1.0) differing from routed=0.7.
  All 25 prior SPIN cells superseded (_superseded_spin_inactive/) and the
  full SPIN grid re-run. No GROUND numbers affected.

## 2026-09-13 (2) — SPIN not faithfully reproducible on Qwen2.5-VL
- After fixing the registry no-op (custom impl name so gating runs), SPIN
  produced catastrophic output on Qwen2.5-VL: garbage generations
  ("You are the assistant.", code fences) even at near-zero suppression
  (routed=0.9, small=0.5 — ~3 of H heads gently scaled). This isolates the
  fault to the hand-rolled attention replacement failing to replicate
  Qwen2.5-VL's mrope+GQA attention, NOT to the head-gating strength.
- Official SPIN (YUECHE77/SPIN) supports LLaVA-1.5/MiniGPT4/Shikra/
  Qwen-VL-Chat only — Qwen2.5-VL is unsupported, and a faithful port is
  not achievable here without reimplementing that attention exactly.
- Decision (R4): SPIN's Table III/IV/V cells are marked "not reproduced on
  Qwen2.5-VL backbone" rather than reporting backbone-clone (suppression
  inactive) or degenerate (suppression active) numbers. All SPIN result
  dirs moved to _superseded_spin_inactive/ and _superseded_spin_overkill/.
  This is an honest limitation, not a GROUND win by baseline-crippling.

## 2026-09-18 — Certificate strengthened (local exact) + assertion-level CCR
- `ground/eval/certify.py` now constructs `Certificate(manifold, margin, tbox=gm.tbox)`
  (v3.7 local exact certificate, METHODOLOGY §7): an assertion is certified only if
  C is EL-satisfiable, the margin condition holds, every entailed ancestor box
  contains the point and no refuted (closed-disjoint) box does. Strictly stricter
  than v2 (margin only); can only lower CCR. Discovered from Suggestion.txt §7 while
  CCR was 0.0 for every method, i.e. before any number could be affected.
- Adds `ccr_assertion` (certified assertions / all assertions, pooled) and
  `n_assertions` to the metrics next to the unchanged generation-level `ccr`.
  Both are reported; certify runs exist only for GROUND rows, so no baseline re-run.

## 2026-09-18 (2) — Development-split evaluators for GROUND-X (additive; test protocols untouched)
- `load_benchmark("presence_dev")`: POPE-style existence queries on the 5,000 held-out
  COCO-TRAIN images of the grounding DEV split (`scripts/build_coco_grounding.py`;
  3 present + 3 absent "popular" concepts per image). Same prompt suffix and yes/no
  parsing as POPE. Result dirs carry benchmark `presence_dev`, which no table reads.
- `captions --split dev`: CHAIR/OCR on the same DEV images with gold objects from
  instances_train2014 + captions_train2014 (identical construction to val); the method
  name is forced to end in `_dev` so the renderer's method-key globs cannot pick a
  dev run up as a table cell.
- Purpose: every GROUND-X selection (region-router layer, τ_e, S-CRD τ/γ, claim α/λ/s₀,
  POES η₀) is made here; COCO-val (POPE/CHAIR/AMBER pool) is evaluated once, at the end.
  The v3.6 evidence-brake layer selection that used POPE test items is retired
  (METHODOLOGY 3.7.0). Baselines are unaffected (they are never run on the dev splits).

## 2026-09-18 (3) — Certificate: visual-evidence condition
- `certify.py` reads cert pairs `(x, cid, ê)`; when the model attaches entity-level
  evidence ê (only with an image ABox, v4.0), an assertion is certified only if the
  local exact check passes AND ê ≥ `--tau-evidence` (default 0.5; recorded in metrics).
  Pairs without ê (v2/v3 checkpoints) are unaffected. Strictly stricter; CCR was 0.0
  for every row when added. GROUND-only metric, no baseline re-run.

## 2026-09-18 — additive DEV benchmark `presence_dev_hyper` (category-level existence claims)
- Added `presence_dev_hyper` to `ground/eval/datasets.py`: yes/no claims about six
  category-level concepts (animal, vehicle, food, furniture, appliance, sports equipment)
  on the held-out COCO-TRAIN grounding DEV images; gold = COCO supercategory of the
  annotated instances (external standard, independent of our T-Box); 2 present + 2
  absent per image (`scripts/build_hyper_presence.py`). DEV only; no existing metric,
  split, prompt or parser changed. Added BEFORE any method was scored on it — motivated
  by the finding that the deployed T-Box entails the correct visual hypernym for 32% of
  COCO categories (`scripts/diag/tbox_visual_check.py`), i.e. the hierarchy lift had
  nothing correct to act on. Any test-set counterpart would be built from COCO-val and
  registered separately.

## 2026-09-19 — additive DEV benchmark `presence_dev_adv` (POPE-style adversarial negatives)
- Added `presence_dev_adv`: same held-out COCO-TRAIN DEV images as `presence_dev`, positives
  identical, negatives = the 3 absent categories most co-occurring (TRAIN-split counts) with
  the present objects, mirroring POPE-adversarial. Motivation, recorded before the change:
  the claim-fusion rule was fitted only on random/popular-style negatives; seed-0 official
  POPE showed F1 random 91.9 / popular 86.8 / adversarial 86.0, i.e. the rule over-trusts
  lens evidence for plausible-but-absent objects. DEV only; no test file, metric, prompt or
  parser changed; `claim_fusion.py --benchmarks` fits on the union of DEV sets.

## 2026-09-20 — verify_results: DEV diagnostics and derived aggregates are WARN, not R1 errors
- `scripts/verify_results.py` treats JSON under `GXDEV/<diag>/` directories that have no
  `metrics.json` (outputs of `scripts/diag/*`: claim-fusion fits, AIS, ABox smoke, T-Box
  visual checks) and `results/analysis/*.json` (aggregates recomputed from manifested runs)
  as warnings. They never feed a table; every table cell still needs metrics + manifest.
  Change made after seeing GROUND scores but it alters no metric, split, prompt or parser.

## 2026-09-20 — calibrate.py accepts `--model spin` (additive)
- SPIN only re-weights attention heads, so its first-token option distribution (ECE/Brier,
  Table V) is well defined; loader added, gating armed around the forward pass. VCD and
  OPERA modify decoding itself and have no single first-token distribution (their ECE/Brier
  cells stay n/a by construction — caption updated). No metric, split, prompt or parser
  changed; all existing calibration numbers unaffected.

## 2026-09-21 — run manifests record the GROUND_* environment (additive provenance)
- Every evaluation manifest now carries `ground_env` (all `GROUND_*` variables at launch), so a
  control's configuration (e.g. `GROUND_ONTOLOGY_MODE`, fusion/S-CRD settings) is provable
  from the artifact. Motivated by random-geometry control cells that were bit-identical to
  the real runs. No metric, split, prompt or parser changed.

## 2026-09-21 — captions harness: R6 empty-generation guard (all methods)
`ground/eval/captions.py` now aborts after 50 generation failures exactly as `harness.py`
does, instead of scoring empty captions (CHAIR 0.0 / OCR 1.0 read as a perfect result).
Discovered on a GROUND diagnostic cell (`GROUND_EVAL_DISABLE=crd,omp`) that crashed on every
image and was scored as CHAIR 0.0; that cell is relocated (`GXDEV/_superseded_omp_switch_broken/`).
Audit: no existing E-series caption cell has zero objects per caption, so no table number
changes. Discovered after seeing GROUND's scores; affects no reported cell.

## 2026-09-21 — profile_cost: OPERA and SPIN loaders (additive)
`ground/eval/profile_cost.py` gains `--model opera` and `--model spin` (same classes and
settings as the E03 caption cells: OPERA paper beam settings; SPIN layers 1-16, alpha 0.0).
Measurement protocol unchanged (batch 1, 20 COCO images, 256 new tokens, idle card, 3
repeats). Fills the two TBD rows of Table XI; no existing number changes.

## 2026-09-25 — Table XVII cross-domain benchmarks (additive, all methods)
New benchmarks `vqa_rad` (full test split, 451 questions) and `slake` (English test split,
1,061). Prompt: question + " Answer the question using a single word or phrase." (the
POPE/GQA convention). Closed yes/no answers → yes/no parser; every other answer → strict
normalized exact match (GQA protocol). Records carry `group` ∈ {closed, open};
`score_records` adds `accgrp_<group>` / `n_<group>` for records that have a group — no
existing benchmark sets one, so no existing metric changes. `presence_dev` and
`scripts/diag/lens_calibrate.py` accept rows with an image `path` (grounding_med DEV split).
Written before any GROUND or baseline number on these benchmarks existed.
Baselines that consult an ontology (post-hoc DL verifier, KG/Ontology-RAG) read
`GROUND_BASELINE_TBOX` when set; Table XVII sets it to the same medical T-Box GROUND uses,
so every ontology-using method sees the same domain knowledge. Unset → unchanged behaviour.
- slake_dev (2026-09-26): SLAKE validation split (English), DEV-only benchmark for medical inference-time selections; same prompt/scoring as slake.
- slake_trainq (2026-09-26): SLAKE TRAIN questions (English) for cross-fitted out-of-fold DEV fits only; never a reported benchmark.
- vqa_rad_dev (2026-09-26): VQA-RAD TRAIN rows on images absent from its test split (734), DEV only; vqa_rad record ids unchanged.

## 2026-09-30 — OCR/OVC assertion extractor: `strict` mode (E44), additive
- **What:** `ConsistencyChecker(tbox, strict=True)` restricts same-entity assertions (adjacent
  concept mentions typed as one entity) to pairs where both concepts are physical objects
  (descendants of a physical root, ≥3 chars, not in the mention stoplist); is-a assertions
  likewise. Default `strict=False` is unchanged, so every existing Table-V run reproduces.
- **Why:** inspecting the violating pairs of the backbone's captions under the deployed v23c
  T-Box showed that the top pairs were ("a","white") ×18, ("a","person") ×10, ("a","natural"),
  ("a","black"), ("natural","habitat") … — a determiner/letter or an attribute noun paired with the
  following noun and declared disjoint with it. These are not logical inconsistencies of the
  caption. Under the v21 split used by Table V the same class appears (("white","plate"),
  ("light","blue"), ("teddy","bear")).
- **Discovered:** 2026-09-30 while building the reviewer-requested activated-held-out analysis
  (E36), BEFORE any OCR number under the strict extractor had been computed for any method.
- **Applied to:** all methods simultaneously, by rescoring every saved caption run (E44); the
  deployed ontology split (ontology_v23c train_pruned / held) is used, and the fact that Table V
  had been scored against the earlier `data/ontology` (v21) split for every method is recorded.
- **Also:** Table V's OCR columns will be re-pointed to E44; the old columns are kept as
  "legacy extractor, v21 split" in the appendix.

## 2026-09-30 — E27 loaders (additive): `mme_hal`, `hallusionbench`
- New benchmarks only; nothing existing changes. MME hallucination subsets (existence, count,
  position, color; official prompt), HallusionBench image split (VD/VS; yes/no on `gt_answer`);
  scored with the frozen yes/no scorer (accuracy + per-category F1). Not yet run for any method.

## 2026-10-01 — harness: generation exceptions are now logged (additive)
- The per-record try/except in ground/eval/harness.py counted failures silently; the first three are
  now printed with the exception type and the first traceback. Scoring is unchanged (empty prediction,
  R6 abort after 50 failures). Reason: two LLaVA GQA re-runs aborted with 50 failures and no cause.

## 2026-10-05 — E57 verification-coverage diagnostics in ground/eval/certify.py (additive)
Per-generation fields `n_assertions, n_linked, eligible, local_pass, symbolic_consistent, joint_pass` and metrics
`e57_c_ext, e57_c_link, e57_c_elig, e57_p_local, e57_p_joint_given_elig, e57_p_joint_all, e57_counts` were added
for the manuscript's verification-and-coverage table (C_ext, C_link, C_elig, P_local, P_joint|elig, P_joint,all).
No existing metric (ccr, ccr_assertion, e32_*) changed; added after the deployed scores were known, purely to
report coverage. Applies to every method the certificate is run on (GROUND only; baselines have no certificate).

## 2026-10-17 — V4 translator runner: context-length guard and truncated-thinking history (all translator methods)
`scripts/vnext/oc_v4_translate_vllm.py` (vnext worktree). V4J12tr_qwen3_r2 aborted in the Logic-LM-style loop with
"decoder prompt (length 14389) is longer than the maximum model length of 14336": when Qwen3 thinking was cut off at
8,192 tokens (no `</think>`), the unfinished reasoning was fed back as the assistant turn and the next round overflowed.
Fixes (every method, both models): (1) an output cut off inside `<think>` has no visible answer and is fed back as an
empty assistant turn; (2) each request's output budget is min(nominal, context left), and a prompt leaving < 256 tokens
is not sent and counts as unparsed (never a crash). For Qwen2.5-32B (no thinking mode) (1) is a no-op and (2) matches
vLLM's existing stop-at-context behaviour, so the completed V4J12tr_qwen25_r2 outputs are unaffected and not re-run.
Discovered from a crash, before any translator accuracy was computed by the analysis scripts.

## 2026-10-17 — V4 prompts: renamed rule concepts linked to their displayed name (all text-based methods)
`scripts/vnext/v4_prompts.py:definitions` (vnext worktree). 24 PartialMix-H scene concepts carry a natural-language rule that paraphrases
the concept (e.g. "A sports scene is supervised if ..." for `supervised sports`). Under renaming (nonce / neutral / misleading names) the
old code replaced the key inside the rule text, which never matched, so the question asked about a name ("nosivun") that no definition
mentioned. Found by reading Qwen2.5-32B step-by-step outputs ("'nosivun' is not defined"). Affects every method that reads the definitions
as text (in-context B1/B1f, reasoning-only, the cost workload, later jobs); not GROUND-V4, which evaluates the formula, and not B0
(name only). Fix: such a rule is introduced by 'In this task, an image shows "<name>" exactly when the following holds.' Real-name prompts
are byte-identical. Re-run: `v4_namelink_patch.py` lists, per output file, the rows whose prompt text changes (406 per reasoning file,
485 per in-context B1/B1f PartialMix-H file; demonstrations unchanged; all other benchmarks unaffected), moves each original file to
`outputs/superseded_namelink_20261017/` (with sha256 manifest) and seeds the new file with the unaffected rows verbatim; the original jobs
are re-submitted as `<job>_nl` and generate only those rows (`v4_namelink_rerun.sh`). Discovered before the confirmatory analysis was run
and before any GROUND-vs-baseline comparison on V4 TEST was computed.

## 2026-10-18 — V4 descriptive error taxonomy added to v4_posthoc.py (additive; all methods)
`GROUND_V4/evaluation/v4_posthoc.py` gains `error_taxonomy` (paper §Analysis, table TA_error_taxonomy): every wrong PartialMix-H TEST
answer (formal gold) of every method in `preds("partialmix_h")` is assigned to one class by the precedence stated in the paper
(translation > perception > determinacy > interpretation; in-context MLLMs: determinacy / other). Perception is judged on the COCO leaves
of the reference formula against the COCO labels: the system and the baselines built from its calibrated evidence use the CRC leaf
decision / Venn-Abers interval rule; reasoning-only baselines use the leaf decisions they were given (leaf_decisions_v4.json; *_oracle
receive gold leaves). Nothing existing in v4_posthoc.json or v4_confirmatory.json changes; no metric, split, prompt or parser changed.
Added before the confirmatory run, before any V4 TEST result was computed (tested only with the OC_V4_PH_DRY DEV redirect).
The renderer GROUND_V4/evaluation/v4_tables_appendix.py (called by v4_tables.py) writes the seven TA_*.tex tables.

## 2026-10-23 — GROUND V5 decision module: polynomial Shannon expansion (performance; values unchanged)
`GROUND_V5/code/ground_v5/decide.py::value` is applied to every method that uses the decision family (GROUND-ONTO V5 and its own variants, the
controlled translator rows). The locked implementation expanded all repeated variables naively (2^R); on the Bool-V5 templates T11–T12 (R up to 22)
the confirmatory analysis did not terminate. The replacement simplifies after each fixing and is provably value-identical (reference kept as
`_value_naive`; 15,084 randomized comparisons, max |Δ| = 1.0e-15). Discovered before any Bool-V5 TEST result was seen (the run had printed only the
PartialMix-V5 stage). Applies to all methods simultaneously; no baseline is affected (baselines do not use the decision family). Logged also in
`GROUND_V5/prereg/DEVIATIONS_V5.md`.
