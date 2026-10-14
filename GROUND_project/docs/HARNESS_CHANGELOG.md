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

## 2026-10-07 — reporting-only: table cell lookup must match the manifest benchmark (NAACL revision audit)
`scripts/manuscript_tables.cells()` globbed `*_{method}_{bench}_*`, which also matches `{bench}_dev`
directories. After the RTDEV `ground_gx23s_gqa_dev` runs (2026-10-06) existed, a GQA test cell for
`ground_gx23s` could render the DEV accuracy (75.1) instead of the test accuracy (60.1). Fixed by requiring
`manifest.benchmark == bench`. No evaluation code, metric, prompt, split or parser changed; discovered
during the evidence-map audit (after all scores were known); affects rendering of every method equally.

## 2026-10-07 — diagnostic oracle paths (E6; additive, diagnostic runs only)
`GroundEval.set_image_key` now maps a COCO file stem to the numeric id used by the gold-box file (the POPE harness
passes `image_source` = `COCO_val2014_…`; the earlier E37 oracle-ABox POPE runs therefore need re-verification) and
records hit/miss counts; `GROUND_ORACLE_CONCEPTS_FROM_ABOX=1` lets `GROUND_ROUTER_MODE=oracle` use the image's gold
concept ids as routing support (the earlier oracle rows derived concepts from the gold ANSWER text, which is empty for
yes/no benchmarks and never set for captions — those rows were inert). No main-table method is affected.

## 2026-10-08 — diagnostic-only: GROUND_TBOX_OVERRIDE (fixed-weight ontology perturbation for Fig. 4 repeats)
Swaps the consumed T-Box logic at load time (same code path as scripts/diag/ais.py::swap_logic). Weights, geometry and
compatibility signatures are those of the checkpoint. Runs are named ground_*_fw_* and are never main-table rows.

## 2026-10-08 — V2 recovery: NO evaluation-code change
No file under ground/eval/ was modified (chair.py, captions.py, harness.py, amber.py, certify.py, answers.py unchanged: see code_changes.patch).
Audit notes recorded for the manuscript (not changes): CHAIR-i here counts UNIQUE objects per caption (set), a documented departure from the
per-mention count of Rohrbach et al.; plural handling strips a trailing 's' only; both apply identically to every method. Verification-table
columns C_ext/C_link/C_elig are by construction (verification_audit.json). Any future fix must be applied to all methods and logged here.

## 2026-10-10 — profile_cost: MR-MKG, VTI, ASD/AOD loaders (vNext efficiency table)
Additive only: the cost profiler now accepts `mrmkg:<ckpt>`, `vti`, `aod`, using the exact loaders of `ground/eval/harness.py`.
Timing protocol, prompt, image set (20 COCO val2014), and token budget unchanged for all methods. Discovered as a coverage gap
(efficiency rows missing for three baselines), not in response to any GROUND score.

## 2026-10-11 — profile_cost: peak reserved VRAM
Additive: records `peak_reserved_gb` (torch.cuda.max_memory_reserved) next to `peak_mem_gb` (allocated). Required by the final
efficiency report (allocated vs reserved distinguished). All methods re-profiled under exp VNEF2 in one session; protocol otherwise unchanged.

## 2026-10-12 — profile_cost: KG/Ontology-RAG loader
Additive: `--model kg_rag` uses the harness.py loader so KG/Ontology-RAG (restored in all tables) gets an efficiency row. Protocol unchanged.

## 2026-10-12 — OntoControl B2 compile parser: longest-match-first (BUG FIX, affects baselines only)
`scripts/vnext/oc_llm_compile.py` turned the compiler's text into a member list by testing every COCO class with a word-boundary regex. A
multi-word class therefore also matched its last word: "teddy bear" added "bear", "hot dog" added "dog" (and similarly for other nested names).
Every B2 compiler (7B, 32B, 32B-CoT; all OntoControl suffixes) received spurious extra members; GROUND-ONTO is unaffected (it does not parse
text). Fix: match longest class names first and mask each match before shorter names are tested (`parse_members`). All stored compiler
outputs were re-parsed from their saved raw text by `scripts/vnext/oc_reparse_compiled.py` (originals preserved in
`ontocontrol/_superseded_parser_v1/`), and every analysis that consumes compiled lists was re-run. Effect: categories compiled exactly by
B2-32B-CoT rise, e.g. o1 20->25/29, Open Images 19->21/21; this STRENGTHENS the baselines. Discovered AFTER seeing GROUND-ONTO's scores,
while inspecting why two different compilers produced identical Open Images rows (V1 W3/W7 analysis). Applied to all methods that parse.
The LVIS analysis parser matches whole comma-separated items and is not affected.

## 2026-10-12 — OntoControl-Bool formula parser normalisation (V1 analysis, baselines only)
`GROUND_V1/code/v1_bool.py` first parsed compiler formulas strictly (vocabulary items, & | ! parentheses). Many correct formulas were written
in LaTeX (\text{..}, \lor, \land), inside code fences, with underscores (baseball_glove) or escaped spaces, and were scored as failures.
A normaliser (identical for every compiler) now maps these to the parser syntax. Found while inspecting compiler outputs, after seeing
GROUND-ONTO's Bool score and before any Bool result was written up. Effect: B2-32B-CoT parsed 12 -> 22/27, accuracy 69.7 -> 87.0 (raises the
baseline). Four B2-32B-CoT outputs were truncated at the 1,200-token budget; the compile was re-run with 2,400 tokens (run V1BOt2) and the
1,200-token output kept as _llm_compiled_bool_32b_cot_tok1200.json.
Update (same day): the normaliser also maps \& and \| and LaTeX escaped spaces. With the 2,400-token re-run (V1BOt2; no output above
1,768 tokens) every B2-32B-CoT formula parses (27/27), 20/27 are equivalent to the reasoner's, and accuracy is 92.9 (vs 94.3 for GROUND-ONTO V1;
+1.47 [0.95, 2.01] over images, [0.00, 3.75] with images x categories resampled). Each normalisation step raised the baseline.

## 2026-10-12 — Direct CoT: truncated outputs re-generated with a larger budget (baselines only)
Direct multimodal CoT used max_new_tokens=320 (384 on o1-Bool). Qwen2.5-VL-32B is verbose: 277/800 (o1) and 260/800 (o1-misleading) outputs hit
the cap before 'Final answer' and were scored wrong (7B: 18–29 per file). Found while inspecting a surprising VL-32B score (59.5% on o1), after
seeing GROUND-ONTO's scores. Fix for every direct-CoT file: re-generate ONLY outputs at the cap with 1,024 tokens (OC_RETRY_TRUNC; greedy
decoding makes this identical to a full re-run) and overlay them in all analyses (`load()` in GROUND_V1/code/v1_name_intervention.py).

## 2026-10-13 — Bool-V2 ontology/gold mismatch (data builder; discovered BEFORE any Bool-V2 model output existed)
- **Bug.** `build_v2_heldout.py` merged the operand definitions as `o2` followed by `update(WordNet)`. For the five names defined in both (animal, food, furniture, sports equipment, vehicle), the shipped `user_ontology_boolv2.json` therefore contained the WordNet definition, while the gold labels were computed with the o2 definition (`leaves()`). 14 of the 64 scene concepts use one of these names. Under the old file, 294 of the 3,978 questions had a gold label that contradicts the stated definitions.
- **Fix.** o2 takes precedence, exactly as in `leaves()`. An assertion now checks that every definition equals the leaves used for gold. Only `user_ontology_boolv2.json` changed (5 definitions); questions, gold and images are unchanged.
- **Guard.** `GROUND_V2/code/evaluation/v2_gold_check.py` recompiles the shipped ontologies and checks every Retail and Bool-V2 gold label against the exhaustive labels: 0 mismatches on all 5,872 questions after the fix; 294 on the old file.
- **Effect on runs.** None. The jobs that read this file (V2Bb, V2Gb, V2Tb, V2Db) had not started.
- **Was it chosen to help GROUND?** No. The fix applies to every method, and it was made before any output existed.

## 2026-10-13 — fresh images overlapping the V1 LVIS split (analysis; BEFORE any fresh output was inspected)
- 5 fresh val2014 images also occur in the V1 LVIS split (COCO 2017 keeps the 2014 ids). The builder had scanned only `ontocontrol/*.jsonl`. `v2_heldout.py` drops these images for every method (`ontocontrol/v2/lvis_overlap_ids.json`).

## 2026-10-13 — oc_bool_gpu.py read the COCO vocabulary from OC_ODIR (crash, no output)
- V2Bb, V2Cb and V2Db crashed at start-up (FileNotFoundError), because the vocabulary file exists only in `ontocontrol/`. The vocabulary is now read from that fixed file. V1 runs are unchanged (same file). No output had been written, and the three jobs were re-queued unchanged.

## 2026-10-13 — Bool-V2 32B-CoT compile truncated at 2,400 tokens (baseline; found BEFORE any confirmatory comparison was computed)
- 1 of 64 Bool-V2 formulas (`tanesaq`) reached the 2,400-token cap mid-formula. It is re-generated with 6,000 tokens (`OC_RETRY_TRUNC_AT=2400`; greedy decoding, so identical to a full re-run) into `llm_compiled_boolv2_32b_cot_retry.json`, which `v2_heldout.py` overlays. This helps the baseline only.
- 2 of 25 Retail 7B compiles reached the 160-token cap in a repetition loop ("keyboard, remote, keyboard, remote, …"). The parsed member set is complete, because the loop repeats it, so they are reported and not re-run.

## 2026-10-13 — VL-32B direct CoT on Open Images split across two GPUs (execution only)
- The single job V1VDxoi was stopped after 82 of 800 questions (its queue entry is in `failed/`, stopped deliberately). The remaining questions run as two shards (`OC_SHARD=0/2`, `1/2`; jobs V1VDxoiS0/S1), which skip the 82 already done and write per-shard files that are merged afterwards. Greedy decoding with the same prompt and budget gives identical outputs. No partial lines were lost.

## 2026-10-13 — Bool-V2 VL-32B direct CoT split across two GPUs (execution only)
- V2Db32 was stopped after 428 of 800 questions. The remaining questions run as two shards (V2Db32S0/S1, `OC_SHARD`), which are merged afterwards. Greedy decoding gives identical outputs.

## 2026-10-13 — Bool-V2 VL-32B direct CoT: 14 outputs truncated at 1,024 tokens (baseline; found BEFORE its comparison was computed)
- 14 of 800 outputs were still reasoning when they reached 1,024 tokens; none is a repetition loop. They are re-generated with 2,048 tokens (`OC_RETRY_TRUNC_AT=1024`; greedy decoding, so identical to a full re-run) into `direct_cot_boolv2_vl32b_retry.jsonl`. This helps the baseline only.

## 2026-10-14 — Formula-equivalence check was approximate above 16 variables (V2 harness; found in V3 AFTER the V2 results were known)
- `equivalent_ref` in `v2_heldout.py` sampled 50,000 random assignments when two formulas had more than 16 variables, so it could declare non-equivalent formulas equivalent. The bias favours the baselines: it overstates their formula correctness.
- V3 uses an exact SAT equivalence test (`ground_onto/exact_sat.equivalent`; property-tested).
- Corrected Bool-V2 TEST formula correctness: B2-32B-CoT 31/40 (V2 reported 32/40; `risaneq` was wrong); B2-32B 20/40 (V2: 24/40). Answers and accuracies are unaffected, since they never used this check. Only the correctness counts and the H2 formula-correctness test change.
