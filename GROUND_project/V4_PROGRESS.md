# GROUND-V4 progress log

## Phase 0 — Reconnaissance (2026-10-14, 12:55–13:10 UTC)
- `REPO_MAP.md` written. V3 reproduces: 37/37 property tests pass; `verify_v3_numbers.py` 0 failures.
- **GPUs.** At inspection: GPU 6 free (0 MiB); GPU 7 33.9 GB, GPU 8 33.6 GB, GPU 9 26.8 GB used by other users' jobs (vLLM search jobs, not ours). bf16 32B with TP=2 on 8+9 is impossible while those jobs hold ≈27–34 GB per card (a 32B bf16 model needs ≈32 GB per card plus KV cache).
- **BLOCKER (needs the authors).** Starting a queue daemon for GPUs 6 and 7 (same queue code, same manifest format, same `Tahir-Code` proctitle) was **denied by the session's safety classifier** (also denied earlier in V3, reason "interfere with workloads"). I did not work around it. Options for the authors: (a) start it yourself in this session with
  `! tmux new-session -d -s v4_queue67 "cd /home/tahirahmad/GROUND_project && source scripts/env.sh && export GROUND_QUEUE=/ceph_data/tahirahmad/GROUND_v2/queue_v4g67 GROUND_GPUS=6,7 PYTHONUNBUFFERED=1 && python scripts/gpu_queue.py run --daemon >> /ceph_data/tahirahmad/GROUND_v2/logs/queue_v4g67_daemon.log 2>&1"` (after `mkdir -p /ceph_data/tahirahmad/GROUND_v2/queue_v4g67/{pending,running,done,failed}`), or (b) add a Bash permission rule for it.
- **Models on disk.** Qwen2.5-VL-7B/32B, Qwen2.5-32B, Qwen2.5-7B, Qwen2.5-VL-3B, OWLv2-base, Grounding-DINO-base, InternVL2.5-8B (own conda env), Llama-3.2-11B-Vision, LLaVA-1.5-7B, LLaVA-1.6-Mistral-7B, mPLUG-Owl3-7B, DeepSeek-R1-Distill-Llama-8B, Llama-3.1-8B. Not on disk (downloadable; HF reachable, 26 TB free): Qwen3-VL-8B, Qwen3-8B/32B, DeepSeek-R1-Distill-Qwen-32B, OWLv2-large.
- **No frontier API keys** in the environment (no GPT/Claude/Gemini rows possible).
- **No human annotators** available to this session: human validation will be prepared up to collection; a 3-family VLM panel (Qwen2.5-VL-32B, InternVL2.5-8B, Llama-3.2-11B-Vision) is the labelled stand-in.
- **vLLM not installed**; installing into the main env would change the pinned torch. A separate env is needed for fast thinking-mode runs.
- **Data.** COCO 2014 + annotations, LVIS v1 train/val (federated labels: positive / verified-negative / not-exhaustive), 11 Google Product Taxonomy releases.

## Phase 1 — methods (CPU) — in progress
- **C1 credal supervaluation** (`GROUND_V4/credal/credal.py`): exact P_min/P_max under independence (vertex theorem; only mixed-polarity variables enumerated; budget → ERROR), Fréchet dependence-robust bounds, external-name intervals with residual openness rho, recovery of V3 supervaluation from banded intervals. 9 property tests vs truth-table / V3 oracles: pass.
- **C2 counting/attribute/intersection fragment** (`fragment_v4/smt.py`): two Z3 queries over linear integer arithmetic with interval evidence; whole evidence store constrains completions; inconsistent store → ERROR. 4 tests vs brute-force integer enumeration: pass (one real bug found by the oracle and fixed: the encoder ignored evidence not mentioned by the formula).
- **C3 conformal** (`conformal/conformal.py`): CRC thresholds (pooled + Mondrian per leaf), answer-level bound |leaves(f)|·alpha (the brief's |W|·alpha is not valid because the witness is data-dependent; documented), inductive Venn–Abers intervals (PAV checked against sklearn). 7 tests incl. simulations of the guarantees: pass.
- **C4 CEGTR** (`cegtr/cegtr.py`): necessary conditions from the NL text (D2 relevance, D3 polarity hard; D1 coverage advisory because it is not necessary), SAT counterexamples with NL feedback, repair loop, translation certificate. 5 tests: pass. First evidence on existing B2-32B-CoT Bool-V3 outputs: sound (0 false alarms on 39 correct formulas and on all references after fixing two extractor bugs found by this very check); hard conditions catch 0/16 wrong formulas; advisory coverage flags 10/16 (3/39 false flags). Honest reading: polarity/relevance errors are rare; most translator errors are omissions or structure errors.
- All tests: 24 V4 + 37 V3 pass.
- **Stopped for the authors** at the GPU blocker (see Phase 0). Everything else that remains (evidence on new images, LVIS evidence, every baseline, VLM panel, CEGTR LLM runs, cost) needs GPUs.

## GPU assignment resolved (2026-10-14)
- The authors assigned **GPUs 8 and 9** for the entire task ("All gpu are free you can use GPU 8,9 for this entire task with same proctitle as already used"). All V4 GPU jobs run through the existing `queue_vn89` daemon (`scripts/vnext/submit89.sh`), process title `Tahir-Code`; vLLM jobs use the separate env `/ceph_data/tahirahmad/GROUND_v2/envs/vllm` with `scripts/vnext/v4site` first on `PYTHONPATH` (pins the same title in vLLM's engine and tensor-parallel workers). GPUs 6/7 are not used. Models downloaded since Phase 0: Qwen3-VL-8B, Qwen3-8B, Qwen3-32B, DeepSeek-R1-Distill-Qwen-32B, OWLv2-large (all verified complete).

## Phase 2–4 — benchmarks, gold verification, analysis, pre-registration lock (2026-10-14)
- **Benchmarks** (`benchmarks_v4/build_v4_benchmarks.py` → `ontocontrol/v4/`): 900 unused COCO∩LVIS∩VG images (DEV 300 / TEST 600); PartialMix-H, PartialMix-W, PartialMix-LVIS, Bool-V4, Count-V4, Attr-V4; nonce/neutral/misleading names. Sizes in `REPORT.json`.
- **Gold verification** (`verify_v4_gold.py`, independent re-implementation via the V3 compiler / SMT fragment): **0 mismatches on every benchmark** (`GOLD_VERIFICATION.json`), after fixing, all before any model output: (i) the SMT encoder ignoring unrelated evidence; (ii) attribute gold vs SMT (COCO authoritative, per-class VG coverage); (iii) world gold used one external per atom while the compiled formula has one per open concept in the closure → builder now uses per-concept externals (`expand_ext`).
- **World gold** (PartialMix-W, the H4 benchmark): an external name "other kinds of X not listed" is TRUE if an LVIS-positive object is an unlisted kind of X; FALSE if every LVIS class that is an unlisted kind of X is verified absent (LVIS-vocabulary world, the world in which ρ̂ is estimated); a *strict* variant (FALSE only if X's subtree is also fully covered by LVIS — true for none of the 44 open concepts) is reported as a secondary column. Reason for the choice, recorded before outputs: under the strict gold no external can be NO, so the credal tier can only lose and H4 would be untestable by construction.
- **Analysis** (`evaluation/v4_confirmatory.py`) dry-run end-to-end on synthetic evidence (`OC_V4_NB=200`); design problems found by the dry run and fixed before the lock: H4's operating point had been selected on formal gold (→ never answer; now selected on PartialMix-W CAL-CONF against world gold by macro-recall, separately per ρ); H2's Holm p-value was 1 − p(exceeds) (now the one-sided "below bound" binomial test); WMC treated externals as free intervals so it could never answer NO (now point probabilities from the same calibrated evidence, hyponyms and ρ̂, coverage matched by prediction-only thresholds); oracle rows excluded from the H1 competitor set; GROUND-V4 on PartialMix-LVIS added (pooled calibration). Venn–Abers PAV switched to sklearn's compiled implementation (exactly equivalent on 600 random cases; ~100× faster).
- **CEGTR on V4 text.** The extractor did not parse the V4 definition phrasing (all 72 reference formulas violated); added V4 patterns and negation-scope polarity (a sound necessary condition: a formula over and/or/not is monotone in a leaf all of whose occurrences are under even negation). References: 0 hard violations, 3 advisory. V3 detectability result unchanged.
- **Annotation / panel package.** Definitions were non-recursive and omitted removals/additions; now the exact shared text every baseline sees (`v4_prompts.definitions`). Same 900 items, same order.
- **Translator parsing** shared by all methods (`cegtr/parse.py`, 3 tests); exact SMT equivalence for fragment formulas (`equivalent_smt`, test).
- Tests: 30 V4 + 37 V3 + 124 root pass. `/verify`: 22 pre-existing R1 errors in legacy GROUND-X result dirs (CHAIRMARGIN, MMHALLOCK, E57, CHAIRDEV3; no manifests), unrelated to V4 and left untouched.
- **LOCK**: commit `3d4bd46` — `PREREGISTRATION_HASHES.json` (sha256 of 46 files at `02b47ec`: benchmarks, ontologies, labels, vocabulary, analysis, prompts, runners, V4 modules) + `preregistration_v4.pdf` (registry URL placeholder for the authors). No V4 model output existed at that commit.
- Written after the lock (prompt text taken from the locked `v4_prompts.py`; new wording noted): `oc_v4_incontext_vllm.py` (Qwen2.5-VL-32B; the CoT ending "Think step by step about which defined categories are visible, then finish with …" is new), `oc_v4_panel.py` (annotator instructions verbatim).

## Phase 5 — GPU runs (GPUs 8, 9)
- J1 hyponym expansion (Qwen2.5-32B, TP=2): submitted 2026-10-14 14:58 UTC.
- **J1 failed** (2026-10-14 15:00): the vLLM env (`envs/vllm`, torch 2.13+cu130) needs a CUDA-13 driver; this machine has driver 535 (CUDA 12.2). Building `envs/vllm12` (vLLM 0.11.0, torch cu128 — the CUDA line the main env already runs on). All vLLM jobs wait for it.
- **J2 evidence** started on GPU 8 (mllm; first attempt failed on `HF_HUB_OFFLINE=1` — a Hub metadata call during processor load — resubmitted without it) and GPU 9 (det). Hyponym probes (m7_hypo, owl_hypo) are re-run after J1 (the script is resumable per evidence file).

### Changes to the locked analysis script after the lock (all before any V4 model output was analysed; diff in git)
1. Pre-registered ablations that the locked script did not implement: crisp 0.5 threshold, V3-style symmetric band (t selected on CAL-CONF), strong Kleene, ρ = 1 and WMC at matched coverage on PartialMix-H.
2. The pre-registered ρ sensitivity {0, 0.5ρ̂, ρ̂, 2ρ̂, 1} moved from PartialMix-H (where the formal-gold operating point never lets the credal tier answer, so all rows were identical) to PartialMix-W against world gold, at the ρ̂ operating point selected for H4 and at (1 − α, α).
Neither change touches H1–H5, their gold, their operating-point rules or their statistics.
- **2026-10-15/16 operations.** vLLM 32B jobs: custom all-reduce disabled (no P2P), `enforce_eager` + 0.92 memory (start-up OOM with 30.5 GiB/GPU bf16 weights), exit guard (vLLM hung after worker OOM, holding GPUs for hours). Two server reboots: `v4_resume.sh` (@reboot) restarts the vn89 daemon and the chain; the chain skips finished jobs; runners repair zero-filled JSONL tails left by power loss (backups kept). J1 hyponyms done (r4): 1,065 hyponyms for 54 open concepts. J2 hyponym probes resumed after trimming the NUL-filled tail lines.
- **Qwen3-VL-8B speed.** The stock bf16 Conv3d patch embedding took 7–14 s per image; replaced by the identical linear map as an fp32 matmul (0.15 s; closer to the fp64 reference than the stock Conv3d: max |err| 0.0146 vs 0.0177). In-context Qwen3-VL-8B restarted from scratch with it (30 → 273 rows/min); the 2,117 earlier rows are set aside, not used.
- **2026-10-16 descriptive scripts (outside the confirmatory family; run once after `v4_confirmatory.py`).**
  `evaluation/v4_certificates_change.py` — T5 (certified answers per α ∈ {0.01, 0.02, 0.05, 0.10, 0.20}: realised error vs |leaves|·α bound, witness sizes, producer/verifier time, four tamper checks) and T6 (the 11 Google Product Taxonomy releases, parsed and mapped exactly as in V3, plus six policy edits scripted by the study authors — not human-authored edits; stale/valid certificates, incremental = full recompilation, new leaf queries). Dry-run on DEV CAL-CONF only.
  `evaluation/v4_posthoc.py` — T1 accuracy CIs (image-cluster bootstrap) and GROUND − method paired two-way bootstrap per benchmark, T8 panel agreement (per model, majority, pairwise κ, disagreement by family × gold state), panel-gold column of T1, T9 accuracy by name condition. Operating points are read from the confirmatory JSON, never re-selected.
  `scripts/vnext/oc_v4_cost.py` (job 14) — T7: 100 TEST images + 3 warm-up, workloads W1–W4 (W4 = 10 renamed ontology versions), GROUND-V4 with/without detectors vs in-context B1 with one cached prefix and prompt memoisation, same process, interleaved, p50/p95.
  `evaluation/v4_tables.py` extended to T1 (with CIs) – T9 and the figure CSVs; `evaluation/v4_check_paper.py` is the macro checker.
- **Pre-registered baselines missing from the locked script, added to `v4_posthoc.py` (2026-10-16; descriptive, not in the Holm family):** noisy-OR (product / noisy-OR composition over the same point probabilities as the WMC comparator), top-k (k most probable leaves present, k on CAL-CONF), conformal selective prediction on the WMC point probability (CRC of the selective error at α), a trained three-way logistic head (CAL-FIT question features: WMC probability, credal bounds, #variables, open), and confidence abstention of the in-context B1 rows at GROUND-V4's TEST coverage. Thresholds/k/training on DEV only. Implemented after the 7B/8B in-context outputs existed but before any TEST analysis; dry-run on DEV with TEST reads redirected (`OC_V4_PH_DRY`). Also `H2_joint`: P(certified ∧ wrong) over all TEST questions vs the mean |leaves|·α — the quantity the theorem bounds (the locked H2 compares the conditional rate; both reported).
- Test `test_banded_intervals_recover_v3_supervaluation` renamed `..._crisp_supervaluation` (anonymity); 30 V4 tests pass.

### 2026-10-16 23:17 UTC — exploratory Qwen2.5-32B step-by-step row
- V4J9rs_qwen25_32b (corrected prompt, SC x5, as pre-registered) finished in 617 s: Qwen2.5-32B-Instruct has no thinking mode and the
  shared reasoning prompt does not ask for step-by-step reasoning, so it answered every question with a single "Final answer:" line
  (mean 5.6 generated tokens vs 745 for Qwen3-32B thinking and 486 for R1-Distill). The pre-registered row is kept as run.
- To avoid an under-powered baseline, an exploratory row V4J9rs_qwen25_32b_cot (OC_PROMPT=corrected_cot: the same prompt plus one
  step-by-step instruction) is queued (tmux v4cot, scripts/vnext/v4_extra_cot.sh). Its file tag is outside the locked H1 glob, so it
  never enters the confirmatory competitor selection; it is reported as a descriptive row and labelled exploratory in the paper.
- V4J12tr_qwen25_r2 (translators) DONE after the python-sat fix.

### 2026-10-17 07:40–08:00 UTC — two harness fixes (all methods), affected rows re-generated
- V4J12tr_qwen3_r2 failed (prompt 14,389 > 14,336 tokens in the Logic-LM loop: truncated Qwen3 thinking fed back as the assistant turn).
  Fixed in oc_v4_translate_vllm.py (truncated thinking dropped from history; per-request budget capped to the context left). Qwen2.5
  translator outputs unaffected. Resubmitted as V4J12tr_qwen3_r3 (tmux v4tr).
- Name-link bug in v4_prompts.definitions: 24 rule-type PartialMix-H concepts, under renaming, were asked about a name no definition
  mentioned (text baselines only; GROUND-V4 and B0 unaffected). Fixed; v4_namelink_patch.py superseded the affected rows (406 per
  reasoning file, 485 per in-context B1/B1f PartialMix-H file; originals in outputs/superseded_namelink_20261017/ with a sha256 manifest);
  the eight affected jobs are re-submitted as <job>_nl (tmux v4nl) and generate only those rows. Both in docs/HARNESS_CHANGELOG.md.

### 2026-10-18 03:30–04:00 UTC — panel
- Annotation items regenerated with the name-link fix (62 definitions changed; GROUND_V4/prereg/DEVIATIONS.md). The Qwen-32B panel job,
  which had read the old items, was stopped by the author at model load (rc 143) and is re-queued as V4J13panel_qwen32_r2 (tmux v4pan).
- V4J13panel_internvl8 failed at start: sentencepiece 0.2.2 in envs/vllm12 rejects the InternVL2.5 tokenizer.model ("piece must not
  include null character"; the tokenizer loader then returned a bool). vllm12 pinned to sentencepiece 0.2.1 (as in the main env);
  re-submitted unchanged as V4J13panel_internvl8_r2 (running). V4J13panel_llama11 running (HF, main env).

### 2026-10-18 06:27–11:15 UTC — cost run and the single confirmatory analysis
- All model jobs finished (namelink fill-ins end 06:24Z). V4J14cost ran alone on GPUs 8–9 (no other V4 job, no analysis on the CPU) →
  `GROUND_V4/results/v4_cost.json` (100 TEST images + 3 warm-up, W1–W4).
- `v4_confirmatory.py` run exactly once (NB = 10000, code f580b0f, 42 min); stdout and the result sha256 archived in
  `GROUND_V4/results/stdout/`. Holm-adjusted: H1 p = 3e-4 (GROUND-V4 vs the CAL-CONF-selected reason_sc_qwen3_32b_corrected), H2
  p ≈ 8e-150 (certified error below the bound), H3 p = 0.013 (CEGTR vs B2-CoT, both translators) — supported. **H4 not supported:**
  rho-hat is worse than rho = 1 (macro-recall delta negative, CI excludes 0; p_holm = 1). H5 descriptive (panel κ moderate).
- Then `v4_certificates_change.py`, `v4_posthoc.py` (2 h), tables + appendix tables, paper build; checker PASS (638 macros, 0 TBD).
- Losses found and to be stated: noisy-OR (post-hoc pre-registered baseline) beats GROUND-V4 on Bool-V4 accuracy; GROUND-V4 is below several
  in-context rows against the panel-majority gold on Bool-V4; CEGTR not equivalent to the exact compiler within 1 pt (TOST).
- Oracle-evidence reasoning rows score below the self-consistent corrected rows: with greedy decoding and the pre-registered 6144-token
  budget, many oracle generations exhaust the budget and are unparsed (TEST keys: Qwen3-32B 381 of 3600 unparsed, 354 at exactly 6144 tokens; R1-Distill 416, 296 at the budget; Qwen2.5-32B none — the earlier 447/483 count included DEV rows).
  Locked protocol; reported, not changed.
- T1's Bool-V4 GROUND-V4 macro-recall/coverage/unjustified-NO had no source (the locked script stores accuracy only): added the descriptive
  `v4_bool_metrics.py` (DEVIATIONS.md).
- The two 153 MB ViperGPT translator outputs moved to Ceph (`GROUND_v2/v4_outputs_large/`, sha256 verified) with symlinks in place.
- Results prose (sections 07–10) being written from macros.
- Final checks 2026-10-18: `pytest GROUND_V4/tests` 30 passed. `scripts/verify_results.py --strict` rc 1 with 22 errors, all in pre-V4
  experiments (E57 ×6, CHAIRMARGIN ×10, CHAIRDEV3 ×1, MMHALLOCK ×5: metric files without run_manifest.json) and none in V4; V4 jobs carry only the
  warning "launched from a dirty tree" (the worktree had uncommitted files at submission; each manifest records the commit SHA). Log:
  `/ceph_data/tahirahmad/GROUND_v2/logs/v4/verify_strict.txt`.
