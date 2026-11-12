# CLAUDE CODE MASTER PROMPT — GROUND-V4 Claude

You are the lead research engineer and lead author for the next version of the GROUND-ONTO project. The current paper (GROUND-ONTO V3, "Knowing When the Definitions Decide") received a critical review (reproduced in §1 below) scoring **Soundness 3/5, Excitement 2/5, Overall 2/5, borderline reject**. Your mission is to turn it into a paper that a top-tier reviewer (NAACL/ACL/EMNLP/ICML) would score **4.5/5 or higher**, by (i) resolving every weakness with real experiments, (ii) adding contributions that are novel by top-tier standards, (iii) improving GROUND's empirical results wherever that is possible honestly, and (iv) writing the complete paper in LaTeX, titled **"GROUND-V4 Claude: …"** (you choose the subtitle; it must name the central new idea), with all figures in TikZ/pgfplots.

Work autonomously end to end. Do not stop to ask questions unless an action is irreversible and could reasonably go either way. Keep a running log in `V4_PROGRESS.md` at the repo root; update it after every phase.

---

## 0. Non-negotiable ground rules

1. **Scientific integrity above everything.** Every number in the paper is generated from a result file by a script and inserted as a macro. Never type a number by hand, never estimate, never extrapolate, never "fill in" a missing cell. If an experiment fails or produces a negative result, report it as such. A paper with honest 4.2 is worth more than a fabricated 4.8. Keep the authors' existing macro-regeneration checker and extend it to V4.
2. **Compute.** You have exactly four GPUs: **CUDA device indices 6, 7, 8, 9, each an RTX A6000 48 GB**. Never touch any other GPU. Set `CUDA_VISIBLE_DEVICES` explicitly on every job. Default allocation (change if a job needs it, and record the change in the log):
   - GPU 6 — perception / evidence layer (7B MLLM + detectors), calibration, conformal fitting.
   - GPU 7 — 7B baselines (in-context, direct CoT), reasoning-only 7B, ablations.
   - GPUs 8+9 — 32B-class and reasoning-tuned models in **bf16 with tensor parallelism across the two cards** (vLLM `--tensor-parallel-size 2` or HF `device_map` over both), so that no headline baseline is ever run in 4-bit again. 4-bit is permitted only as an explicitly labelled extra row.
3. **Process title.** The existing code sets a process title for GPU jobs (search: `grep -rn "setproctitle\|proctitle\|prctl" .`). **Every new job must use exactly the same proctitle mechanism and the same title string/pattern as the existing code.** Do not invent a new one. If titles are parameterised (e.g. by job name), follow the existing parameterisation convention.
4. **Job queue.** Reuse the repository's existing queue/logging system (the one that records command, environment, start/end times and log per job). Every GPU job goes through it. Every result file gets a content hash listed in the manifest.
5. **Minimal, surgical code changes.** Preserve the working V3 reasoning core (compiler, exact evaluator, certificates, verifier, property tests). Add new modules alongside it; modify existing functions only where required, and explain each modification in a commit message. All 37 property tests must keep passing; add new property tests for every new theorem.
6. **Determinism.** Greedy decoding everywhere unless a method is defined by sampling (self-consistency); fixed seeds; seeds recorded.
7. **Pre-registration is real this time.** Hypotheses, analysis script and benchmark hashes are committed and the commit hash is written into `PREREGISTRATION.md` **before** any V4 model output exists on the new test images. Additionally generate an OSF-/AsPredicted-style pre-registration document (`preregistration_v4.pdf`) that the authors can upload to a public timestamped registry; the paper must cite the registry URL as a placeholder the authors fill in.
8. **Anonymity.** No mention of "earlier versions of our system", "previous reviews", "post-review", V1/V2 history, or internal review rounds anywhere in the paper. The trained GROUND MLLM (Appendix E of V3) is removed entirely.

---

## 1. The review you must resolve (verbatim summary of weaknesses)

- **W1 Circularity.** Gold = val(f_Q, δ*) = the system's own decision rule; no human validation of the semantics; baselines never specified against the semantics.
- **W2 Thin novelty.** Two-SAT thorough semantics, Tseitin exactness, monotonicity "theorem", certifying-algorithm pattern are all standard; fragment is propositional logic over 80 COCO classes; Prop. 3 fixed a bug that never fired.
- **W3 Fair baseline nearly ties.** B2 (LLM translator → same evidence/evaluator) is the realistic deployment and trails by only +3.4 / +0.86 (n.s.) / 0.00. The 40-point gaps are against 7B in-context prompting, already known to be the wrong interface.
- **W4 Weak baselines + prompt confound.** Single model family, 32B in NF4, 512-token CoT, 200 questions, no reasoning-tuned or frontier models, no few-shot, three-way prompt scored by first-token argmax; reasoning-only prompt asserts "every other object type is absent" (closed world) while definitions are open.
- **W5 Pre-registered operating point dominated.** Crisp threshold (96.6) and WMC (95.8) beat the band (94.5); recommended hybrid is not the pre-registered system.
- **W6 Certificates certify the easy part.** All residual errors are perceptual; certificates say nothing about perception; tamper detection is true by construction.
- **W7 Low ecological validity.** 80 COCO classes; open/closed by hash; 65 template concepts; nonce names; no human ontologies; external names forced to U although OWLv2 is open-vocabulary — UNKNOWN labels are manufactured.
- **W8 Pre-registration unverifiable and hypotheses unfalsifiable.**
- **W9 Fit and focus.** Sections 8–15 and App. D–E are a different paper; anonymity leaks.
- Minor: "no training" vs trained calibrator; τ_lo grid vs selected values inconsistency; A0 not checked; two-image cost table; missing related work (open-world KBQA, LLMs as DL reasoners); 7B translator mostly unparseable.

Produce a file `REVIEW_RESOLUTION_MATRIX.md` that maps every item above to the concrete experiment, section and figure that answers it, and keep it updated.

---

## 2. Phase 0 — Reconnaissance (do this first, before any code)

1. Read the whole repository: reasoning core, evidence layer, benchmark builders, baselines, job queue, macro checker, LaTeX sources, result manifests. Write `REPO_MAP.md` (modules, entry points, data paths, result-file schema, how macros are generated, proctitle mechanism, queue usage).
2. Verify the V3 artefacts reproduce: re-run the macro checker and the 37 property tests. Record the exact status.
3. Inventory available models on disk / HF cache and API keys in the environment (do not print secrets). Candidate list below; use what is available and record what is not.
4. Confirm GPU 6–9 availability (`nvidia-smi -i 6,7,8,9`) and free memory; record that other users may share the cards and that all timings will be reported with that caveat.

---

## 3. Phase 1 — New contributions (the novelty that must exist)

The V3 story was "exact propositional supervaluation over banded detector evidence". That is not enough. GROUND-V4 Claude must make the following five contributions, each with a formal statement, an algorithm, a property test against an independent oracle, and an experiment. Together they move the paper from "a solver beats prompting" to a new semantics-plus-guarantee for answering under incomplete definitions with uncertain perception.

### C1. Credal supervaluation with open-vocabulary expansion of external names (resolves W2, W7)

**Problem.** V3 forces every external name ("other kinds of decor not listed") to U, so an open concept can never be NO. This manufactures UNKNOWN and ignores that OWLv2 / Grounding-DINO are open-vocabulary.

**Method.**
- Every propositional variable x receives a **credal interval** [l_x, u_x] ⊆ [0,1] instead of a point or a band.
- Leaves: [l, u] from the conformal procedure in C3 (a calibrated lower/upper probability).
- External name m of concept X: expand m with an LLM into a hyponym set H(m) = {h_1,…,h_k} (k ≤ 20, cached per (ontology, concept)); ground each hyponym with the open-vocabulary detector(s) and the MLLM yes/no probe to obtain p(h_i | I); set
  l_m = 1 − ∏_i (1 − p_lo(h_i)),   u_m = min(1, 1 − ∏_i (1 − p_hi(h_i)) + ρ_X),
  where ρ_X ∈ [0,1] is the **residual openness** of X: the estimated probability that a member of X outside H(m) is present in an image. Estimate ρ_X per concept on DEV using LVIS (1,203 classes on COCO images) as a proxy for "the world beyond the vocabulary": map LVIS classes to X by name/synonym matching, measure how often an X-member not in H(m) ∪ L(X) appears. Report the estimate, its uncertainty, and a sensitivity analysis over ρ_X ∈ {0, 0.5ρ̂, ρ̂, 2ρ̂, 1}. ρ_X = 1 recovers V3 semantics exactly (prove this).
- **Credal value** of a formula f: compute [P_min(f), P_max(f)] over all probability assignments consistent with the intervals, assuming independence across variables (state this assumption; add a dependence-robust variant via Fréchet bounds as an ablation). Exact computation: for monotone (unate) formulas the extremes are attained at interval endpoints (prove); for non-unate formulas use Shannon expansion on repeated variables + endpoint enumeration on the remaining ones (prove correctness; bound complexity; fall back to an explicit ERROR beyond a budget, never to UNKNOWN).
- **Decision rule**: YES if P_min > a, NO if P_max ≤ b, UNKNOWN otherwise, with (a, b) selected on DEV and **also** reported at a fixed, semantically meaningful operating point (a = 1 − α, b = α for the conformal α of C3). Prove: with point intervals (l = u) and ρ = 1 the rule coincides with V3's supervaluation value; with ρ = 1 and bands it coincides with V3's band.
- Novelty statement for the paper: *supervaluation over credal sets unifies three-valued determinacy (V3), weighted model counting (V3's best-performing exploratory variant) and open-world openness in one semantics with one parameter per open concept; it makes NO possible for open concepts exactly when the residual openness is small, and it is exact.*

### C2. A richer decidable fragment: counting, attributes and object-level conjunction via SMT (resolves W2)

- Extend the ontology language with: cardinality atoms `count(O) ≥ k`, `count(O) ≤ k`; attribute atoms `has(O with A)` where A is an open-vocabulary attribute phrase grounded by the detector/MLLM on each detected instance; object-level conjunction `has(O1 ⊓ O2)` (same instance); and object concepts defined by intersection with an attribute. Keep acyclicity; keep validation; everything else is REJECTED with a reason.
- Compile to **linear integer arithmetic + propositional** constraints and decide the thorough/credal value with two Z3 queries (SAT of f ∧ δ and SAT of ¬f ∧ δ), with instance-level evidence encoded as integer counts with intervals [c_lo, c_hi] from C3 applied to detection counts.
- Prove exactness for the new fragment; add property tests against brute-force enumeration over small instance sets.
- Build **Count-V4** (cardinality templates: "at least two chairs and no more than one table") and **Attr-V4** (attribute templates: "a red vehicle and no person") benchmarks from COCO instance annotations + attribute labels (use COCO-Attributes / Visual Genome attributes where they overlap COCO; otherwise obtain attribute gold from a frozen large VLM *only for DEV*, and collect human attribute labels for TEST per C6).

### C3. Conformal risk-certified decisions: certificates that bound perception error (resolves W6)

- Replace the ad-hoc band by **conformal risk control** (Angelopoulos et al. 2024) on leaf decisions: fit thresholds on a calibration split so that, for a user-chosen α, the per-leaf false-determinate rate is ≤ α with a finite-sample guarantee (split conformal; report the exact guarantee and its i.i.d. assumption; test exchangeability between DEV and TEST empirically).
- Propagate to answers: prove a **per-answer risk bound** — if every certified leaf decision in a minimal witness W has false-determinate probability ≤ α, then P(certified YES/NO is wrong) ≤ |W|·α (union bound), and give a tighter bound under the independence assumption. The **certificate now carries α, |W| and the resulting risk bound**, so a certificate finally says something about perception.
- Empirical validation: on TEST, compare realised error of certified determinate answers to the bound at α ∈ {0.01, 0.02, 0.05, 0.1}; plot coverage/risk curves; show that the bound holds.
- Keep the independent Z3 verifier and extend it to check the conformal threshold against the stored calibration set hash and to recompute the risk bound.

### C4. Counterexample-guided translation repair (CEGTR) for natural-language definitions (resolves W3)

- The realistic deployment is natural-language definitions → formula. Make the translator part of the system and make it *better and checkable*:
  1. LLM translates the NL definition to the fragment (as B2).
  2. The compiler validates the formula (rejects anything outside the fragment).
  3. **Model-based checking**: generate *candidate counterexamples* — object configurations (assignments over the vocabulary) on which the LLM formula and a set of *automatically derived necessary conditions* from the NL text disagree (derived conditions: every listed member must imply membership; every removed member must not; each explicitly negated condition must falsify; closed concepts must be refuted when all listed members are absent; open concepts must not be refuted). Use SAT to find assignments violating any derived condition.
  4. Feed the counterexample back to the LLM in natural language ("Your formula says the image shows a Kitchen Appliance when only a vase is present; the definition lists no vase. Fix the formula.") and iterate (≤ 5 rounds).
  5. Output: formula + the list of derived conditions it provably satisfies (a *translation certificate*) + any condition it could not be made to satisfy (surfaced to the user).
- Evaluate on Bool-V3, the new Count/Attr benchmarks and on human-written definitions (C6): formula correctness (exact SAT equivalence), accuracy with GROUND's evidence, rounds needed, and compare against plain B2 and B2-CoT with the same model and against a strong reasoning-tuned model. Target: close the formula-correctness gap (39/56 → as close to 56/56 as possible) *and* report residual failures honestly.

### C5. The deployed system is the certified hybrid, pre-registered (resolves W5)

- GROUND-V4 Claude = C1 credal decision with C3 conformal intervals; determinate answers carry risk-certified certificates (C3); all answers are labelled certified/credal. The **pre-registered primary system** is this one, not a band. The V3 band, crisp threshold, WMC and Kleene are reported as ablations.
- Pre-register (a, b) selection rule and α before TEST.

### C6. Human-validated, human-authored, open-vocabulary benchmarks (resolves W1, W7)

1. **Human validation of the semantics.** Draw a stratified sample of ≥ 600 PartialMix questions (200 per gold state) and ≥ 300 Bool-V3 questions. Prepare an annotation interface (static HTML, one question per page: image, the definitions in plain English, three buttons YES/NO/CANNOT BE DECIDED FROM THE DEFINITIONS AND THE IMAGE, plus a free-text reason). Produce the annotation package, instructions and a pilot of 50 items. **If human annotators are not available to you, do everything up to the point of collection, write the collection protocol into the paper, and additionally run a 3-judge panel of strong, mutually independent VLMs (different families) under the same instructions as a stand-in, clearly labelled as such and never presented as human agreement.** Report agreement (κ, per-state confusion) between the formal gold and the human (or panel) labels; report GROUND-V4 and all baselines against *both* gold standards. If the formal gold and humans disagree systematically on some pattern, report it and discuss it; do not hide it.
2. **Human-authored ontologies.** Replace hash-assigned open/closed status by at least three independently authored ontologies: (a) the Google Product Taxonomy with its real "other" nodes as open; (b) a safety/compliance policy set written from public OSHA/ANSI style rules (write ≥ 25 rules in natural language first, then translate with C4, then have the formal version checked by a second author; store both); (c) an inventory/retail policy with exclusions. Every rule has a natural-language form (for CEGTR and in-context baselines) and a formal form.
3. **Open vocabulary.** Extend the leaf vocabulary from 80 COCO classes to **LVIS 1,203 classes** for a parallel benchmark (PartialMix-LVIS), using Grounding-DINO 1.5/1.6 or OWLv2-large + the MLLM probe as evidence, so that "other kinds of X" can actually be grounded (C1). Report what happens to the UNKNOWN rate and to accuracy when the vocabulary grows.
4. **Real names.** Replace nonce names with real names on at least half of each benchmark (misleading and neutral draws), so that the lexical failure mode is tested on the primary benchmark, not only in a side experiment.
5. Verify every gold label by re-computation from the ontology and annotations; freeze; hash; record the hash in `PREREGISTRATION.md`.

---

## 4. Phase 2 — Strong, fair baselines (resolves W4)

All baselines run **after** pre-registration. Every baseline gets: (i) the same definitions in natural language and/or compiled form; (ii) an **explicit specification of the three-state semantics with three worked examples** in the prompt (so that W1's "never specified against the semantics" cannot be raised); (iii) few-shot (k = 3) and zero-shot variants; (iv) the full question set (no 200-question subsets) for every model that fits on GPUs 8+9 in bf16; (v) its own DEV-selected operating point where applicable.

Required baselines:
- In-context MLLM: Qwen2.5-VL-7B, Qwen2.5-VL-32B (bf16, TP=2), and Qwen3-VL (latest available checkpoint) — B0/B1/B1-c/three-way, with and without few-shot, with direct CoT at 2,048 tokens.
- Reasoning-tuned LLMs on the **reasoning-only** control: Qwen3-32B (thinking mode), DeepSeek-R1-Distill-Qwen-32B, and any frontier API model available via environment keys (GPT-5-class, Claude, Gemini), each with ≥ 4,096 thinking tokens, self-consistency (5 samples, majority) as an extra row. **Fix the prompt confound: the evidence statement must read "over the N vocabulary object types; objects outside this vocabulary may be present" — never assert a closed world.** Include both V3's original (confounded) prompt and the corrected prompt as separate rows and discuss the difference.
- Program-synthesis baselines: B2 / B2-CoT with Qwen2.5-32B and Qwen3-32B (thinking), ViperGPT-style and Logic-LM-style pipelines re-implemented minimally over the same evidence; CEGTR (C4) as ours.
- Probabilistic-logic baselines: WMC (point probabilities), DeepProbLog-style noisy-or, and a Scallop-style top-k program, all over the same evidence.
- Abstention baselines: confidence abstention at matched coverage, conformal selective prediction (Angelopoulos), and a trained three-way classifier head on DEV (so that "a learned abstainer" is covered).
- Perception upper bounds: oracle leaves; oracle leaves + LLM reasoning (to isolate reasoning error with perfect perception, on the full set).

Report for every baseline: accuracy (three-state and forced), per-state recall, unjustified-NO rate, selective accuracy at matched coverage, latency.

---

## 5. Phase 3 — Improving GROUND's own numbers (honestly)

Since every residual V3 error is perceptual, improve perception and calibration, and report ablations:
1. Evidence sources: MLLM margin (Qwen2.5-VL-7B and Qwen3-VL-8B if available) + OWLv2-large + Grounding-DINO; late fusion by the per-leaf logistic calibrator; try isotonic and temperature + per-leaf offset; select on DEV by cross-validated NLL; report ECE overall and positive-class, per object size.
2. Small-object recall: multi-crop / tiled evidence for small objects (tile the image 2×2 and 3×3, take the max per leaf), since V3 identified small-object recall as the dominant loss.
3. Test-time selective second source (already in V3) generalised to three sources.
4. For every improvement: DEV-selected, evaluated once on TEST, reported with two-way bootstrap CIs. If an improvement does not help, keep the row and say so.

---

## 6. Phase 4 — Pre-registered hypotheses (falsifiable) and statistics (resolves W8)

Pre-register, before any V4 output on TEST, hypotheses of the form (fill in with the actual benchmarks):
- H1: GROUND-V4 Claude three-state accuracy on PartialMix-H (human-validated gold) exceeds the best reasoning-tuned 32B model with the corrected prompt and self-consistency. (This can fail; that is the point.)
- H2: The conformal risk bound on certified determinate answers holds on TEST at α = 0.05 (realised error ≤ bound).
- H3: CEGTR formula correctness on Bool-V3 + Count-V4 + Attr-V4 exceeds B2-CoT with the same model, and the accuracy difference between CEGTR and the reference-formula system is within ±1 point (TOST, margin pre-stated).
- H4: Credal supervaluation with estimated ρ_X has higher three-state accuracy than V3's ρ = 1 semantics on PartialMix-LVIS **and** a lower unjustified-NO rate than WMC at matched coverage.
- H5: Human (or panel) agreement with the formal gold is ≥ 0.8 κ on determinate states and ≥ 0.6 on UNKNOWN; report whatever is observed.
Statistics: two-way (image × concept) paired bootstrap, 10,000 resamples, Holm over the family; TOST for equivalence claims; effect sizes; exact McNemar for paired subsets; report the number of images and concepts as the effective sampling units. Run the analysis script exactly once after all outputs exist; archive its stdout.

---

## 7. Phase 5 — Experiment plan and GPU schedule

Write `EXPERIMENT_PLAN.md` with every job, its GPU assignment, estimated time, input hashes and output path, then execute via the existing queue. Suggested order:
1. GPU 6: evidence for all images × full vocabulary (COCO-80 and LVIS-1203), all sources, cached; calibration + conformal fitting on DEV only.
2. GPU 7: 7B baselines and ablations, in parallel with (1) once evidence exists.
3. GPUs 8+9: 32B/reasoning baselines, CEGTR translation runs, panel judges.
4. CPU: compilation, exact/credal evaluation, certificates, verification, bootstraps, LVIS-based ρ̂ estimation.
Run independent jobs concurrently across the four cards; never oversubscribe a card beyond its 48 GB (check with `nvidia-smi` before launching; 32B bf16 needs both 8 and 9). Record wall-clock with the shared-GPU caveat.

Required result tables (each generated by script, each with CIs):
T1 main results on PartialMix-H (formal gold and human/panel gold), Bool-V3, Count-V4, Attr-V4, PartialMix-LVIS, human-authored ontologies — all methods.
T2 reasoning-only controls (confounded vs corrected prompt; 7B, 32B, reasoning-tuned, frontier, self-consistency).
T3 translators: B2, B2-CoT, Logic-LM/ViperGPT-style, CEGTR — formula correctness, rounds, accuracy, controlled operating point.
T4 ablations: V3 band / crisp / WMC / Kleene / credal (ρ sensitivity) / conformal α sweep / evidence sources / tiling.
T5 risk-certified answers: bound vs realised error per α; witness sizes; verifier timings; tamper detection (one line, not a result).
T6 ontology change: 11 real taxonomy releases + human-authored policy edits; stale/valid certificate counts; evidence reuse.
T7 cost: equal-caching, ≥ 100 images, all workloads, p50/p95, with and without detector; state plainly where in-context is cheaper.
T8 human/panel validation: agreement matrices, κ, disagreement analysis by pattern.
T9 renaming (neutral / misleading-absent / misleading-present) on the primary benchmarks for all methods.

---

## 8. Phase 6 — The paper (LaTeX, ACL/NAACL template, no page limit)

Write `paper_v4/main.tex` with `acl.sty` (anonymous), bibliography in `main.bib`, all figures as TikZ/pgfplots sources under `paper_v4/figures/` reading CSVs that your scripts generate (no hand-drawn numbers). Title: **"GROUND-V4 Claude: <subtitle naming the central idea, e.g. Credal Supervaluation with Risk-Certified Answers under Open Ontologies>"**. The paper must be self-contained, focused on V4, and must not contain the V1/V2 history or the trained-model appendix.

Required sections (all fully written, no placeholders except the registry URL):
1. Abstract (≤ 250 words; state the semantics, the guarantee, the human-validated result, and one honest limitation).
2. Introduction — three uncertainties; why point-probability, band and open-world-only semantics each fail; the credal idea; contributions as a numbered list that a reviewer can check one by one.
3. Problem formulation — vocabulary, extended fragment (C2), credal intervals, credal supervaluation value, gold definition **and the human-validation protocol that makes gold externally meaningful**.
4. GROUND-V4 Claude — architecture (TikZ figure 1); evidence layer with conformal intervals; open-vocabulary expansion of external names with residual openness (TikZ figure 2 illustrating intervals propagating through a formula); exact credal evaluation; CEGTR (TikZ figure 3: the counterexample loop); risk-certified certificates and verifier; incremental compilation and closure binding (keep, shortened).
5. Guarantees — theorems with proofs (exactness of credal evaluation; recovery of V3 as ρ = 1; per-answer conformal risk bound; CEGTR soundness w.r.t. derived conditions; answer-preserving acquisition stated as a lemma, not a contribution); property-test table.
6. Benchmarks — PartialMix-H, PartialMix-LVIS, Bool-V3, Count-V4, Attr-V4, human-authored ontologies; construction, gold verification, human validation results (T8), real-name variants.
7. Experimental setup — models (all bf16), prompts (full text in appendix), operating points, pre-registration with commit hash and registry URL, statistics, compute.
8. Results — organised by research question: RQ1 does the semantics agree with humans; RQ2 three-state accuracy vs strong baselines (T1, T2) with pgfplots bar/forest plots; RQ3 open vocabulary and residual openness (sensitivity plot); RQ4 translators and CEGTR (per-template plot); RQ5 risk certification (bound vs realised plot); RQ6 ablations; RQ7 change and cost. Every claim cites a table or figure; every comparison has a CI.
9. Analysis — error taxonomy (interpretation / perception / determinacy / translation) for every method; where humans and the semantics disagree; failure cases with images (use `\includegraphics` for images, TikZ overlays for annotations).
10. What does not improve — a dedicated section, kept.
11. Related work — add open-world / unanswerable KBQA, LLMs as DL/OWL reasoners, credal networks and imprecise probability, conformal prediction in VQA, program-synthesis VQA, probabilistic logic programming, counterexample-guided synthesis (CEGIS) as the origin of C4.
12. Limitations — honest, including residual perception error, the independence assumption in C1, the i.i.d. assumption in C3, the size of the human study, cost.
13. Ethical considerations; Reproducibility statement (artefact contents, hashes, seeds, GPU hours).
14. Appendices: full prompts; proofs omitted from the body; additional tables; annotation instructions; CEGTR traces; extended cost tables.

Figures (TikZ/pgfplots, all required): architecture; credal interval propagation example; CEGTR loop; results forest plot per benchmark; ρ sensitivity; conformal bound vs realised; per-template translator accuracy; risk–coverage curves; ontology-change timeline. Use a consistent colour scheme defined once in `figures/style.tex`. Compile with `latexmk -pdf`; the build must succeed with zero undefined references and zero overfull warnings above 10 pt.

Writing standard: publication-ready, precise, no filler, no hedging adverbs, no self-congratulation; claims scoped exactly to what the tables show; every number from a macro. Run the macro checker before declaring the paper done.

---

## 9. Deliverables and acceptance criteria

Done means all of the following exist and pass:
- `REPO_MAP.md`, `REVIEW_RESOLUTION_MATRIX.md` (every W-item resolved with a pointer), `PREREGISTRATION.md` + `preregistration_v4.pdf` with the pre-output commit hash, `EXPERIMENT_PLAN.md`, `V4_PROGRESS.md`.
- New modules: `credal/` (C1), `fragment_v4/` (C2), `conformal/` (C3), `cegtr/` (C4), `benchmarks_v4/` (C6), `baselines_v4/`, each with tests; all old and new property tests passing (list them in a table in the paper).
- Result manifest with content hashes for every result file; macro checker passing; `paper_v4/main.pdf` built from source.
- `SUMMARY_FOR_AUTHORS.md`: what was run, what improved, what did not, which hypotheses held, any deviation from the plan and why, and an honest self-assessment of remaining weaknesses a reviewer could still raise.

If any phase cannot be completed (missing model, no API key, no annotators, GPU memory), do not fake it: implement everything up to the blocking step, mark the gap in `V4_PROGRESS.md` and in the paper's limitations, and continue with the rest.
