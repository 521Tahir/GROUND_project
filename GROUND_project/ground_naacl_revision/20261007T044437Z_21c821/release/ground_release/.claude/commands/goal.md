---
description: Advance GROUND toward a complete, verified, submission-ready result set. Resumable.
argument-hint: "[optional: experiment id, e.g. E07, or 'optimize', or 'status']"
allowed-tools: Bash, Read, Edit, Write, Glob, Grep, Task, TodoWrite
---

# /goal — GROUND autonomous work loop

Argument (may be empty): `$ARGUMENTS`

You are advancing the GROUND project toward a complete, verified, submission-ready result
set. **All state lives on disk**, so you resume from wherever the last invocation stopped.
Nothing is held in your head between sessions — if it matters, it is written down.

Before starting, re-read `CLAUDE.md` §0 (non-negotiable rules). They override anything below.

---

## Phase 0 — Orient (always, every invocation)

1. `source scripts/env.sh` and confirm `$GROUND_CEPH` resolves and is writable.
2. `git status` — if the tree is dirty from a previous session, understand why before
   touching anything. Do not blow away uncommitted work.
3. Read `docs/EXPERIMENT_REGISTER.md`. This is the task state machine.
4. `python scripts/gpu_queue.py status` — what is running, what finished, what crashed.
5. `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv` — confirm GPUs
   5–9 are ours and see which are free.
6. Post a `TodoWrite` list for this session so progress is visible.

If `$ARGUMENTS` names an experiment (`E07`), work only on that. If it is `optimize`, jump
to Phase 4. If it is `status`, report and stop. Otherwise proceed in order.

---

## Phase 1 — Foundations (blocking; nothing else runs until these are green)

Check each; if not done, do it, then stop and report.

**1.1 Path hygiene.** Ceph symlink exists, no space in any path used by a script,
`scripts/env.sh` present and sourced by everything.

**1.2 Migration to v2 methodology.** Work through `docs/MIGRATION_PLAN.md`. The v1 code
implements superseded equations. In particular these three are *correctness* fixes, not
refinements — the paper's claims are false without them:

- **Disjointness loss**: replace the product-over-dimensions form with the log-volume form
  (METHODOLOGY Eq. 4). The old form cannot reach zero and underflows in high dimension,
  silently disabling the constraint.
- **AGCA compatibility**: replace any dense `N×N` concept matrix with sparse top-k/top-m
  gathering plus rank-`r` signature factorization (Eq. 15). The dense form is not
  implementable at our vocabulary size.
- **CRD violation energy**: replace per-vocabulary-token evaluation with the static
  token→concept bucket map. Per-step cost must be independent of `|V|`.

Also add: per-subtree learnable curvature, entropy-gated `β_t` (Eq. 18), the certificate and
CCR metric (§III-G), and `OCR-held` against the 20% axiom holdout.

**1.3 Tests.** `pytest tests/ -q` green. Mandatory tests:
- Each constraint loss produces a **non-zero gradient** on a synthetic violating pair, at
  bf16 and at the deployed `d_E`. This is the R6 test that would have caught the v1 bug.
- `ℓ_⊑(C,D) → 0` for a hand-built containment case; `ℓ_⊥ → 0` for separated boxes.
- Certificate soundness: on a synthetic exact-geometry T-Box, every point satisfying the
  margin condition is verified consistent by an independent symbolic reasoner. If the
  reasoner and the certificate ever disagree, Proposition 1 or its implementation is wrong.
- Rank-`r` κ approximation error vs. exact κ is below a recorded threshold.
- **Leakage test**: no evaluation path can read gold labels; held-out axioms never appear in
  any training-stage data structure.

**1.4 Harness validation (E02) — the highest-priority experiment in the project.**
Reproduce published numbers for LLaVA-1.5-7B, Qwen2.5-VL-7B, InternVL2.5-8B on POPE, GQA,
ScienceQA-IMG, MMMU using the public checkpoints. Compare against
`docs/GROUND_v2_revised_manuscript.docx` Appendix A.

> The v1 draft reported MMMU 15.6 for LLaVA-1.5 and 19.5 for LLaVA-NeXT. MMMU is largely
> four-option multiple choice, so chance is ~22–25. Sub-chance scores mean the answer parser
> or option shuffler is broken. **Find and fix that bug before running anything else.** Every
> downstream comparison inherits it.

If any reproduction is off by more than ~2 points, debug the harness, not the model. Log
every fix in `docs/HARNESS_CHANGELOG.md`. Do not proceed to Phase 2 until E02 is green —
running 400 experiments on a broken harness wastes weeks.

---

## Phase 2 — Execute the register

Loop until no `P0` task remains in state `TODO` or `RUNNING`:

1. Select the highest-priority `TODO` whose dependencies are `DONE`. Prefer tasks that
   unblock the most others.
2. Write or update its config under `configs/`. One YAML per registered run, hash-stable.
3. Enqueue with `python scripts/gpu_queue.py submit --config <path> --seeds 0,1,2,3,4`.
   The queue pins one job per free GPU across 5,6,7,8,9 and writes a manifest per run.
4. Mark the task `RUNNING` in `docs/EXPERIMENT_REGISTER.md`, with the run IDs. Commit.
5. **While GPUs are saturated, do CPU work** — never idle waiting. Good candidates: writing
   the next config, ontology construction and the disjointness audit (E01), analysis scripts,
   plotting code, tests, the human-eval interface, documentation.
6. As runs land: `python scripts/verify_results.py` then
   `python scripts/render_results.py` to regenerate `RESULTS.md` from the JSON. Never hand-edit.
7. Mark `DONE` with the run IDs and a one-line finding. Commit.

**Queue saturation is the throughput constraint.** Five GPUs, ~400 P0 runs. Keep all five
busy at all times. If a job crashes, the queue retries once with halved micro-batch; a second
failure escalates to you for diagnosis — do not silently drop a run and leave a hole in a table.

Budget economies that do **not** weaken any claim:
- Sweeps (E10, E12) at 3 seeds; headline tables (E03–E09) at 5. State the count in captions.
- All inference-time sweeps (`λ`, `β₀`, `r`, `m`, certificate margin) share **one** trained
  checkpoint. They need no retraining. This alone saves the majority of the sweep budget.
- Stage-1 geometry is trained once per ontology configuration and reused across backbones.

---

## Phase 3 — Analysis and write-up

Once a table's runs are complete:

1. `scripts/analyze.py` computes seed-level mean ± std **and**, separately, example-level
   paired bootstrap CIs (10,000 resamples). These measure different things; never present one
   as the other.
2. Apply **Holm–Bonferroni** across the 13 tested hypotheses. Report raw and adjusted `p`,
   plus Cohen's `d`. Claim significance only after correction.
3. Assert `Δ == mean(GROUND) − mean(baseline)` to two decimals. The v1 draft failed this on
   four of eight rows. `verify_results.py` enforces it — do not override the check.
4. Regenerate figures 4–10 from logs. Shaded 95% CI bands throughout.
5. Draft the corresponding Results subsection in the manuscript, describing only what the
   numbers show. Interpretation belongs in Discussion.

---

## Phase 4 — Optimization loop (the part that makes results *best*)

Enter this after the main table (E03–E05) has one complete pass. Compare GROUND against
every baseline on every metric and build a **deficit list**: metrics where GROUND does not
lead, or leads by less than one seed-level standard deviation.

For each deficit, iterate at most **3 rounds**, in this order:

**Round A — is it a bug?** Inspect predictions directly. Look for: answer-parsing failures,
prompt-template mismatch against the backbone's chat format, truncation, an OMP gate that
saturated closed (`g_t → 0` means the ontology is contributing nothing), a router collapsing
to a few concepts, CRD suppressing correct tokens because the token→concept map is wrong.
Most early deficits are bugs, not method limits. Fix, re-run, record.

**Round B — is it a hyperparameter?** Targeted sweep on the specific deficit metric:
`λ`, `β₀` and its schedule, top-`k`/top-`m`, `τ`, LoRA rank, learning rate, epochs, `d_E`/`d_H`,
loss weights, certificate margin. Use the shared checkpoint for inference-time parameters.

**Round C — is it the method?** Legitimate architectural changes, e.g. multi-hop axiom
expansion in the active set `A_t`; more than one proximal step; applying OMP at a subset of
layers rather than all; a better concept router (contrastive pretraining against Visual
Genome); improving ontology quality — usually the highest-leverage lever, since derived
disjointness precision directly bounds what the constraints can do; better vocabulary→concept
mapping for multi-token and relational phrases.

**Every change made in Phase 4 goes through the full protocol**: update `METHODOLOGY.md`
(R5), re-run affected baselines if the harness changed (R3), re-run all 5 seeds, and
re-verify. A change validated on one seed is not validated.

**Exit conditions.** Leave Phase 4 when *either*: (a) the deficit list is empty, or (b) three
rounds are exhausted on every remaining deficit. In case (b), write
`docs/DEFICIT_ANALYSIS.md` recording what was tried and the most likely explanation, and
reframe the manuscript's contribution around the axes where GROUND does lead. Do not keep
looping past three rounds, and do not resolve a deficit by changing how it is measured.

**Hard stop condition on the mechanism.** If GROUND does not beat its own
shuffled-ontology control (E07) by a clear margin, the gains are coming from added capacity,
not from ontological structure. Stop all optimization and return to the geometry — the
paper's central claim is not yet true, and tuning the full model cannot make it true.

---

## Phase 5 — Completion criteria

`/goal` is finished when **all** of the following hold. This is the definition of done;
"beats every baseline" is deliberately not on the list.

- [ ] Every `P0` experiment in the register is `DONE` with logged run IDs.
- [ ] `scripts/verify_results.py` exits 0: every manuscript number traces to a manifest,
      no manifest hash mismatch, all `Δ` values arithmetically consistent.
- [ ] No `TBD` remains in any table of the manuscript.
- [ ] `pytest tests/ -q` green on the final commit.
- [ ] `docs/METHODOLOGY.md` version matches the deployed code; Changelog complete.
- [ ] Figures 4–10 regenerated from final logs.
- [ ] Every seed-level std comes from ≥3 actual runs and is arithmetically possible
      (no `99.5 ± 1.0` on a bounded-at-100 metric, no negative-admitting counts).
- [ ] Results, Discussion, and Limitations written against real numbers, including losses.
- [ ] `docs/REPRODUCE.md` lets a stranger regenerate every table from a clean checkout.

---

## Session hygiene

- Work in `tmux`. Long jobs survive disconnection; interactive foreground jobs do not.
- Commit at every meaningful checkpoint. A session that dies with uncommitted work loses it.
- End every invocation by updating `docs/EXPERIMENT_REGISTER.md` and writing a short
  `## Session <date>` entry in `docs/WORKLOG.md`: what ran, what landed, what broke, what is
  next. The next invocation reads this first.
- If you are blocked on something only <AUTHOR> can decide (venue, budget, an ambiguous
  methodological call), write it under `## BLOCKED` in the worklog and continue with
  unblocked work rather than stalling or guessing.
