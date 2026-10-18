# GROUND-V4 — summary for the authors

Date: 2026-10-18. Paper: `paper_v4/main.pdf` (build: `bash paper_v4/build.sh --strict`). Every number in this file and in the paper is
generated from `GROUND_V4/results/*.json`; the numeric part below is copied verbatim from `GROUND_V4/results/summary_numbers.md`, which
`GROUND_V4/evaluation/v4_summary.py` writes. Regenerate it rather than editing it.

## What was done
- Six benchmarks (PartialMix-H, PartialMix-W, PartialMix-LVIS, Bool-V4, Count-V4, Attr-V4), the credal-supervaluation system with certified
  and credal tiers, CEGTR, and every pre-registered baseline family: in-context Qwen2.5-VL-7B / Qwen3-VL-8B / Qwen2.5-VL-32B, reasoning-only
  Qwen3-32B (thinking) / R1-Distill-32B / Qwen2.5-32B on original, corrected and oracle evidence with self-consistency, B2 / B2-CoT /
  Logic-LM-style / ViperGPT-style translators, WMC, noisy-OR, top-k, conformal selective prediction, a trained three-way head and
  confidence abstention.
- Hypotheses H1–H5 pre-registered and hash-locked before any test output; `v4_confirmatory.py` run exactly once (stdout and sha256 in
  `GROUND_V4/results/stdout/`). Every post-lock change is in `GROUND_V4/prereg/DEVIATIONS.md`; harness fixes, all applied to every method,
  are in `docs/HARNESS_CHANGELOG.md`.
- VLM-panel validation (three model families, 900 items), renaming study (T9), ontology-change study (T6), exclusive-GPU cost study (T7).

## Headline (honest reading)
- **Supported:** H1 (GROUND-V4 beats the strongest reasoning-only competitor chosen on CAL-CONF on PartialMix-H), H2 (certified answers'
  error is far below the conformal bound), H3 (CEGTR produces more exactly correct formulas than B2-CoT, for both 32B translators).
- **Not supported:** H4. Residual openness ρ̂ estimated from LVIS does *not* beat the three-valued reading ρ = 1 on PartialMix-W; the
  difference goes the other way. ρ̂, ρ = 1, WMC and noisy-OR are all within about a point of each other in macro-recall there.
- **Losses to state:** noisy-OR beats GROUND-V4 on Bool-V4 accuracy; GROUND-V4 is slower per image than the cached in-context baseline on
  every workload; CEGTR is not equivalent to the exact compiler within one point (TOST); against the VLM-panel majority, GROUND-V4 is below
  several in-context rows on Bool-V4 (the panel's own agreement with the formal semantics is moderate, so this column is noisy).
- Oracle-evidence reasoning rows score below the self-consistent rows mainly because greedy oracle generations exhaust the pre-registered
  6,144-token budget and are unparsed. This follows the locked protocol and is reported, not changed.
- The paper therefore argues from guarantees (certificates, exact semantics, incremental recompilation under ontology change) and accuracy
  on the open-world benchmarks. It does not argue from cost.

## What only you can do (BLOCKED)
1. **Human study:** the annotation package (`GROUND_V4/benchmarks_v4/annotation/`, 900 items, interface `index.html`) is ready. Collect at
   least three raters, then score with `v4_posthoc.py` (T8) by adding the human file next to the panel files.
2. **Registry:** upload `preregistration_v4.pdf` (repo root; source in `GROUND_V4/prereg/build/`) (or PREREGISTRATION.md at its locked commit) to OSF/AsPredicted, and
   put the URL into PREREGISTRATION.md and the paper. Note that the registry timestamp will postdate the lock commit; the git hash lock is the
   verifiable evidence.
3. Venue decision and author list (the paper is anonymous ACL format).

## Known gaps (stated in the paper's limitations)
- A0 (leaf disjointness) is assumed and has not been audited empirically on COCO/LVIS.
- The translators use no constrained-decoding grammar; parse failures are reported separately.
- One exploratory row (Qwen2.5-32B corrected-CoT) was added after the lock because the pre-registered prompt produced one-line answers for
  that model. It is outside the H1 competitor set.

## Numbers (generated)
See `GROUND_V4/results/summary_numbers.md` (written by `v4_summary.py`; contains H1–H5, per-benchmark best competitor with CIs,
PartialMix-W macro-recall table, cost table).
