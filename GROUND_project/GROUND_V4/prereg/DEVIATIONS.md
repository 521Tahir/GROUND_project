# Deviations from the locked GROUND-V4 pre-registration files

The lock (`PREREGISTRATION_HASHES.json`, commit 3853204 / 3d4bd46) hashes the benchmark files, the annotation items, the analysis script and
the `oc_v4_*` / `v4_prompts` runner scripts. Every later change to a hashed file is listed here; all are harness bug fixes applied to every
method, made before the confirmatory analysis was run and before any GROUND-vs-baseline comparison on V4 TEST was computed
(details in `docs/HARNESS_CHANGELOG.md`).

| Date | File(s) | Change | Effect on outputs |
|---|---|---|---|
| 2026-10-14 | `GROUND_V4/evaluation/v4_confirmatory.py` | pre-registered ablations implemented (see V4_PROGRESS) | none (before any output) |
| 2026-10-17 | `scripts/vnext/oc_v4_translate_vllm.py` | context-length guard; truncated Qwen3 thinking not fed back | Qwen3 translators re-run (r3); Qwen2.5 unaffected |
| 2026-10-17 | `scripts/vnext/v4_prompts.py` (`definitions`) | renamed rule concepts linked to the displayed name | 406 rows per reasoning file and 485 per in-context B1/B1f PartialMix-H file re-generated; originals in `outputs/superseded_namelink_20261017/` |
| 2026-10-18 | `GROUND_V4/benchmarks_v4/annotation/items.json`, `index.html` | regenerated with the fixed `definitions` (same 900 items, same order, same formal gold; definitions text of 62 items changed) | panel re-run on the regenerated items; the superseded files are kept in `annotation/superseded_namelink_20261017/` |
| 2026-10-16 | `scripts/vnext/oc_v4_reason_vllm.py` | exploratory `corrected_cot` prompt option (new tag, outside the locked H1 glob) | adds one descriptive row |


Descriptive additions after the confirmatory run (no locked file changed): `GROUND_V4/evaluation/v4_bool_metrics.py` (2026-10-18) recomputes GROUND-V4's Bool-V4 TEST predictions at the confirmatory threshold and scores macro-recall, coverage and unjustified-NO with the locked `metrics3` (the locked script records only accuracy; the recomputed accuracy is asserted equal to the confirmatory value).

Hypotheses, metrics, splits, gold labels, competitor selection and the analysis script's statistics are unchanged.
