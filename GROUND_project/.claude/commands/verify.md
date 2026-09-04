---
description: Full integrity audit of every reported number.
allowed-tools: Bash, Read, Glob, Grep
---
# /verify

Audit the results pipeline end to end. Report findings; fix only clear defects.

1. `python scripts/verify_results.py --strict`
2. Every number in `RESULTS.md` and the manuscript traces to a `run_manifest.json`.
3. No results JSON has been modified since it was written (compare content hashes).
4. All `Δ` values equal the difference of their reported means to 2 dp.
5. All reported std values are arithmetically possible for the metric's range and come
   from ≥3 runs. Flag anything like `99.5 ± 1.0` on a 0–100 bounded metric, or a std that
   admits negative values on a non-negative metric.
6. Seed counts stated in captions match the manifests.
7. Every method in every table used the same harness version — cross-check against
   `docs/HARNESS_CHANGELOG.md`. A baseline evaluated under an older harness than GROUND
   is an invalid comparison; flag it and re-run the baseline.
8. `git diff` on `ground/eval/` since the last audit — any change here needs a
   HARNESS_CHANGELOG entry and a re-run of all affected methods (rule R3).
9. `pytest tests/ -q`

Output a pass/fail table. Any failure blocks submission.
