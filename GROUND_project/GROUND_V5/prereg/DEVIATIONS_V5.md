# Deviations from the locked GROUND V5 pre-registration

Every change to a file hashed in `PREREGISTRATION_HASHES_V5.json` after the lock is listed here with its reason and effect. Harness bugs are
fixed for every method and also logged in `docs/HARNESS_CHANGELOG.md`.

| Date | File(s) | Change | Effect on outputs |
|---|---|---|---|
| 2026-10-20 03:59Z | `scripts/vnext/oc_v3_partial.py` (hashed) | the pre-lock edit that added `OC_PM_SET` left a trailing comment that swallowed the definitions of `D`, `V32` and `t0`; the job failed at import before any output (`NameError: V32`). Restored the three definitions; prompts, scoring and outputs unchanged. Worktree commit 7217ddc0e55a7401debb36be506a23472ecfcab2. | none (no output existed); job resubmitted as V5J4pm_r3 (r2 was submitted before the fix had applied and fails the same way) |
