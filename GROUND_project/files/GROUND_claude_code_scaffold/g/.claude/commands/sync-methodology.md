---
description: Reconcile docs/METHODOLOGY.md with what the code actually does.
allowed-tools: Bash, Read, Edit, Write, Glob, Grep
---
# /sync-methodology

Rule R5: the code and METHODOLOGY.md must describe the same system.

1. Read `docs/METHODOLOGY.md` in full.
2. Read the implementations: `ground/geometry/`, `ground/modules/`, `ground/train/`.
3. For each numbered equation in METHODOLOGY.md, locate its implementation and confirm they
   match. Check especially: the disjointness form (Eq. 4), the role-bump operator (Eq. 5),
   curvature handling (Eq. 6–7), the proximal step (Eq. 11), AGCA factorization (Eq. 13–15),
   CRD bucketing and the entropy-gated beta (Eq. 16–18), and the certificate margin (Eq. 19).
4. For every default in `configs/default.yaml`, confirm METHODOLOGY.md states the same value.
5. Report drift as a table: equation / doc says / code does / which is correct.
6. Fix the drift. When code and doc disagree, decide deliberately which is authoritative —
   usually the code if it was validated by experiment, usually the doc if the code diverged
   by accident — and state the decision in `docs/DECISIONS.md`.
7. Bump the METHODOLOGY.md version, add a Changelog entry, and commit both together.
