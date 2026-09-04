---
description: Report GROUND project state without changing anything.
allowed-tools: Bash, Read, Glob, Grep
---
# /status

Read-only. Change nothing.

1. `source scripts/env.sh`
2. `git log --oneline -10` and `git status --short`
3. `python scripts/gpu_queue.py status` — running / queued / failed jobs
4. `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv` (GPUs 5–9 only)
5. Parse `docs/EXPERIMENT_REGISTER.md`: count TODO / RUNNING / DONE / BLOCKED by priority
6. `python scripts/verify_results.py --dry-run`
7. Tail `docs/WORKLOG.md`

Report compactly:
- P0 completion (n/N), P1, P2
- What is on each of the 5 GPUs right now, and est. time remaining
- Failed runs needing attention
- Any verify_results violation
- The single highest-value next action
