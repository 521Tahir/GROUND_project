# Setup — one-time, ~10 minutes

Run these on the server, in order.

## 1. Drop the scaffold into the project

```bash
cd /home/tahirahmad/GROUND_project
# copy the contents of this bundle in, preserving structure:
#   CLAUDE.md  SETUP.md  .claude/  docs/  scripts/
chmod +x scripts/*.sh scripts/*.py
```

Put the manuscript where the docs expect it:

```bash
cp ~/Downloads/GROUND_v2_revised_manuscript.docx docs/
```

## 2. Fix the Ceph path (do this before anything else)

`/ceph_data/tahir ahmad` contains a space, which breaks unquoted shell expansion, `torchrun`
argument parsing, and most Makefile rules. One symlink removes the whole class of bug:

```bash
ln -sfn "/ceph_data/tahir ahmad" /ceph_data/tahir_ahmad   # sudo if needed
ls -l /ceph_data/tahir_ahmad
source scripts/env.sh && echo "$GROUND_CEPH" && df -h "$GROUND_CEPH"
```

## 3. Confirm the GPUs

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
```

GPUs 5–9 should be RTX A6000 48 GB and idle. **0–4 belong to someone else** and are on the
deny list in `.claude/settings.json`.

## 4. Baseline the repo before Claude Code touches it

```bash
git add -A && git commit -m "checkpoint: pre-GROUND-v2-migration"
git checkout -b ground-v2
```

Worth doing properly — the migration rewrites three core loss/attention paths, and you want a
clean point to diff against.

## 5. Start the loop

```bash
tmux new -s ground
cd /home/tahirahmad/GROUND_project
source scripts/env.sh
bash scripts/goal_loop.sh 2>&1 | tee -a "$GROUND_LOGS/goal_loop.log"
```

Detach with `Ctrl-b d`, re-attach with `tmux attach -t ground`.

To run one iteration interactively instead:

```bash
claude --dangerously-skip-permissions
> /goal
```

## 6. Monitor

```bash
claude -p "/status"                          # project state
python scripts/gpu_queue.py status           # queue + GPU utilization
tail -f "$GROUND_LOGS/goal_loop.log"
watch -n 30 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv'
```

---

## About `--dangerously-skip-permissions`

This grants full tool access with no per-action prompt, which is what an unattended loop
needs. It is a real risk, not a formality: an agent with shell access can delete files,
saturate disks, or kill processes. `.claude/settings.json` mitigates the worst cases with a
deny list (`rm -rf` on system paths, `git reset --hard`, `git push --force`, GPU resets,
writes to results JSON), but a deny list is not a sandbox.

Given that, three things are worth the five minutes:

- Run as a **non-root user** without `sudo` in the loop's environment.
- Make sure the work is on a **branch** (step 4) and push to a remote regularly.
- Ensure `/ceph_data` has a **snapshot or backup** independent of this account.

If you would rather keep a hand on it, drop `--dangerously-skip-permissions` and use
`defaultMode: "acceptEdits"` from settings.json — file edits proceed automatically, shell
commands prompt. Slower, but you see every command.

---

## The first three things `/goal` will do

1. **Migrate the code to METHODOLOGY v2.0.0.** Three of these are correctness fixes, not
   refinements: the disjointness loss that underflows to zero (silently disabling the paper's
   central constraint), the dense N×N attention matrix (unimplementable at your vocabulary
   size), and the unbounded per-vocabulary CRD loop.

2. **Fix the evaluation harness.** The v1 draft reported MMMU 15.6 for LLaVA-1.5 — below
   chance on a 4-option benchmark. That is an answer-parsing bug, and every downstream number
   inherits it. E02 blocks all of Phase 2 for exactly this reason.

3. **Fill the queue.** Once E02 reproduces published numbers within ~2 points, all five GPUs
   stay saturated with the ~400 P0 runs in the register.

Expect the first two to take a day or two of wall clock. Resist the urge to skip ahead —
running 400 experiments on a broken harness costs weeks.
