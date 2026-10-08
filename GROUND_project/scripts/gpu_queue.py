#!/usr/bin/env python3
"""
File-backed GPU job queue for the GROUND project.

Model: one job per GPU, five in flight, across physical devices 5,6,7,8,9.
Our workload is many independent runs (methods x seeds x benchmarks), which is
embarrassingly parallel -- five independent jobs beat five-way DDP on one job,
because DDP pays all-reduce cost for no throughput gain here.

Every launch writes a run_manifest.json. Untracked jobs cannot be resumed or
verified, so nothing should ever be launched with a bare `python train.py &`.

    python scripts/gpu_queue.py submit --config configs/e03_pope.yaml --seeds 0,1,2,3,4
    python scripts/gpu_queue.py run --daemon
    python scripts/gpu_queue.py status
    python scripts/gpu_queue.py retry --failed
"""
import argparse, hashlib, json, os, shlex, signal, subprocess, sys, time
try:
    import setproctitle as _spt
    _spt.setproctitle("Tahir_Code")
except Exception:
    pass
from datetime import datetime, timezone
from pathlib import Path

GPUS = [int(g) for g in os.environ.get("GROUND_GPUS", "5,6,7,8,9").split(",")]
QUEUE = Path(os.environ.get("GROUND_QUEUE", "/ceph_data/tahirahmad/GROUND_v2/queue"))
LOGS = Path(os.environ.get("GROUND_LOGS", "/ceph_data/tahirahmad/GROUND_v2/logs"))
RESULTS = Path(os.environ.get("GROUND_RESULTS", "/ceph_data/tahirahmad/GROUND_v2/results"))
ROOT = Path(os.environ.get("GROUND_ROOT", "."))
for d in ("pending", "running", "done", "failed"):
    (QUEUE / d).mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw).stdout.strip()


def git_state():
    return {
        "sha": sh("git rev-parse HEAD", cwd=ROOT) or "unknown",
        "branch": sh("git rev-parse --abbrev-ref HEAD", cwd=ROOT) or "unknown",
        "dirty": bool(sh("git status --porcelain", cwd=ROOT)),
    }


def cfg_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:10]


def gpu_used_all():
    """One nvidia-smi call → {gpu: MiB used}. Called once per fill cycle;
    per-pair calls stalled the daemon for minutes at 250+ pending."""
    out = sh(f"nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits")
    used = {}
    for line in out.splitlines():
        try:
            idx, mb = [x.strip() for x in line.split(",")]
            used[int(idx)] = int(mb)
        except ValueError:
            continue
    return used


def gpu_used_mb(gpu):
    return gpu_used_all().get(gpu, 10**9)


def is_training(job):
    return "stage2_mllm" in (job.get("cmd") or "")


def gpu_free(gpu, mem_threshold_mb=16000):
    """A GPU is usable if enough memory is free for one of our jobs (~30 GB
    peak). The old 2 GB threshold let a 4 GB squatter idle a whole card;
    16 GB used still leaves 33 GB free on a 48 GB A6000."""
    return gpu_used_mb(gpu) < mem_threshold_mb


def is_heavy_eval(job):
    """VCD runs two full KV streams (~30 GB peak on long-form) — it OOMs
    when co-located. E11 cost profiling refuses contended cards by
    design, so it needs exclusivity too."""
    cmd = job.get("cmd") or ""
    return ("--model vcd" in cmd or "--model opera" in cmd
            or "--model spin" in cmd    # eager attn: OOMs co-located
            or "--model aod" in cmd     # 2026-10-01: dual-stream (batch-2) contrastive decoding, OOMs co-located
            or "profile_cost" in cmd)


def gpu_fits(used_mb, job, slots):
    """Co-location policy: an eval (~16-22 GB peak) may share a card with
    one other eval (2 max); a stage-2 training (~40 GB peak) and a heavy
    eval (~30 GB peak) require the card to themselves — in BOTH
    directions: nothing may join a card whose slot holds a training or
    heavy eval (a light eval joining OPERA's card OOMed it mid-run)."""
    n_here = len(slots)
    if any(is_training(j) or is_heavy_eval(j) for _, j in slots):
        return False
    # (the mid-load-orphan hazard is gone since submit/run dedup fixes;
    # small foreign tenants ~10 GB must not deadlock heavy placement)
    # 2026-09-16: a foreign tenant (psora E52) holds a steady ~11.3 GB on
    # every card; stage-2 trainings peak 28-37 GB and heavy evals ~30 GB, so
    # a ≤14 GB tenant still leaves ≥34 GB. The old 8000/12000 caps deadlocked
    # all training placement for as long as the tenant ran.
    if is_training(job):
        return n_here == 0 and used_mb < 14000
    if is_heavy_eval(job):
        return n_here == 0 and used_mb < 14000
    # 2026-10-07 (revision run): foreign tenants grow mid-run and 7B evals peak ~20 GB; a light job joins a card only if
    # the card has < 16 GB in use at launch (one light job + ~16 GB tenant at most)
    # 2026-10-08: the user's own ~21 GB Ont-code jobs sit on GPUs 5-9; one light eval (~18 GB) beside them fits (39 GB),
    # a second does not — the used_mb check at launch enforces exactly one of ours per occupied card.
    return n_here < 2 and used_mb < 24000


EVAL_EST_MB, TRAIN_EST_MB = 18000, 42000


def submit(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    ch = cfg_hash(args.config)
    exp = args.exp or Path(args.config).stem
    for seed in seeds:
        run_id = f"{exp}_{ch}_s{seed}"
        job = {
            "run_id": run_id, "exp_id": exp, "config": str(Path(args.config).resolve()),
            "config_hash": ch, "seed": seed, "cmd": args.cmd,
            "submitted_at": now(), "attempts": 0, "micro_batch": args.micro_batch,
            "priority": args.priority,
        }
        p = QUEUE / "pending" / f"{run_id}.json"
        if p.exists() or (QUEUE / "done" / f"{run_id}.json").exists() \
                or (QUEUE / "running" / f"{run_id}.json").exists():
            # running/ included: a 15-min resubmitter once stacked NINE
            # live processes of one run_id because only pending/done were
            # checked
            print(f"skip (exists): {run_id}")
            continue
        p.write_text(json.dumps(job, indent=2))
        print(f"queued: {run_id}")


def launch(job, gpu):
    run_id = job["run_id"]
    log = LOGS / f"{run_id}.log"
    rdir = RESULTS / job["exp_id"] / run_id
    rdir.mkdir(parents=True, exist_ok=True)

    manifest = {
        **job, "gpu": gpu, "started_at": now(), "git": git_state(),
        "hostname": sh("hostname"), "python": sys.version.split()[0],
        "results_dir": str(rdir), "log": str(log),
        "packages": sh("pip freeze | grep -Ei '^(torch|transformers|peft|geoopt|accelerate|numpy)=='"),
    }
    (rdir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    cmd = (job["cmd"] or
           f"python -m ground.train.run --config {shlex.quote(job['config'])} "
           f"--seed {job['seed']} --run-id {run_id} --out {shlex.quote(str(rdir))} "
           f"--micro-batch {job['micro_batch']}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), GROUND_RUN_ID=run_id)
    print(f"[gpu {gpu}] launch {run_id}")
    with open(log, "a") as lf:
        lf.write(f"\n===== {run_id} on GPU {gpu} @ {now()} =====\n{cmd}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT,
                                env=env, cwd=ROOT, preexec_fn=os.setsid)
    (QUEUE / "pending" / f"{run_id}.json").unlink(missing_ok=True)
    (QUEUE / "running" / f"{run_id}.json").write_text(json.dumps({**manifest, "pid": proc.pid}, indent=2))
    job["_launched_at"] = time.time()
    return proc


class _Adopted:
    """A job launched by a previous daemon instance (running/*.json has its pid).
    Not our child, so there is no exit code: poll() returns None while the pid
    is alive, then 0 if the run wrote metrics.json after it started, else 1.
    2026-10-02: lets the daemon restart without orphaning the queue bookkeeping."""
    def __init__(self, rec):
        self.pid, self.rec = int(rec["pid"]), rec
    def poll(self):
        if os.path.exists(f"/proc/{self.pid}"):
            try:
                with open(f"/proc/{self.pid}/status") as f:
                    if "zombie" not in f.read().lower():
                        return None
            except OSError:
                pass
        # exit code is unknown for a non-child: judge by the job log tail
        # (the harness prints a Traceback on failure; the daemon's own
        # results_dir only holds the launch manifest, so it is no signal)
        tail = sh(f"tail -60 {shlex.quote(str(LOGS / (self.rec['run_id'] + '.log')))}")
        bad = ("Traceback" in tail) or ("KeyboardInterrupt" in tail) or ("out of memory" in tail.lower()) or ("CUDA out of memory" in tail)
        return 1 if bad else 0


def run(args):
    active = {}   # gpu -> list of (proc, job); up to 2 evals or 1 training
    for pf in sorted((QUEUE / "running").glob("*.json")):     # re-adopt survivors of a restart
        try:
            rec = json.loads(pf.read_text())
            if "pid" in rec and os.path.exists(f"/proc/{rec['pid']}"):
                active.setdefault(int(rec["gpu"]), []).append((_Adopted(rec), rec))
                print(f"[gpu {rec['gpu']}] adopted {rec['run_id']} (pid {rec['pid']})")
            else:
                print(f"[gpu {rec.get('gpu')}] stale running entry {rec.get('run_id')} -> finishing by artefacts")
                _finish(rec.get("gpu"), rec, _Adopted(dict(rec, pid=0)).poll() if "pid" in rec else 1)
        except Exception as e:
            print(f"adopt failed for {pf.name}: {e!r}")
    try:
        while True:
            # reap
            for gpu, slots in list(active.items()):
                for slot in list(slots):
                    proc, job = slot
                    rc = proc.poll()
                    if rc is None:
                        continue
                    slots.remove(slot)
                    _finish(gpu, job, rc)
                if not slots:
                    del active[gpu]

            # fill — one memory snapshot per cycle; placements this cycle
            # are accounted against it so a second job never launches into
            # memory the first is about to claim
            def _prio(pf):
                # a file being rewritten by a submitter can be empty for a
                # moment — never let that kill the daemon (it did)
                try:
                    return (json.loads(pf.read_text()).get("priority", "P1"),
                            pf.stat().st_mtime)
                except (json.JSONDecodeError, OSError):
                    return ("P9", 9e18)
            pending = sorted((QUEUE / "pending").glob("*.json"), key=_prio)
            snap = gpu_used_all() if pending else {}
            # 2026-10-02: a job that launched <180 s ago is still loading its
            # model and reads only a few GB; reserve its steady-state estimate
            # so the next pass does not stack a second eval on the same card
            # (ETg1s1 + ETp1s1 on gpu 7 next to the 17.8 GB tenant).
            for gpu_, slots_ in active.items():
                for _, j_ in slots_:
                    if time.time() - j_.get("_launched_at", 0) < 180:
                        snap[gpu_] = snap.get(gpu_, 0) + (TRAIN_EST_MB if is_training(j_) else EVAL_EST_MB)
            # 2026-10-02: a foreign tenant whose processes restart every ~hour
            # can read as 0 GB for one poll; placing TWO evals on that card in
            # the same pass then OOMs both when the tenant returns (ETg1s0,
            # ETp1s0, ETg2s0, ETp2s0 on gpu 5). At most one launch per card
            # per pass; the next pass re-reads real usage.
            launched_this_pass = set()
            for pf in list(pending):
                if not pf.exists():
                    continue
                try:
                    job = json.loads(pf.read_text())
                except (json.JSONDecodeError, OSError):
                    continue
                placed = False
                for gpu in GPUS:
                    slots = active.setdefault(gpu, [])
                    if gpu in launched_this_pass:
                        continue
                    if gpu_fits(snap.get(gpu, 10**9), job, slots):
                        slots.append((launch(job, gpu), job)); launched_this_pass.add(gpu)
                        snap[gpu] = snap.get(gpu, 0) + (
                            TRAIN_EST_MB if is_training(job) else EVAL_EST_MB)
                        placed = True
                        break
                if not placed and (is_training(job) or is_heavy_eval(job)):
                    # needs an empty card; keep scanning so lighter,
                    # lower-priority jobs can backfill half-used cards
                    continue
                if not placed:
                    break       # no card fits a normal eval → saturated

            if not args.daemon and not any(active.values()) \
                    and not list((QUEUE / "pending").glob("*.json")):
                print("queue drained"); break
            time.sleep(args.poll)
    except KeyboardInterrupt:
        print("\ninterrupt: leaving running jobs alive; re-attach with `run --daemon`")


def _finish(gpu, job, rc):
    rid = job["run_id"]
    (QUEUE / "running" / f"{rid}.json").unlink(missing_ok=True)
    if rc == 0:
        (QUEUE / "done" / f"{rid}.json").write_text(json.dumps({**job, "finished_at": now()}, indent=2))
        print(f"[gpu {gpu}] DONE {rid}")
    else:
        tail = sh(f"tail -40 {shlex.quote(str(LOGS / (rid + '.log')))}")
        oom = "out of memory" in tail.lower() or "CUDA out of memory" in tail
        job["attempts"] += 1
        if oom and job["attempts"] < 2:
            job["micro_batch"] = max(1, int(job["micro_batch"]) // 2)
            print(f"[gpu {gpu}] OOM {rid} -> retry at micro_batch={job['micro_batch']}")
            (QUEUE / "pending" / f"{rid}.json").write_text(json.dumps(job, indent=2))
        else:
            job["failed_at"] = now(); job["exit_code"] = rc; job["tail"] = tail
            (QUEUE / "failed" / f"{rid}.json").write_text(json.dumps(job, indent=2))
            print(f"[gpu {gpu}] FAILED {rid} rc={rc} -- needs diagnosis, "
                  f"do not silently drop it or the table will have a hole")


def status(args):
    counts = {d: len(list((QUEUE / d).glob("*.json"))) for d in ("pending", "running", "done", "failed")}
    print(f"queue: {counts}")
    print("\nGPU state (ours only):")
    out = sh("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu "
             "--format=csv,noheader,nounits")
    for line in out.splitlines():
        idx, used, tot, util = [x.strip() for x in line.split(",")]
        if int(idx) in GPUS:
            print(f"  GPU {idx}: {used}/{tot} MiB  util {util}%")
    running = list((QUEUE / "running").glob("*.json"))
    if running:
        print("\nrunning:")
        for p in running:
            j = json.loads(p.read_text())
            el = (datetime.now(timezone.utc) - datetime.fromisoformat(j["started_at"])).total_seconds() / 3600
            print(f"  {j['run_id']}  gpu={j['gpu']}  {el:.1f} h")
    failed = list((QUEUE / "failed").glob("*.json"))
    if failed:
        print(f"\nFAILED ({len(failed)}) -- diagnose these; each one is a hole in a results table:")
        for p in failed:
            j = json.loads(p.read_text())
            print(f"  {j['run_id']}  rc={j.get('exit_code')}")


def retry(args):
    for p in (QUEUE / "failed").glob("*.json"):
        j = json.loads(p.read_text()); j["attempts"] = 0
        (QUEUE / "pending" / p.name).write_text(json.dumps(j, indent=2))
        p.unlink()
        print(f"requeued {j['run_id']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="c", required=True)
    s = sub.add_parser("submit"); s.add_argument("--config", required=True)
    s.add_argument("--seeds", default="0,1,2,3,4"); s.add_argument("--exp", default=None)
    s.add_argument("--cmd", default=None); s.add_argument("--micro-batch", type=int, default=4)
    s.add_argument("--priority", default="P0"); s.set_defaults(f=submit)
    r = sub.add_parser("run"); r.add_argument("--daemon", action="store_true")
    r.add_argument("--poll", type=int, default=30); r.set_defaults(f=run)
    sub.add_parser("status").set_defaults(f=status)
    q = sub.add_parser("retry"); q.add_argument("--failed", action="store_true"); q.set_defaults(f=retry)
    a = ap.parse_args(); a.f(a)
