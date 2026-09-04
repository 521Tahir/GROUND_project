#!/usr/bin/env python3
"""Train→eval orchestrator: waits for the 5 stage-2 training runs, verifies
their checkpoints, then submits the evaluation wave to the GPU queue.

  python scripts/auto_pipeline.py submit-training   # queue the 5 train jobs
  python scripts/auto_pipeline.py watch             # block until trained,
                                                    # then submit eval wave
Eval wave 1 (harness benchmarks, E03/E04):
  methods : ground (5 seeds) + qwen2_5_vl_7b backbone (5 seeds)
  benches : pope gqa scienceqa mmmu aokvqa okvqa
Caption suites (CHAIR/AMBER/MMHal) and remaining baselines are wave 2.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    import setproctitle
    setproctitle.setproctitle("Tahir_Code")
except Exception:
    pass

ROOT = Path(os.environ.get("GROUND_ROOT", "/home/tahirahmad/GROUND_project"))
QUEUE = Path(os.environ.get("GROUND_QUEUE",
                            "/ceph_data/tahirahmad/GROUND_v2/queue"))
CKPT = Path(os.environ.get("GROUND_CKPT",
                           "/ceph_data/tahirahmad/GROUND_v2/checkpoints"))
SEEDS = [0, 1, 2, 3, 4]
EVAL_BENCHES = ["pope", "gqa", "scienceqa", "mmmu", "aokvqa", "okvqa"]


def sh(cmd: str):
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True,
                       text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr.strip(), file=sys.stderr)
    return r.returncode


def submit_training():
    for s in SEEDS:
        cfg = ROOT / f"configs/e03_ground_train_s{s}.yaml"
        cmd_line = [ln.split("cmd: ", 1)[1] for ln in
                    cfg.read_text().splitlines() if ln.startswith("cmd: ")][0]
        sh(f"python scripts/gpu_queue.py submit --config {cfg} "
           f"--seeds {s} --exp E03T --cmd \"{cmd_line}\"")


def training_done():
    done = {p.stem for p in (QUEUE / "done").glob("E03T_*.json")}
    failed = {p.stem for p in (QUEUE / "failed").glob("E03T_*.json")}
    return done, failed


def checkpoint_ok(seed: int) -> bool:
    d = CKPT / f"ground_qwen_s{seed}"
    if not ((d / "ground_modules.pt").exists() and (d / "lora").exists()):
        return False
    try:
        import torch
        blob = torch.load(d / "ground_modules.pt", map_location="cpu")
        steps = blob.get("optimizer_steps", 0)
        gate = blob.get("gate_running_mean", 0.0)
        ok = steps > 100 and 0.01 < gate < 0.99
        if not ok:
            print(f"s{seed}: checkpoint REJECTED "
                  f"(optimizer_steps={steps}, gate={gate})", flush=True)
        return ok
    except Exception as e:
        print(f"s{seed}: checkpoint unreadable: {e}", flush=True)
        return False


def submit_eval_wave():
    n = 0
    for s in SEEDS:
        for b in EVAL_BENCHES:
            for method, model in (
                    ("ground", f"ground:{CKPT}/ground_qwen_s{s}"),
                    ("qwen2_5_vl_7b", "qwen2_5_vl_7b")):
                cfg = ROOT / f"configs/eval_{method}_{b}_s{s}.yaml"
                cmd = (f"python -m ground.eval.harness --model '{model}' "
                       f"--method-name {method} --benchmark {b} --n 1000 "
                       f"--seed {s} --exp "
                       f"{'E03' if b == 'pope' else 'E04'}")
                cfg.write_text(f"exp: eval_wave1\nmethod: {method}\n"
                               f"benchmark: {b}\nseed: {s}\ncmd: {cmd}\n")
                sh(f"python scripts/gpu_queue.py submit --config {cfg} "
                   f"--seeds {s} --exp EV1 --cmd \"{cmd}\"")
                n += 1
        # caption pass (CHAIR + OCR/OVC ride the same generations)
        for method, model in (
                ("ground", f"ground:{CKPT}/ground_qwen_s{s}"),
                ("qwen2_5_vl_7b", "qwen2_5_vl_7b")):
            cfg = ROOT / f"configs/eval_{method}_captions_s{s}.yaml"
            cmd = (f"python -m ground.eval.captions --model '{model}' "
                   f"--method-name {method} --n 500 --seed {s} --exp E03")
            cfg.write_text(f"exp: eval_wave1\nmethod: {method}\n"
                           f"benchmark: captions\nseed: {s}\ncmd: {cmd}\n")
            sh(f"python scripts/gpu_queue.py submit --config {cfg} "
               f"--seeds {s} --exp EV1 --cmd \"{cmd}\"")
            n += 1
    print(f"eval wave submitted: {n} jobs")


def watch(poll: int = 60):
    print(f"[auto_pipeline] waiting for {len(SEEDS)} training runs ...",
          flush=True)
    while True:
        done, failed = training_done()
        if failed:
            print(f"TRAINING FAILED: {sorted(failed)} — eval wave NOT "
                  f"submitted; diagnose first", flush=True)
            sys.exit(1)
        if len(done) >= len(SEEDS):
            break
        time.sleep(poll)
    bad = [s for s in SEEDS if not checkpoint_ok(s)]
    if bad:
        print(f"CHECKPOINTS MISSING for seeds {bad} — eval wave NOT "
              f"submitted", flush=True)
        sys.exit(1)
    print("ALL TRAINING DONE + checkpoints verified → submitting eval wave",
          flush=True)
    submit_eval_wave()
    print("AUTO_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("submit-training", "watch"):
        sys.exit(__doc__)
    if sys.argv[1] == "submit-training":
        submit_training()
    else:
        watch()
