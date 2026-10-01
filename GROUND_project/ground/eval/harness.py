"""Evaluation harness — FROZEN under R3 after E02 sign-off.

Runs one (model, benchmark) evaluation, writes per-example predictions and a
metrics JSON + run manifest under $GROUND_RESULTS (append-only, rule R2).

  python -m ground.eval.harness --model qwen2_5_vl_7b --benchmark pope \
      --n 600 --seed 0 --exp E02

Scoring per record kind (ground/eval/answers.py):
  yesno       → accuracy + per-split F1 (POPE rand/pop/adv)
  mc          → parse_mc accuracy (+ parse-failure rate, reported)
  open_exact  → strict normalized EM (GQA official)
  open_vqa    → VQA soft accuracy (OK-VQA official)
  open_relaxed→ containment (MuSLR free-text only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import answers as A
from .datasets import load_benchmark

RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))


def git_state(root: Path):
    def sh(c):
        return subprocess.run(c, shell=True, capture_output=True, text=True,
                              cwd=root).stdout.strip()
    return {"sha": sh("git rev-parse HEAD"), "dirty":
            bool(sh("git status --porcelain -- ground scripts configs"))}


def score_records(records, preds):
    per, split_stats = [], defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0,
                                                "tn": 0})
    n_parse_fail = 0
    groups = defaultdict(list)
    for r, p in zip(records, preds):
        k = r["kind"]
        if k == "yesno":
            got = A.parse_yes_no(p)
            correct = float(got == r["gold"]) if got is not None else 0.0
            st = split_stats[r.get("split_tag", "all")]
            if got is True and r["gold"]:
                st["tp"] += 1
            elif got is True:
                st["fp"] += 1
            elif r["gold"]:
                st["fn"] += 1
            else:
                st["tn"] += 1
        elif k == "mc":
            got = A.parse_mc(p, r["options"])
            if got is None:
                n_parse_fail += 1
            correct = float(got == r["gold_idx"])
        elif k == "open_exact":
            correct = A.score_exact(p, r["gold"])
        elif k == "open_vqa":
            correct = A.score_vqa_soft(p, r["golds"])
        else:
            correct = A.score_open_relaxed(p, r["gold"])
        per.append(correct)
        if "group" in r:                       # 2026-09-25 additive (Table XVII)
            groups[r["group"]].append(correct)
    metrics = {"accuracy": sum(per) / max(len(per), 1), "n": len(per),
               "parse_fail_rate": n_parse_fail / max(len(per), 1)}
    for g, v in groups.items():
        metrics[f"accgrp_{g}"] = sum(v) / max(len(v), 1)
        metrics[f"n_{g}"] = len(v)
    for tag, st in split_stats.items():
        prec = st["tp"] / max(st["tp"] + st["fp"], 1)
        rec = st["tp"] / max(st["tp"] + st["fn"], 1)
        metrics[f"f1_{tag}"] = 2 * prec * rec / max(prec + rec, 1e-9)
        metrics[f"acc_{tag}"] = (st["tp"] + st["tn"]) / max(
            st["tp"] + st["tn"] + st["fp"] + st["fn"], 1)
    return metrics, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", default="E02")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit-check", type=int, default=0,
                    help="quick smoke: evaluate only this many examples")
    ap.add_argument("--method-name", default=None,
                    help="name used in run_id/manifest (defaults to --model; "
                         "required for ground:<ckpt> models)")
    args = ap.parse_args()
    os.environ["GROUND_EVAL_SEED"] = str(args.seed)

    t0 = time.time()
    records = load_benchmark(args.benchmark, args.n, args.seed)
    if args.limit_check:
        records = records[: args.limit_check]
    if args.model == "posthoc_verifier":
        from ..baselines.posthoc import PosthocVerifierQwen
        model = PosthocVerifierQwen(device=args.device)
        method = args.method_name or "posthoc_verifier"
    elif args.model == "vcd":
        from ..baselines.vcd import VCDQwen
        model = VCDQwen(device=args.device)
        method = args.method_name or "vcd"
    elif args.model == "opera":
        from ..baselines.opera import OperaQwen
        model = OperaQwen(device=args.device)
        method = args.method_name or "opera"
    elif args.model == "kg_rag":
        from ..baselines.kgrag import KgRagQwen
        _tb = os.environ.get("GROUND_BASELINE_TBOX")     # 2026-09-25: domain T-Box (Table XVII)
        model = KgRagQwen(device=args.device, **({"tbox_path": _tb} if _tb else {}))
        method = args.method_name or "kg_rag"
    elif args.model.startswith("mrmkg:"):
        from ..baselines.mrmkg import MrMkgQwen
        model = MrMkgQwen(args.model.split(":", 1)[1], device=args.device)
        method = args.method_name or "mrmkg"
    elif args.model == "vti":      # E38: VTI latent-space steering (port of shengliu66/VTI; DEV-built directions)
        from ..baselines.vti import VtiQwen
        model = VtiQwen(device=args.device)
        method = args.method_name or "vti"
    elif args.model == "aod":      # E38: Activation Steering Decoding (official AOD code, DEV-trained direction)
        from ..baselines.aod import AodQwen
        model = AodQwen(device=args.device)
        method = args.method_name or "aod"
    elif args.model == "spin":
        from ..baselines.spin import SpinQwen
        model = SpinQwen(device=args.device)
        method = args.method_name or "spin"
    elif args.model.startswith("ground:"):
        # trained GROUND checkpoint (LoRA + modules); scoring identical
        from ..models.ground_vlm import GroundEval
        model = GroundEval(args.model.split(":", 1)[1], device=args.device)
        method = args.method_name or "ground"
    else:
        from ..models.wrapper import VLM
        model = VLM(args.model, device=args.device)
        method = args.method_name or args.model

    run_id = (f"{args.exp}_{method}_{args.benchmark}"
              f"_n{len(records)}_s{args.seed}")
    out_dir = RESULTS / args.exp / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle = os.environ.get("GROUND_ROUTER_MODE") == "oracle" and \
        hasattr(model, "set_oracle_concepts")
    if oracle:
        from .extractor import PhraseMatcher
        matcher = PhraseMatcher(model.gm.tbox.concepts)
    preds = []
    with open(out_dir / "predictions.jsonl", "w") as f:
        for i, r in enumerate(records):
            try:
                if oracle:
                    gold_txt = str(r.get("gold",
                                   r.get("options", [""])[r.get("gold_idx", 0)]
                                   if r.get("options") else ""))
                    cids = [c for _, _, c in
                            matcher.find(gold_txt.lower().split())]
                    model.set_oracle_concepts(cids)
                if hasattr(model, "set_image_key"):            # E37 oracle-ABox diagnostics
                    model.set_image_key(r.get("image_source") or r["id"])
                p = model.generate(r["image"], r["prompt"],
                                   max_new_tokens=args.max_new_tokens)
            except Exception as e:
                p = ""
                n_gen_fail = getattr(main, "_n_gen_fail", 0) + 1
                main._n_gen_fail = n_gen_fail
                if n_gen_fail <= 3:        # 2026-10-01: surface the cause (was swallowed silently)
                    import traceback
                    print(f"[harness] generation failure #{n_gen_fail} on {r.get('id')}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                    if n_gen_fail == 1:
                        traceback.print_exc()
                if n_gen_fail <= 3:
                    import traceback
                    print(f"[generation FAILED, example {i}] "
                          f"{traceback.format_exc()[-500:]}", flush=True)
                if n_gen_fail == 50:
                    raise SystemExit(
                        "50 generation failures — refusing to score a run "
                        "of empty predictions (R6)")
            preds.append(p)
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"],
                                "prediction": p,
                                "gold": r.get("gold", r.get("gold_idx",
                                              r.get("golds")))},
                               default=str, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(records)} ({time.time()-t0:.0f}s)",
                      flush=True)

    metrics, per = score_records(records, preds)
    manifest = {
        "run_id": run_id, "exp": args.exp, "model": method,
        "model_source": args.model,
        "benchmark": args.benchmark, "n": len(records), "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "git": git_state(Path(__file__).resolve().parents[2]),
        "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "ground_env": {k_: v_ for k_, v_ in os.environ.items() if k_.startswith("GROUND_")},
        "wall_s": time.time() - t0,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
    }
    blob = json.dumps({"manifest": manifest, "metrics": metrics}, indent=1)
    (out_dir / "metrics.json").write_text(blob)
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=1))
    digest = hashlib.sha256(blob.encode()).hexdigest()[:16]
    (out_dir / "metrics.sha").write_text(digest)
    print(json.dumps(metrics, indent=1))
    print(f"→ {out_dir}")


if __name__ == "__main__":
    main()
