"""AMBER (Wang et al., 2023) — attribute/relation/existence hallucination.

Generation is ours; SCORING IS THE OFFICIAL inference.py, called verbatim via
subprocess (spaCy en_core_web_lg similarity 0.8, NLTK noun extraction) — no
re-implementation, so no protocol drift (R3).

  python -m ground.eval.amber --model qwen2_5_vl_7b --task g --n 200 \
      --seed 0 --exp E03

task g  = generative  ("Describe this image.")   → CHAIR/Cover/Hal/Cog
task d  = discriminative (yes/no)                → Accuracy/Precision/Recall/F1
Discriminative raw outputs are normalized to the exact 'Yes'/'No' strings the
official scorer string-matches on (parse_yes_no; unparseable → '' = wrong).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import answers as A

DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))
RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))
REPO = DATA / "amber" / "repo"
IMAGES = DATA / "amber" / "images"

QUERY_FILE = {"g": "query_generative.json", "d": "query_discriminative.json"}
MAX_NEW = {"g": 512, "d": 16}


def load_amber(task: str, n: int | None, seed: int):
    qs = json.loads((REPO / "data" / "query" / QUERY_FILE[task]).read_text())
    if n and n < len(qs):
        rng = random.Random(seed)
        qs = sorted(rng.sample(qs, n), key=lambda q: q["id"])
    out = []
    for q in qs:
        img = IMAGES / q["image"]
        if not img.exists():
            raise FileNotFoundError(f"AMBER image missing: {img}")
        out.append({"id": q["id"], "image": str(img), "prompt": q["query"]})
    return out


def _scorer_python() -> str:
    """The scorer needs spaCy; model envs (internvl/mPLUG) don't have it.
    Prefer the current interpreter when it can import spacy, else fall
    back to the main env. Scorer code itself is untouched (R3)."""
    import importlib.util
    if os.environ.get("GROUND_SCORER_PYTHON"):
        return os.environ["GROUND_SCORER_PYTHON"]
    if importlib.util.find_spec("spacy") is not None:
        return sys.executable
    return "/home/tahirahmad/miniconda3/bin/python"


def official_score(inference_json: Path, task: str) -> dict:
    """Run the AMBER-repo scorer unchanged; parse its printed metrics."""
    cmd = [_scorer_python(), "inference.py",
           "--inference_data", str(inference_json.resolve()),
           "--evaluation_type", task]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                       timeout=7200)
    if r.returncode != 0:
        raise RuntimeError(f"official scorer failed:\n{r.stdout}\n{r.stderr}")
    metrics = {}
    section = ""
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.endswith(":") and "\t" not in line:
            section = line[:-1].lower().replace(" ", "_")
            continue
        m = re.match(r"([A-Za-z1]+):\s+([\d.]+)", line)
        if m:
            key = m.group(1).lower()
            metrics[f"{section}_{key}" if section else key] = float(m.group(2))
    if not metrics:
        raise RuntimeError(f"no metrics parsed from scorer output:\n{r.stdout}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method-name", default=None)
    ap.add_argument("--task", choices=["g", "d"], required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", default="E03")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rescore", action="store_true",
                    help="score an existing amber_inference.json (e.g. "
                         "after a scorer-env failure); no generation")
    args = ap.parse_args()
    os.environ["GROUND_EVAL_SEED"] = str(args.seed)

    t0 = time.time()
    records = load_amber(args.task, args.n, args.seed)
    if args.rescore:
        method = args.method_name or (
            args.model if not args.model.startswith("ground:") else "ground")
        bench = f"amber_{args.task}"
        run_id = f"{args.exp}_{method}_{bench}_n{len(records)}_s{args.seed}"
        out_dir = RESULTS / args.exp / run_id
        inf_path = out_dir / "amber_inference.json"
        if not inf_path.exists():
            raise SystemExit(f"--rescore: {inf_path} not found")
        _finalize(args, method, bench, run_id, out_dir, inf_path,
                  len(records), t0)
        return
    if args.model == "posthoc_verifier":
        from ..baselines.posthoc import PosthocVerifierQwen
        model = PosthocVerifierQwen(device=args.device)
    elif args.model == "vcd":
        from ..baselines.vcd import VCDQwen
        model = VCDQwen(device=args.device)
    elif args.model == "opera":
        from ..baselines.opera import OperaQwen
        model = OperaQwen(device=args.device)
    elif args.model == "kg_rag":
        from ..baselines.kgrag import KgRagQwen
        model = KgRagQwen(device=args.device)
    elif args.model.startswith("mrmkg:"):
        from ..baselines.mrmkg import MrMkgQwen
        model = MrMkgQwen(args.model.split(":", 1)[1], device=args.device)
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
    elif args.model.startswith("ground:"):
        from ..models.ground_vlm import GroundEval
        model = GroundEval(args.model.split(":", 1)[1], device=args.device)
    else:
        from ..models.wrapper import VLM
        model = VLM(args.model, device=args.device)

    bench = f"amber_{args.task}"
    method = args.method_name or (args.model if not args.model.startswith("ground:") else "ground")
    run_id = f"{args.exp}_{method}_{bench}_n{len(records)}_s{args.seed}"
    out_dir = RESULTS / args.exp / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    inference = []
    n_fail, first_tb = 0, None
    with open(out_dir / "predictions.jsonl", "w") as f:
        for i, r in enumerate(records):
            try:
                img = Image.open(r["image"]).convert("RGB")
                p = model.generate(img, r["prompt"],
                                   max_new_tokens=MAX_NEW[args.task])
            except Exception:
                p = ""
                n_fail += 1
                if first_tb is None:
                    import traceback
                    first_tb = traceback.format_exc()
                if n_fail >= 50:
                    # a silent 100%-failure run once produced AMBER F1=0.0
                    # rows for LLaVA (str path vs PIL) — abort loudly instead
                    raise SystemExit(
                        f"{n_fail} generation failures — aborting.\n"
                        f"first traceback:\n{first_tb}")
            if args.task == "d":
                yn = A.parse_yes_no(p)
                resp = "Yes" if yn is True else "No" if yn is False else ""
            else:
                resp = p
            inference.append({"id": r["id"], "response": resp})
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"],
                                "prediction": p, "response": resp},
                               ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(records)} ({time.time()-t0:.0f}s)",
                      flush=True)

    inf_path = out_dir / "amber_inference.json"
    inf_path.write_text(json.dumps(inference))
    _finalize(args, method, bench, run_id, out_dir, inf_path,
              len(records), t0)


def _finalize(args, method, bench, run_id, out_dir, inf_path, n, t0):
    print("[amber] scoring with official inference.py ...", flush=True)
    metrics = official_score(inf_path, args.task)
    metrics["n"] = n

    manifest = {
        "run_id": run_id, "exp": args.exp, "model": method,
        "model_source": args.model,
        "benchmark": bench, "n": n, "seed": args.seed,
        "max_new_tokens": MAX_NEW[args.task],
        "scorer": "official AMBER inference.py (spaCy en_core_web_lg, sim 0.8)",
        "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "ground_env": {k_: v_ for k_, v_ in os.environ.items() if k_.startswith("GROUND_")},
        "wall_s": time.time() - t0,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
        "rescored": bool(getattr(args, "rescore", False)),
    }
    blob = json.dumps({"manifest": manifest, "metrics": metrics}, indent=1)
    (out_dir / "metrics.json").write_text(blob)
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=1))
    (out_dir / "metrics.sha").write_text(
        hashlib.sha256(blob.encode()).hexdigest()[:16])
    print(json.dumps(metrics, indent=1))
    print(f"→ {out_dir}")


if __name__ == "__main__":
    main()
