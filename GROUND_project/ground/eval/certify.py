"""E05 — soundness certification & CCR (Proposition 1, Eq. 19).

For each generation, the deepest OMP layer's per-step (projected point,
top-1 concept) pairs are captured; the generation is CERTIFIED iff every
pair passes the margin-membership condition on the compiled geometry.
Baselines have no manifold/projection: CCR is structurally undefined for
them — that asymmetry is the capability claim, not a scoring choice.

  python -m ground.eval.certify --model ground:$GROUND_CKPT/e07_no_lora_s0 \
      --method-name ground --n 200 --seed 0 --exp E05 [--margin 0.05]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))
RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))
PROMPT = "Please describe this image in detail."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)      # must be ground:<ckpt>
    ap.add_argument("--method-name", default="ground")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", default="E05")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--tau-evidence", type=float, default=0.5,
                    help="v4.0: minimum entity-level visual evidence for a certified assertion")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    assert args.model.startswith("ground:"), \
        "certification requires a GROUND checkpoint (baselines have no " \
        "projection to certify — report their CCR as n/a, not 0)"

    import torch
    from .chair import load_chair_annotations
    from ..models.ground_vlm import GroundEval
    from ..modules.certificate import Certificate, ccr, ccr_assertion

    t0 = time.time()
    ann = load_chair_annotations(DATA / "coco", n=args.n, seed=args.seed)
    model = GroundEval(args.model.split(":", 1)[1], device=args.device)
    cert = Certificate(model.gm.manifold, margin=args.margin,
                       tbox=model.gm.tbox)   # v3.7 local exact certificate

    run_id = (f"{args.exp}_{args.method_name}_certify"
              f"_n{len(ann)}_s{args.seed}")
    out_dir = RESULTS / args.exp / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    zf = zipfile.ZipFile(DATA / "coco" / "val2014.zip")
    flags, step_rates, per_assert = [], [], []
    with open(out_dir / "predictions.jsonl", "w") as f:
        for i, a in enumerate(ann):
            img = Image.open(io.BytesIO(
                zf.read(f"val2014/{a['file_name']}"))).convert("RGB")
            model.gm._ctx["capture_cert"] = True
            model.gm._ctx["cert_pairs"] = []
            try:
                cap = model.generate(img, PROMPT,
                                     max_new_tokens=args.max_new_tokens)
            except Exception:
                cap = ""
            pairs = model.gm._ctx.get("cert_pairs", [])
            # v4.0: (x, cid[, ê]) — visual evidence ê ≥ --tau-evidence is the
            # certificate's second condition when an ABox produced it
            per_step = []
            for pr in pairs:
                x, c = pr[0], pr[1]; ev = pr[2] if len(pr) > 2 else None
                ok = cert.certify_point(x.to(args.device), c)
                if ok and ev is not None and ev < args.tau_evidence:
                    ok = False
                per_step.append(bool(ok))
            certified = bool(per_step) and all(per_step)
            flags.append(certified)
            step_rates.append(sum(per_step) / max(len(per_step), 1))
            per_assert.append(per_step)
            f.write(json.dumps({
                "image_id": a["image_id"], "caption": cap,
                "n_steps": len(per_step), "certified": certified,
                "step_pass_rate": step_rates[-1]},
                ensure_ascii=False) + "\n")
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(ann)} ({time.time()-t0:.0f}s) "
                      f"CCR so far {ccr(flags):.3f}", flush=True)

    metrics = {"ccr": ccr(flags),
               "ccr_assertion": ccr_assertion(per_assert),
               "n_assertions": sum(len(p) for p in per_assert),
               "mean_step_pass_rate": sum(step_rates) / max(len(step_rates), 1),
               "margin": args.margin, "tau_evidence": args.tau_evidence, "n": len(ann)}
    manifest = {
        "run_id": run_id, "exp": args.exp, "model": args.method_name,
        "model_source": args.model, "benchmark": "certify",
        "n": len(ann), "seed": args.seed, "margin": args.margin,
        "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "ground_env": {k_: v_ for k_, v_ in os.environ.items() if k_.startswith("GROUND_")},
        "wall_s": time.time() - t0,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
    }
    blob = json.dumps({"manifest": manifest, "metrics": metrics}, indent=1)
    (out_dir / "metrics.json").write_text(blob)
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out_dir / "metrics.sha").write_text(
        hashlib.sha256(blob.encode()).hexdigest()[:16])
    print(json.dumps(metrics, indent=1))
    print(f"→ {out_dir}")


if __name__ == "__main__":
    main()
