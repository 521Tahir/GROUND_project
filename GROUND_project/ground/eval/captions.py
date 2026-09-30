"""Caption-generation runner — feeds CHAIR (E03) and OCR/OVC (E05).

One generation pass per (model, seed) produces detailed captions for N COCO
val2014 images; the SAME captions are scored by:
  - CHAIR_s / CHAIR_i           (ground/eval/chair.py, frozen)
  - OCR-in / OCR-held / OVC     (ground/eval/extractor.py, frozen) — OCR-in
    is circular and never reported alone (METHODOLOGY §9)

  python -m ground.eval.captions --model qwen2_5_vl_7b --n 500 --seed 0 \
      --exp E03 [--tbox-train ... --tbox-held ...]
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
CKPT = Path(os.environ.get("GROUND_CKPT",
                           "/ceph_data/tahirahmad/GROUND_v2/checkpoints"))
PROMPT = "Please describe this image in detail."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method-name", default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", default="E03")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--split", default="val", choices=["val", "dev"],
                    help="dev = GROUND-X grounding DEV split (COCO-train held-out); "
                         "method name gets a _dev suffix so no table can read it")
    ap.add_argument("--tbox-train", default=str(
        DATA / "ontology" / "tbox_train.json"))
    ap.add_argument("--tbox-held", default=str(
        DATA / "ontology" / "tbox_held.json"))
    args = ap.parse_args()
    os.environ["GROUND_EVAL_SEED"] = str(args.seed)

    from .chair import chair_scores, load_chair_annotations
    from .extractor import ConsistencyChecker, ocr_ovc
    from ..ontology.store import TBox

    t0 = time.time()
    coco = DATA / "coco"
    ann = load_chair_annotations(coco, n=args.n, seed=args.seed, split=args.split)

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
        model = KgRagQwen(device=args.device)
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
        from ..models.ground_vlm import GroundEval
        model = GroundEval(args.model.split(":", 1)[1], device=args.device)
        method = args.method_name or "ground"
    else:
        from ..models.wrapper import VLM
        model = VLM(args.model, device=args.device)
        method = args.method_name or args.model

    if args.split == "dev" and not method.endswith("_dev"):
        method += "_dev"
    run_id = f"{args.exp}_{method}_captions_n{len(ann)}_s{args.seed}"
    out_dir = RESULTS / args.exp / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    captions, golds = [], []
    zdir = "train2014" if args.split == "dev" else "val2014"
    zf = zipfile.ZipFile(coco / f"{zdir}.zip")
    with open(out_dir / "predictions.jsonl", "w") as f:
        for i, a in enumerate(ann):
            img = Image.open(io.BytesIO(
                zf.read(f"{zdir}/{a['file_name']}"))).convert("RGB")
            try:
                if hasattr(model, "set_image_key"):            # E37 oracle-ABox diagnostics
                    model.set_image_key(str(a["image_id"]))
                cap = model.generate(img, PROMPT,
                                     max_new_tokens=args.max_new_tokens)
            except Exception:
                cap = ""
                # 2026-09-21 (HARNESS_CHANGELOG): same R6 guard as harness.py —
                # a run of empty captions must never be scored (CHAIR 0.0 would
                # read as a perfect result).
                n_fail = getattr(main, "_n_gen_fail", 0) + 1
                main._n_gen_fail = n_fail
                if n_fail <= 3:
                    import traceback
                    print(f"[generation FAILED, example {i}] "
                          f"{traceback.format_exc()[-500:]}", flush=True)
                if n_fail == 50:
                    raise SystemExit(
                        "50 generation failures — refusing to score a run "
                        "of empty captions (R6)")
            captions.append(cap)
            golds.append(a["gold_objects"])
            f.write(json.dumps({"image_id": a["image_id"],
                                "caption": cap,
                                "gold_objects": sorted(a["gold_objects"])},
                               ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(ann)} ({time.time()-t0:.0f}s)",
                      flush=True)

    metrics = dict(chair_scores(captions, golds))
    tb_train = TBox.load(args.tbox_train)
    tb_held = TBox.load(args.tbox_held)
    m_in = ocr_ovc(captions, ConsistencyChecker(tb_train))
    m_held = ocr_ovc(captions, ConsistencyChecker(tb_held))
    metrics.update({f"{k}_in": v for k, v in m_in.items()})
    metrics.update({f"{k}_held": v for k, v in m_held.items()})

    manifest = {
        "run_id": run_id, "exp": args.exp, "model": method,
        "model_source": args.model, "benchmark": "captions",
        "split": args.split,
        "n": len(ann), "seed": args.seed,
        "max_new_tokens": args.max_new_tokens, "prompt": PROMPT,
        "tbox_train": args.tbox_train, "tbox_held": args.tbox_held,
        "started": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        "ground_env": {k_: v_ for k_, v_ in os.environ.items() if k_.startswith("GROUND_")},
        "wall_s": time.time() - t0,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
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
