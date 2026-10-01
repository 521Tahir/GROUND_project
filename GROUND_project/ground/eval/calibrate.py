"""Calibration (Table V): ECE / MCE / Brier on multiple-choice benchmarks
from a single scored forward pass, plus Concept-F1 for GROUND's router
against COCO gold-object annotations.

Protocol (identical for every method — R3):
  * MC calibration: the model sees the exact frozen MC prompt; the answer
    distribution is softmax over the first generated token restricted to
    the option letters (bare letter + leading-space variants summed),
    renormalized. confidence = max prob, correct = argmax == gold.
    ECE/MCE use 15 equal-width bins; Brier is multiclass over options.
  * Concept-F1 (GROUND only): generate a 64-token description for each
    COCO image; predicted concepts = the router's visited top-1 set
    (the CRD prefix set); reference concepts = PhraseMatcher hits on the
    image's gold objects + reference captions. Per-image F1, averaged.

  python -m ground.eval.calibrate --model qwen2_5_vl_7b \
      --benchmark scienceqa --n 500 --seed 0 --exp CAL
  python -m ground.eval.calibrate --model ground:$CKPT --concepts \
      --n 200 --seed 0 --exp CAL
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(os.environ.get("GROUND_DATA",
                           "/ceph_data/tahirahmad/GROUND_v2/data"))
RESULTS = Path(os.environ.get("GROUND_RESULTS",
                              "/ceph_data/tahirahmad/GROUND_v2/results"))
LETTERS = "ABCDEFGHIJ"


def qwen_inputs(model, image, prompt):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt}]}]
    text = model.processor.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)
    from qwen_vl_utils import process_vision_info
    imgs, _ = process_vision_info(msgs)
    return model.processor(text=[text], images=imgs, padding=True,
                           return_tensors="pt").to(model.device)


def option_probs(logits, tok, k):
    """Softmax over the whole vocab, then sum the bare / space-prefixed
    letter token(s) per option and renormalize."""
    import torch
    p = torch.softmax(logits.float(), dim=-1)
    out = []
    for i in range(k):
        ids = set()
        for v in (LETTERS[i], " " + LETTERS[i]):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                ids.add(e[0])
        out.append(sum(float(p[j]) for j in ids))
    s = sum(out) or 1.0
    return [x / s for x in out]


def ece_mce(confs, corrects, bins=15):
    tot = len(confs)
    ece = mce = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confs)
               if (c > lo or b == 0) and c <= hi]
        if not idx:
            continue
        acc = sum(corrects[i] for i in idx) / len(idx)
        conf = sum(confs[i] for i in idx) / len(idx)
        gap = abs(acc - conf)
        ece += len(idx) / tot * gap
        mce = max(mce, gap)
    return ece, mce


def run_mc(model, tok, records, is_ground):
    import torch
    confs, corrects, briers, preds = [], [], [], []
    for r in records:
        inputs = qwen_inputs(model, r["image"], r["prompt"])
        with torch.no_grad():
            if is_ground:
                model.gm.clear_context()
                out = model.gm.forward(**inputs)
            elif hasattr(model, "arm"):
                model.arm(inputs)
                try:
                    out = model.model(**inputs)
                finally:
                    model.disarm()
            else:
                out = model.model(**inputs)
        q = option_probs(out.logits[0, -1], tok, len(r["options"]))
        pred = max(range(len(q)), key=q.__getitem__)
        onehot = [1.0 if i == r["gold_idx"] else 0.0 for i in range(len(q))]
        briers.append(sum((qi - oi) ** 2 for qi, oi in zip(q, onehot)))
        confs.append(max(q))
        corrects.append(float(pred == r["gold_idx"]))
        preds.append({"id": r["id"], "probs": [round(x, 5) for x in q],
                      "pred": pred, "gold": r["gold_idx"]})
    ece, mce = ece_mce(confs, corrects)
    return {"ece": ece, "mce": mce,
            "brier": sum(briers) / len(briers),
            "mc_accuracy": sum(corrects) / len(corrects),
            "mean_confidence": sum(confs) / len(confs),
            "n": len(records)}, preds


def run_concepts(model, n, seed):
    """Concept-F1 for the router (GROUND only)."""
    from PIL import Image
    from .chair import load_chair_annotations
    from .extractor import PhraseMatcher, _norm_words
    matcher = PhraseMatcher(model.gm.tbox.concepts)
    ann = load_chair_annotations(DATA / "coco", n=n, seed=seed)
    zf = zipfile.ZipFile(DATA / "coco" / "val2014.zip")
    f1s, preds = [], []
    for a in ann:
        img = Image.open(io.BytesIO(
            zf.read(f"val2014/{a['file_name']}"))).convert("RGB")
        model.gm.clear_context()
        model.generate(img, "Please describe this image in detail.",
                       max_new_tokens=64)
        pred = set(model.gm._ctx.get("prefix_concepts", []))
        ref_words = _norm_words(" ".join(sorted(a["gold_objects"])))
        ref = {cid for _, _, cid in matcher.find(ref_words)}
        tp = len(pred & ref)
        prec = tp / len(pred) if pred else 0.0
        rec = tp / len(ref) if ref else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        preds.append({"image_id": a["image_id"], "pred": sorted(pred),
                      "ref": sorted(ref), "f1": round(f1, 4)})
    return {"concept_f1": sum(f1s) / len(f1s), "n": len(ann)}, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method-name", default=None)
    ap.add_argument("--benchmark", default="scienceqa")
    ap.add_argument("--concepts", action="store_true")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exp", default="CAL")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    is_ground = args.model.startswith("ground:")
    if is_ground:
        from ..models.ground_vlm import GroundEval
        model = GroundEval(args.model.split(":", 1)[1], device=args.device)
        method = args.method_name or "ground"
    elif args.model == "qwen2_5_vl_7b":
        from ..models.wrapper import VLM
        model = VLM(args.model, device=args.device)
        method = args.method_name or args.model
    elif args.model == "vti":      # E38: representation steering keeps a single first-token distribution → calibratable
        from ..baselines.vti import VtiQwen
        model = VtiQwen(device=args.device)
        method = args.method_name or "vti"
    elif args.model == "spin":
        # 2026-09-20 additive: SPIN only re-weights attention heads, so its
        # first-token option distribution is well defined (VCD/OPERA alter
        # decoding itself and have no single first-token distribution).
        from ..baselines.spin import SpinQwen
        model = SpinQwen(device=args.device)
        method = args.method_name or "spin"
    else:
        raise SystemExit("calibrate: qwen-family inputs only "
                         "(qwen2_5_vl_7b, spin, or ground:<ckpt>)")

    if args.concepts:
        if not is_ground:
            raise SystemExit("--concepts requires a ground: model (router)")
        metrics, preds = run_concepts(model, args.n, args.seed)
        bench = "conceptf1"
    else:
        from .datasets import load_benchmark
        records = [r for r in load_benchmark(args.benchmark, args.n,
                                             args.seed) if r["kind"] == "mc"]
        metrics, preds = run_mc(model, model.tok, records, is_ground)
        bench = f"calib_{args.benchmark}"

    run_id = f"{args.exp}_{method}_{bench}_n{metrics['n']}_s{args.seed}"
    out_dir = RESULTS / args.exp / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": run_id, "exp": args.exp, "model": method,
                "model_source": args.model, "benchmark": bench,
                "n": metrics["n"], "seed": args.seed,
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
                "started": datetime.now(timezone.utc).isoformat(),
                "ground_env": {k_: v_ for k_, v_ in os.environ.items() if k_.startswith("GROUND_")}}
    blob = json.dumps({"manifest": manifest, "metrics": metrics}, indent=1)
    (out_dir / "metrics.json").write_text(blob)
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(p) for p in preds))
    (out_dir / "metrics.sha").write_text(
        hashlib.sha256(blob.encode()).hexdigest()[:16])
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
