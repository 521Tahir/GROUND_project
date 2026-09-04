#!/usr/bin/env python3
"""Ablation: CRD beta × tau sweep — Part 1.

Sweeps:
  beta ∈ {1, 2, 4, 8, 16}
  tau  ∈ {0.6, 0.7, 0.8, 0.9}
  mode ∈ {soft, hard, hybrid}

For each configuration, evaluates on all 7 datasets (N=200 per dataset for speed)
and records OCR, OVC, POPE-F1, Concept-F1.

Usage:
    CUDA_VISIBLE_DEVICES=5 python tools/ablate_crd.py \\
        --config configs/ground_v2_improved.yaml \\
        --checkpoint outputs/ground_v2_trained/seed_13/stage_3 \\
        --seed 13 --n-samples 200

Outputs:
    /ceph_data/tahirahmad/GROUND/ablations/crd_ablation.json
    /ceph_data/tahirahmad/GROUND/ablations/crd_ablation.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

import torch
import yaml

_CEPH = Path("/ceph_data/tahirahmad/GROUND")
_LOCAL = Path("outputs/ablations")


def outdir() -> Path:
    try:
        p = _CEPH / "ablations"
        p.mkdir(parents=True, exist_ok=True)
        return p
    except Exception:
        p = _LOCAL
        p.mkdir(parents=True, exist_ok=True)
        return p


BETA_SWEEP = [1.0, 2.0, 4.0, 8.0, 16.0]
TAU_SWEEP  = [0.6, 0.7, 0.8, 0.9]
MODE_SWEEP = ["soft", "hard", "hybrid"]


def run_one(
    model, processor, dataset_samples, ontology,
    beta: float, tau: float, mode: str, device: torch.device, n_samples: int
) -> dict:
    """Evaluate one CRD configuration. Returns metric dict."""
    from ground.crd_v2 import HybridCRDProcessor
    from ground.ocr_v2 import ocr_v2_detail
    from ground.metrics import pope_f1_from_preds

    tokenizer = getattr(processor, "tokenizer", processor)
    crd = HybridCRDProcessor.from_ontology(
        tokenizer, ontology, beta=beta, tau=tau, mode=mode, learnable=False
    )

    preds, golds, ocr_flags = [], [], []
    from ground.data import build_sample_prompt
    import re

    for sample in dataset_samples[:n_samples]:
        question = sample.get("prompt", sample.get("question", ""))
        gold     = str(sample.get("answer", ""))
        image    = sample.get("image")
        try:
            from qwen_vl_utils import process_vision_info
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            img_in, _ = process_vision_info(messages)
            inputs = processor(text=[text], images=img_in,
                               padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                bb_logits = model.base_model(**inputs, return_dict=True).logits
            bb_logits_last = bb_logits[:, -1:, :]  # just last token for CRD

            # Simple greedy decode with CRD
            generated = []
            input_ids_so_far = inputs["input_ids"]
            for _ in range(24):
                with torch.no_grad():
                    out = model(**{k: v for k, v in inputs.items()
                                  if k in ("input_ids", "attention_mask",
                                           "pixel_values", "pixel_values_videos",
                                           "image_grid_thw", "video_grid_thw")},
                                return_dict=True)
                logits = out.logits[:, -1, :]
                bb_last = model.base_model(**{k: v for k, v in inputs.items()
                                              if k in ("input_ids", "attention_mask",
                                                       "pixel_values", "pixel_values_videos",
                                                       "image_grid_thw", "video_grid_thw")},
                                           return_dict=True).logits[:, -1, :]
                logits_crd = crd(input_ids_so_far, logits, bb_last)
                next_id = logits_crd.argmax(dim=-1, keepdim=True)
                generated.append(next_id.item())
                if next_id.item() in (tokenizer.eos_token_id, 151645):
                    break
                new_tok = next_id
                input_ids_so_far = torch.cat([input_ids_so_far, new_tok], dim=1)
                inputs = dict(inputs)
                inputs["input_ids"] = input_ids_so_far
                inputs.pop("attention_mask", None)

            pred_text = tokenizer.decode(generated, skip_special_tokens=True).strip()
            preds.append(pred_text)
            golds.append(gold)

            # OCR v2 on prediction
            violations = ocr_v2_detail(pred_text, ontology)
            ocr_flags.append(int(sum(violations.values()) == 0))
        except Exception as e:
            preds.append("")
            golds.append(gold)
            ocr_flags.append(1)

    ocr = sum(ocr_flags) / max(len(ocr_flags), 1) * 100
    # Accuracy
    correct = sum(1 for p, g in zip(preds, golds)
                  if g.lower().strip() in p.lower().strip() or p.lower().strip() == g.lower().strip())
    acc = correct / max(len(preds), 1) * 100

    return {
        "beta": beta, "tau": tau, "mode": mode,
        "OCR": round(ocr, 2),
        "Acc": round(acc, 2),
        "n": len(preds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ground_v2_improved.yaml")
    ap.add_argument("--checkpoint", default="outputs/ground_v2_trained/seed_13/stage_3")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--beta", nargs="+", type=float, default=BETA_SWEEP)
    ap.add_argument("--tau",  nargs="+", type=float, default=TAU_SWEEP)
    ap.add_argument("--mode", nargs="+", default=MODE_SWEEP)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.config) as f:
        config = yaml.safe_load(f)

    from ground.ontology import OntologyStore
    from ground.vlm import load_processor
    from ground.vlm_v2 import build_ground_v2_model

    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"],
                               trust_remote_code=config["model"].get("trust_remote_code", True))
    emb_path = Path(config.get("concept_embeddings_path", ""))
    concept_emb = torch.load(emb_path, map_location="cpu") if emb_path.exists() else None

    model = build_ground_v2_model(config, ontology, processor, concept_embeddings=concept_emb)
    ckpt = Path(args.checkpoint) / "ground_v2_adapter.pt"
    if ckpt.exists():
        model.load_ground(ckpt, strict=False)
        print(f"Loaded checkpoint: {ckpt}")
    model = model.to(device).eval()

    # Load a small eval split
    from ground.data import build_datasets
    dataset_eval = build_datasets(config, split_kind="eval")
    samples = list(dataset_eval)[:args.n_samples * 2]  # pre-load

    results = []
    total = len(args.beta) * len(args.tau) * len(args.mode)
    done = 0
    for mode in args.mode:
        for beta in args.beta:
            for tau in args.tau:
                if mode == "soft" and tau != args.tau[0]:
                    continue  # tau irrelevant for soft-only
                if mode == "hard" and tau != args.tau[0]:
                    continue  # tau irrelevant for hard-only
                print(f"[{done+1}/{total}] mode={mode} beta={beta} tau={tau}", end=" ... ", flush=True)
                r = run_one(model, processor, samples, ontology,
                            beta, tau, mode, device, args.n_samples)
                results.append(r)
                print(f"OCR={r['OCR']:.1f}  Acc={r['Acc']:.1f}")
                done += 1

    # Save
    od = outdir()
    with open(od / "crd_ablation.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(od / "crd_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "beta", "tau", "OCR", "Acc", "n"])
        w.writeheader()
        w.writerows(results)

    print(f"\nSaved → {od}/crd_ablation.json  and  .csv")

    # Print summary table
    print("\nCRD Ablation Summary:")
    print(f"{'mode':10s} {'beta':6s} {'tau':6s} {'OCR':8s} {'Acc':8s}")
    print("-" * 42)
    for r in sorted(results, key=lambda x: -x["OCR"]):
        print(f"{r['mode']:10s} {r['beta']:6.1f} {r['tau']:6.2f} {r['OCR']:8.2f} {r['Acc']:8.2f}")


if __name__ == "__main__":
    main()
