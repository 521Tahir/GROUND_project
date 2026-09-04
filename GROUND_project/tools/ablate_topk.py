#!/usr/bin/env python3
"""Ablation: OMP top_k routing sweep — Part 3.

Hypothesis: large top_k injects concept noise → higher OVC, lower OCR.

Sweep: top_k ∈ {1, 2, 4, 8, 16}

For each top_k:
  1. Patch model.adapter.omp.router.top_k at inference
  2. Run eval on 7 datasets (N=200 per dataset)
  3. Record OCR, OVC, Concept-F1, POPE-F1, A-OKVQA, MMMU

Usage:
    CUDA_VISIBLE_DEVICES=5 python tools/ablate_topk.py \\
        --config configs/ground_v2_improved.yaml \\
        --checkpoint outputs/ground_v2_trained/seed_13/stage_3 \\
        --seed 13

Outputs:
    /ceph_data/tahirahmad/GROUND/ablations/topk_ablation.json
    /ceph_data/tahirahmad/GROUND/ablations/topk_ablation.csv
    /ceph_data/tahirahmad/GROUND/figures/ocr_vs_topk.png
    /ceph_data/tahirahmad/GROUND/figures/ovc_vs_topk.png
    /ceph_data/tahirahmad/GROUND/figures/concept_f1_vs_topk.png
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
_LOCAL = Path("outputs")

TOPK_SWEEP = [1, 2, 4, 8, 16]

DS_NAMES = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]


def resolve_dir(subdir: str) -> Path:
    try:
        p = _CEPH / subdir
        p.mkdir(parents=True, exist_ok=True)
        return p
    except Exception:
        p = _LOCAL / subdir
        p.mkdir(parents=True, exist_ok=True)
        return p


def patch_topk(model, top_k: int):
    """Patch all OMP routers in model to use top_k at inference."""
    from ground.modules import ConceptRouter
    for module in model.modules():
        if isinstance(module, ConceptRouter):
            module.top_k = top_k


def evaluate_dataset(model, processor, dataset_name: str, samples, device, n: int) -> dict:
    """Evaluate model on samples, return accuracy + OCR + OVC + Concept-F1."""
    from ground.ocr_v2 import ocr_v2_detail
    import re

    def norm(t):
        return re.sub(r"\s+", " ", str(t).lower().strip())

    preds, golds = [], []
    ocr_flags, ovc_list = [], []
    concept_f1s = []

    from ground.evaluate_concepts import concept_scores, _load_concepts
    vocab = _load_concepts()

    for sample in samples[:n]:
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
                out = model.base_model.generate(
                    **inputs,
                    max_new_tokens=24,
                    do_sample=False,
                    use_cache=True,
                )
            pred_ids = out[0, inputs["input_ids"].shape[1]:]
            pred_text = processor.tokenizer.decode(pred_ids, skip_special_tokens=True).strip()
        except Exception:
            pred_text = ""

        preds.append(pred_text)
        golds.append(gold)

        violations = ocr_v2_detail(pred_text, model.prior) if hasattr(model, "prior") else {}
        n_viol = sum(violations.values()) if violations else 0
        ocr_flags.append(int(n_viol == 0))
        ovc_list.append(n_viol)

        # Concept F1
        cs = concept_scores(pred_text, gold)
        concept_f1s.append(cs["f1"])

    acc = sum(1 for p, g in zip(preds, golds)
              if norm(g) in norm(p) or norm(p) == norm(g)) / max(len(preds), 1) * 100

    return {
        "dataset": dataset_name,
        "Acc":        round(acc, 2),
        "OCR":        round(sum(ocr_flags) / max(len(ocr_flags), 1) * 100, 2),
        "OVC":        round(sum(ovc_list) / max(len(ovc_list), 1), 4),
        "Concept_F1": round(sum(concept_f1s) / max(len(concept_f1s), 1) * 100, 2),
        "n":          len(preds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",     default="configs/ground_v2_improved.yaml")
    ap.add_argument("--checkpoint", default="outputs/ground_v2_trained/seed_13/stage_3")
    ap.add_argument("--seed",       type=int, default=13)
    ap.add_argument("--n-samples",  type=int, default=200,
                    help="Samples per dataset per top_k config")
    ap.add_argument("--topk",       nargs="+", type=int, default=TOPK_SWEEP)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.config) as f:
        config = yaml.safe_load(f)

    from ground.ontology import OntologyStore
    from ground.vlm import load_processor
    from ground.vlm_v2 import build_ground_v2_model
    from ground.utils import set_seed

    set_seed(args.seed)
    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"],
                               trust_remote_code=config["model"].get("trust_remote_code", True))
    emb_path = Path(config.get("concept_embeddings_path", ""))
    concept_emb = torch.load(emb_path, map_location="cpu") if emb_path.exists() else None

    model = build_ground_v2_model(config, ontology, processor, concept_embeddings=concept_emb)
    ckpt = Path(args.checkpoint) / "ground_v2_adapter.pt"
    if ckpt.exists():
        model.load_ground(ckpt, strict=False)
        print(f"Loaded: {ckpt}")
    model = model.to(device).eval()

    from ground.data import build_datasets
    dataset_eval = build_datasets(config, split_kind="eval")
    all_samples = list(dataset_eval)

    results = []
    for top_k in args.topk:
        patch_topk(model, top_k)
        print(f"\n=== top_k={top_k} ===")
        row: dict = {"top_k": top_k}
        for ds in DS_NAMES:
            ds_samples = [s for s in all_samples if s.get("dataset", "") == ds]
            if not ds_samples:
                continue
            m = evaluate_dataset(model, processor, ds, ds_samples, device, args.n_samples)
            for k, v in m.items():
                if k != "dataset":
                    row[f"{ds}_{k}"] = v
            print(f"  {ds}: OCR={m['OCR']:.1f}  OVC={m['OVC']:.4f}  CF1={m['Concept_F1']:.1f}  Acc={m['Acc']:.1f}")
        # Aggregate
        row["OCR_mean"]  = round(sum(row[f"{d}_OCR"]  for d in DS_NAMES if f"{d}_OCR" in row)
                                 / sum(1 for d in DS_NAMES if f"{d}_OCR" in row), 2)
        row["OVC_mean"]  = round(sum(row[f"{d}_OVC"]  for d in DS_NAMES if f"{d}_OVC" in row)
                                 / sum(1 for d in DS_NAMES if f"{d}_OVC" in row), 4)
        row["CF1_mean"]  = round(sum(row[f"{d}_Concept_F1"] for d in DS_NAMES if f"{d}_Concept_F1" in row)
                                 / sum(1 for d in DS_NAMES if f"{d}_Concept_F1" in row), 2)
        row["Acc_mean"]  = round(sum(row[f"{d}_Acc"] for d in DS_NAMES if f"{d}_Acc" in row)
                                 / sum(1 for d in DS_NAMES if f"{d}_Acc" in row), 2)
        print(f"  MEAN: OCR={row['OCR_mean']:.1f}  OVC={row['OVC_mean']:.4f}  "
              f"CF1={row['CF1_mean']:.1f}  Acc={row['Acc_mean']:.1f}")
        results.append(row)

    # Save JSON + CSV
    abl_dir = resolve_dir("ablations")
    with open(abl_dir / "topk_ablation.json", "w") as f:
        json.dump(results, f, indent=2)

    flat_keys = ["top_k", "OCR_mean", "OVC_mean", "CF1_mean", "Acc_mean"]
    with open(abl_dir / "topk_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flat_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    print(f"\nSaved → {abl_dir}/topk_ablation.json  and  .csv")

    # Generate plots
    try:
        _plot_topk(results, resolve_dir("figures"))
    except Exception as e:
        print(f"[WARN] Plot failed: {e}")


def _plot_topk(results: list, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    topks = [r["top_k"] for r in results]

    for metric, ylabel, fname, color in [
        ("OCR_mean",  "OCR (%)",          "ocr_vs_topk.png",       "#2196F3"),
        ("OVC_mean",  "OVC (violations/sample)", "ovc_vs_topk.png", "#F44336"),
        ("CF1_mean",  "Concept F1 (%)",    "concept_f1_vs_topk.png","#4CAF50"),
    ]:
        vals = [r.get(metric, 0) for r in results]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(topks, vals, "o-", color=color, linewidth=2, markersize=8)
        ax.set_xlabel("OMP top_k", fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(f"{ylabel} vs. OMP top_k", fontsize=14, fontweight="bold")
        ax.set_xticks(topks)
        for x, y in zip(topks, vals):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / fname, dpi=150)
        plt.close()
        print(f"  Figure saved: {fig_dir / fname}")


if __name__ == "__main__":
    main()
