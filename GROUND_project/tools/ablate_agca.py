#!/usr/bin/env python3
"""Ablation: AGCA method comparison — Part 4.

Compares three AGCA modes on all 7 evaluation datasets:
  Method 0: Additive bias   (original AGCALayer)
  Method 1: Multiplicative  (re-weight × compatibility)
  Method 2: Masking         (hard suppress incompatible visual tokens)

For each method, also visualises attention maps (first sample of POPE dataset).

Usage:
    CUDA_VISIBLE_DEVICES=5 python tools/ablate_agca.py \\
        --config configs/ground_v2_improved.yaml \\
        --checkpoint outputs/ground_v2_trained/seed_13/stage_4 \\
        --seed 13

Outputs:
    /ceph_data/tahirahmad/GROUND/ablations/agca_ablation.json
    /ceph_data/tahirahmad/GROUND/ablations/agca_ablation.csv
    /ceph_data/tahirahmad/GROUND/figures/attention_visualization.png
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

_CEPH  = Path("/ceph_data/tahirahmad/GROUND")
_LOCAL = Path("outputs")

METHOD_NAMES = {0: "additive", 1: "multiplicative", 2: "masking"}


def resolve_dir(sub: str) -> Path:
    try:
        p = _CEPH / sub; p.mkdir(parents=True, exist_ok=True); return p
    except Exception:
        p = _LOCAL / sub; p.mkdir(parents=True, exist_ok=True); return p


def patch_agca_method(model, method: int):
    """Swap AGCA layer to the specified method in-place."""
    from ground.modules import AGCALayer, AGCALayerV2
    if method == 0:
        # Replace with standard AGCALayer
        if not isinstance(model.agca, AGCALayer) or isinstance(model.agca, AGCALayerV2):
            old = model.agca
            new = AGCALayer(
                hidden_size=old.q.in_features,
                prior=old.prior,
                lambda_agca=old.lambda_agca,
            ).to(next(old.parameters()).device)
            # Copy shared weights
            new.q.load_state_dict(old.q.state_dict(), strict=False)
            new.k.load_state_dict(old.k.state_dict(), strict=False)
            new.v.load_state_dict(old.v.state_dict(), strict=False)
            new.out.load_state_dict(old.out.state_dict(), strict=False)
            model.agca = new
    else:
        # Replace with AGCALayerV2
        old = model.agca
        hidden_size = old.q.in_features
        new = AGCALayerV2(
            hidden_size=hidden_size,
            prior=old.prior,
            lambda_agca=old.lambda_agca,
            method=method,
        ).to(next(old.parameters()).device)
        new.q.load_state_dict(old.q.state_dict(), strict=False)
        new.k.load_state_dict(old.k.state_dict(), strict=False)
        new.v.load_state_dict(old.v.state_dict(), strict=False)
        new.out.load_state_dict(old.out.state_dict(), strict=False)
        model.agca = new


def eval_one_method(model, processor, samples, ontology, device, n: int, method: int) -> dict:
    """Evaluate a single AGCA method. Returns metrics dict."""
    from ground.ocr_v2 import ocr_v2_detail
    import re

    def norm(t):
        return re.sub(r"\s+", " ", str(t).lower().strip())

    preds, golds, ocr_flags, ovc_list = [], [], [], []

    for sample in samples[:n]:
        q = sample.get("prompt", sample.get("question", ""))
        gold = str(sample.get("answer", ""))
        image = sample.get("image")
        try:
            from qwen_vl_utils import process_vision_info
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": q},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            img_in, _ = process_vision_info(messages)
            inputs = processor(text=[text], images=img_in,
                               padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.base_model.generate(**inputs, max_new_tokens=24, do_sample=False)
            pred_ids = out[0, inputs["input_ids"].shape[1]:]
            pred_text = processor.tokenizer.decode(pred_ids, skip_special_tokens=True).strip()
        except Exception:
            pred_text = ""

        preds.append(pred_text)
        golds.append(gold)
        violations = ocr_v2_detail(pred_text, ontology)
        n_viol = sum(violations.values())
        ocr_flags.append(int(n_viol == 0))
        ovc_list.append(n_viol)

    acc = sum(1 for p, g in zip(preds, golds)
              if norm(g) in norm(p) or norm(p) == norm(g)) / max(len(preds), 1) * 100

    return {
        "method":    METHOD_NAMES[method],
        "method_id": method,
        "OCR":       round(sum(ocr_flags) / max(len(ocr_flags), 1) * 100, 2),
        "OVC":       round(sum(ovc_list) / max(len(ovc_list), 1), 4),
        "Acc":       round(acc, 2),
        "n":         len(preds),
    }


def visualise_attention(model, processor, sample, device, fig_dir: Path):
    """Save attention map for one sample comparing all 3 AGCA methods."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, method in zip(axes, [0, 1, 2]):
            patch_agca_method(model, method)
            q = sample.get("prompt", sample.get("question", ""))
            image = sample.get("image")
            from qwen_vl_utils import process_vision_info
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": q},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            img_in, _ = process_vision_info(messages)
            inputs = processor(text=[text], images=img_in,
                               padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.base_model(**inputs, output_attentions=True, return_dict=True)

            # Average attention over heads and layers for visualization
            attentions = out.attentions  # list of [1, heads, seq, seq]
            if attentions:
                avg_attn = torch.stack([a.mean(1)[0] for a in attentions[-4:]], dim=0).mean(0)
                attn_np = avg_attn.float().cpu().numpy()
                # Show attention from last text token to visual tokens
                # Use a slice to keep it readable
                attn_slice = attn_np[-10:, :attn_np.shape[1] // 2]
                im = ax.imshow(attn_slice, cmap="Blues", aspect="auto", vmin=0)
                ax.set_title(f"AGCA Method {method}\n({METHOD_NAMES[method]})",
                             fontsize=12, fontweight="bold")
                ax.set_xlabel("Visual token positions")
                ax.set_ylabel("Last 10 text positions")
                plt.colorbar(im, ax=ax, fraction=0.04)

        plt.suptitle("Cross-Modal Attention Maps — AGCA Method Comparison", fontsize=14)
        plt.tight_layout()
        fpath = fig_dir / "attention_visualization.png"
        plt.savefig(fpath, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Attention map saved → {fpath}")
    except Exception as e:
        print(f"  [WARN] Attention visualization failed: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",     default="configs/ground_v2_improved.yaml")
    ap.add_argument("--checkpoint", default="outputs/ground_v2_trained/seed_13/stage_4")
    ap.add_argument("--seed",       type=int, default=13)
    ap.add_argument("--n-samples",  type=int, default=200)
    ap.add_argument("--methods",    nargs="+", type=int, default=[0, 1, 2])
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

    cfg = dict(config)
    cfg["ground"] = dict(config.get("ground", {}))
    cfg["ground"]["agca_method"] = 1  # start with method 1

    model = build_ground_v2_model(cfg, ontology, processor, concept_embeddings=concept_emb)
    ckpt = Path(args.checkpoint) / "ground_v2_adapter.pt"
    if ckpt.exists():
        model.load_ground(ckpt, strict=False)
        print(f"Loaded: {ckpt}")
    model = model.to(device).eval()

    from ground.data import build_datasets
    dataset_eval = build_datasets(config, split_kind="eval")
    samples = list(dataset_eval)

    results = []
    for method in args.methods:
        print(f"\n=== AGCA Method {method}: {METHOD_NAMES[method]} ===")
        patch_agca_method(model, method)
        r = eval_one_method(model, processor, samples, ontology,
                            device, args.n_samples, method)
        results.append(r)
        print(f"  OCR={r['OCR']:.1f}  OVC={r['OVC']:.4f}  Acc={r['Acc']:.1f}")

    # Save
    abl_dir = resolve_dir("ablations")
    fig_dir = resolve_dir("figures")

    with open(abl_dir / "agca_ablation.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(abl_dir / "agca_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "method_id", "OCR", "OVC", "Acc", "n"])
        w.writeheader()
        w.writerows(results)

    print(f"\nSaved → {abl_dir}/agca_ablation.json  and  .csv")

    # Attention visualization on first sample
    if samples:
        print("\nGenerating attention visualization...")
        visualise_attention(model, processor, samples[0], device, fig_dir)

    # Summary table
    print("\nAGCA Method Comparison:")
    print(f"{'Method':15s} {'OCR':8s} {'OVC':8s} {'Acc':8s}")
    print("-" * 41)
    for r in results:
        print(f"{r['method']:15s} {r['OCR']:8.2f} {r['OVC']:8.4f} {r['Acc']:8.2f}")


if __name__ == "__main__":
    main()
