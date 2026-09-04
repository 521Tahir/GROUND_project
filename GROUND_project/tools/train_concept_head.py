#!/usr/bin/env python3
"""train_concept_head.py — Standalone concept head training — Part 2.

Trains ONLY the ConceptPredictionHead with frozen backbone.
Faster alternative to Stage 2 of train_ground_multistage.py when you want to
quickly tune lambda_concept without re-running the full 6-stage pipeline.

Lambda sweep: 0.05, 0.1, 0.2, 0.3, 0.5

Usage:
    CUDA_VISIBLE_DEVICES=5 python tools/train_concept_head.py \\
        --config configs/ground_v2_improved.yaml \\
        --checkpoint outputs/ground_v2_trained/seed_13/stage_3 \\
        --seed 13 \\
        --lambda-sweep 0.05 0.1 0.2 0.3 0.5

Outputs:
    /ceph_data/tahirahmad/GROUND/concept_head/seed_13/lambda_{λ}/concept_head.pt
    /ceph_data/tahirahmad/GROUND/concept_head/seed_13/lambda_sweep.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import yaml

_CEPH  = Path("/ceph_data/tahirahmad/GROUND")
_LOCAL = Path("outputs/concept_head")


def resolve_outdir(seed: int) -> Path:
    try:
        p = _CEPH / f"concept_head/seed_{seed}"
        p.mkdir(parents=True, exist_ok=True)
        return p
    except Exception:
        p = _LOCAL / f"seed_{seed}"
        p.mkdir(parents=True, exist_ok=True)
        return p


LAMBDA_DEFAULT = [0.05, 0.1, 0.2, 0.3, 0.5]


def train_one_lambda(
    model,
    concept_head,
    loader,
    lambda_concept: float,
    n_epochs: int,
    device: torch.device,
    outdir: Path,
) -> dict:
    """Train concept head for one lambda value. Returns final metrics."""
    outdir.mkdir(parents=True, exist_ok=True)

    # Only train the concept head
    for p in model.parameters():
        p.requires_grad_(False)
    for p in concept_head.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(concept_head.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=n_epochs * len(loader)
    )

    best_loss = float("inf")
    history = []

    for epoch in range(n_epochs):
        concept_head.train()
        epoch_loss = 0.0
        n_steps = 0
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            labels = batch.pop("labels", None)
            answer_texts = batch.pop("answer_texts", [])
            question_texts = batch.pop("question_texts", None)

            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    out = model(**batch, output_hidden_states=True, return_dict=True)
            hidden = out.hidden_states[-1].float()   # [B, L, H]

            valid_mask = (labels != -100) if labels is not None else None
            c_loss = concept_head.compute_loss(hidden, answer_texts, question_texts, mask=valid_mask)
            total_loss = lambda_concept * c_loss

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(concept_head.parameters(), 1.0)
            opt.step()
            scheduler.step()
            epoch_loss += float(c_loss.item())
            n_steps += 1

        avg = epoch_loss / max(n_steps, 1)
        history.append({"epoch": epoch, "concept_loss": avg})
        print(f"  [λ={lambda_concept}] Epoch {epoch}: concept_loss={avg:.4f}")

        if avg < best_loss:
            best_loss = avg
            torch.save(concept_head.state_dict(), outdir / "concept_head.pt")

    return {
        "lambda_concept": lambda_concept,
        "best_loss": best_loss,
        "history": history,
    }


def eval_concept_metrics(concept_head, loader, device: torch.device, model) -> dict:
    """Evaluate concept prediction P/R/F1."""
    concept_head.eval()
    all_tp, all_pred, all_gold = 0, 0, 0

    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        answer_texts = batch.pop("answer_texts", [])
        question_texts = batch.pop("question_texts", None)
        batch.pop("labels", None)

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(**batch, output_hidden_states=True, return_dict=True)
            hidden = out.hidden_states[-1].float()
            logits = concept_head(hidden)                      # [B, N]
            probs  = torch.sigmoid(logits)
            preds  = (probs > 0.3).float()

        targets = concept_head.build_targets(answer_texts, question_texts, device=device)
        all_tp   += float((preds * targets).sum().item())
        all_pred += float(preds.sum().item())
        all_gold += float(targets.sum().item())

    prec  = all_tp / max(all_pred, 1)
    rec   = all_tp / max(all_gold, 1)
    f1    = 2 * prec * rec / max(prec + rec, 1e-6)
    return {"precision": prec, "recall": rec, "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",        default="configs/ground_v2_improved.yaml")
    ap.add_argument("--checkpoint",    default="")
    ap.add_argument("--seed",          type=int, default=13)
    ap.add_argument("--lambda-sweep",  nargs="+", type=float, default=LAMBDA_DEFAULT)
    ap.add_argument("--n-epochs",      type=int, default=3)
    ap.add_argument("--batch-size",    type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.config) as f:
        config = yaml.safe_load(f)

    from ground.ontology import OntologyStore
    from ground.vlm import load_processor
    from ground.vlm_v2 import build_ground_v2_model
    from ground.concept_head import ConceptPredictionHead
    from ground.data import build_datasets, GroundCollator
    from ground.utils import set_seed

    set_seed(args.seed)
    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"],
                               trust_remote_code=config["model"].get("trust_remote_code", True))
    emb_path = Path(config.get("concept_embeddings_path", ""))
    concept_emb = torch.load(emb_path, map_location="cpu") if emb_path.exists() else None

    cfg = dict(config)
    cfg["ground"] = dict(config.get("ground", {}))
    cfg["ground"]["enable_concept_head"] = False  # build without head, we add it separately

    model = build_ground_v2_model(cfg, ontology, processor, concept_embeddings=concept_emb)

    if args.checkpoint:
        ckpt = Path(args.checkpoint) / "ground_v2_adapter.pt"
        if ckpt.exists():
            model.load_ground(ckpt, strict=False)
            print(f"Loaded: {ckpt}")

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Standalone concept head (not attached to model)
    from ground.concept_head import _load_vocab
    n_concepts = len(_load_vocab())
    print(f"Ontology vocab: {n_concepts} concepts")

    hidden_size = model.hidden_size
    dataset_train = build_datasets(config, split_kind="train")
    collator = GroundCollator(processor,
                              model_type=cfg["model"].get("backbone_type", "auto"), train=True)
    loader_train = DataLoader(dataset_train, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collator, num_workers=2)

    dataset_eval = build_datasets(config, split_kind="eval")
    loader_eval = DataLoader(dataset_eval, batch_size=args.batch_size,
                             shuffle=False, collate_fn=collator, num_workers=2)

    outdir = resolve_outdir(args.seed)
    all_results = []

    for lam in args.lambda_sweep:
        print(f"\n=== lambda_concept={lam} ===")
        concept_head = ConceptPredictionHead(hidden_size=hidden_size, n_concepts=n_concepts).to(device)

        metrics_train = train_one_lambda(
            model, concept_head, loader_train, lam, args.n_epochs, device,
            outdir / f"lambda_{lam:.2f}",
        )

        # Load best checkpoint and evaluate
        best_ckpt = outdir / f"lambda_{lam:.2f}" / "concept_head.pt"
        if best_ckpt.exists():
            concept_head.load_state_dict(torch.load(best_ckpt, map_location=device))
        eval_metrics = eval_concept_metrics(concept_head, loader_eval, device, model)
        print(f"  Eval: P={eval_metrics['precision']:.3f}  R={eval_metrics['recall']:.3f}"
              f"  F1={eval_metrics['f1']:.3f}")

        all_results.append({
            "lambda_concept": lam,
            "train_best_loss": metrics_train["best_loss"],
            "eval_precision":  eval_metrics["precision"],
            "eval_recall":     eval_metrics["recall"],
            "eval_f1":         eval_metrics["f1"],
        })

    # Save sweep results
    sweep_path = outdir / "lambda_sweep.json"
    with open(sweep_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved lambda sweep → {sweep_path}")

    # Summary
    best = max(all_results, key=lambda r: r["eval_f1"])
    print(f"\nBest lambda_concept={best['lambda_concept']}  "
          f"F1={best['eval_f1']:.3f}  P={best['eval_precision']:.3f}  R={best['eval_recall']:.3f}")


if __name__ == "__main__":
    main()
