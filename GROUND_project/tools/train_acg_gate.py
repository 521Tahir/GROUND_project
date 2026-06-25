#!/usr/bin/env python
"""Train ONLY the Adaptive Confidence Gate (ACG) on top of a frozen, already-trained
LoRA (the proven table2_full adapted branch). Everything except acg_gate_net is frozen,
so the gate learns to route: backbone where it's stronger (knowledge VQA), adapted LoRA
where it's stronger (reasoning). Fast — only the small gate net receives gradients.

Usage: PYTHONPATH=src python tools/train_acg_gate.py --config configs/table2_acg.yaml \
       --seed 13 --init_lora outputs/table2_full/checkpoints/seed_13 --max_steps 1500
"""
import argparse, math
from pathlib import Path
import torch
from torch.optim import AdamW
from tqdm.auto import tqdm

import sys; sys.path.insert(0, "src")
from ground.config import ensure_dirs, load_yaml, override_config
from ground.data import GroundCollator, build_dataloader, build_datasets
from ground.ontology import OntologyStore
from ground.utils import set_seed, set_proc_title, rank0_print
from ground.vlm import build_ground_model, load_processor
from ground.baseline import _load_trained_lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init_lora", required=True, help="checkpoint dir with peft_or_base/ + final/ground_adapter.pt")
    ap.add_argument("--max_steps", type=int, default=1500)
    ap.add_argument("--override", nargs="*", default=None)
    args = ap.parse_args()
    set_proc_title(f"acg-gate-s{args.seed}")
    cfg = override_config(load_yaml(args.config), args.override)
    ensure_dirs(cfg)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ontology = OntologyStore.load(cfg["ontology_path"])
    processor = load_processor(cfg["model"]["backbone_name"], trust_remote_code=True)
    model = build_ground_model(cfg, ontology, processor)
    # Load the proven adapted branch (LoRA + geometric adapter)
    ck = Path(args.init_lora)
    _load_trained_lora(model, ck)
    gp = ck / "final" / "ground_adapter.pt"
    if gp.exists():
        model.load_ground(gp, strict=False)
    # Freeze EVERYTHING except the ACG gate
    for p in model.parameters():
        p.requires_grad = False
    assert model.acg_enable, "acg_enable must be true in config"
    for p in model.acg_gate_net.parameters():
        p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    rank0_print(f"[ACG-gate] trainable params (gate only): {n_tr}")
    model.to(device); model.train()

    ds = build_datasets(cfg, split_kind="train")
    _ml = cfg.get("training", {}).get("max_seq_length")
    collator = GroundCollator(processor, model_type=cfg["model"].get("backbone_type", "auto"),
                              train=True, max_length=int(_ml) if _ml else None)
    dl = build_dataloader(ds, collator, cfg, split_kind="train")
    # Task-type supervision targets: g->0 where the BACKBONE wins (knowledge VQA), g->1
    # where the ADAPTED LoRA wins (reasoning/science/hallucination). Derived from the
    # measured per-dataset backbone-vs-adapted accuracies. The gate learns to recognize
    # the input type from the hidden state, so it routes correctly at TEST time.
    TARGET_G = {"aokvqa": 0.0, "okvqa": 0.0, "gqa": 0.0, "mmmu": 0.0,
                "scienceqa_img": 1.0, "pope": 1.0, "muslr": 1.0}
    bce = torch.nn.BCELoss()
    opt = AdamW(trainable, lr=float(cfg["training"].get("acg_lr", 1e-3)))
    # PROMPT-LEVEL router: supervise the gate on the hidden state of the LAST PROMPT
    # token (the question representation), NOT the answer positions. At inference the
    # routing is decided from exactly this position (first gen step) and cached, so the
    # signal transfers. Skip the costly ACG blend during this training.
    model._router_train_mode = True
    ACC = int(cfg["training"].get("acg_accum", 16))   # mix task types per update (batch=1)
    step = 0; micro = 0
    pbar = tqdm(total=args.max_steps, desc=f"prompt-router s{args.seed}")
    while step < args.max_steps:
        for batch in dl:
            meta = batch.get("meta", [])
            labels = batch.get("labels")
            batch_d = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.no_grad():              # hidden is a constant INPUT to the router
                out = model(**batch_d)
            hidden = out.hidden_states[-1] if out.hidden_states is not None else None
            if hidden is None or labels is None:
                opt.zero_grad(set_to_none=True); continue
            hidden = hidden.detach()
            lab = labels.to(device)            # [B,L], -100 on prompt+pad, real on answer
            B = hidden.shape[0]
            ans_mask = (lab != -100)
            first_ans = torch.argmax(ans_mask.int(), dim=1)            # [B] first answer idx
            last_prompt = (first_ans - 1).clamp(min=0)                 # [B] question-end position
            hid_lp = hidden[torch.arange(B, device=device), last_prompt]  # [B,H]
            gdtype = model.acg_gate_net[0].weight.dtype
            g = torch.sigmoid(model.acg_gate_net(hid_lp.to(gdtype))).squeeze(-1).float()  # [B]
            tgt = torch.tensor([TARGET_G.get(m.get("dataset"), 0.5) for m in meta],
                               device=device, dtype=g.dtype)
            loss = bce(g.clamp(1e-4, 1 - 1e-4), tgt)
            if not torch.isfinite(loss):
                continue
            (loss / ACC).backward()
            micro += 1
            if micro % ACC == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    pbar.set_postfix({"bce": f"{float(loss):.3f}", "g": f"{float(g.mean()):.2f}"})
                pbar.update(1)
            if step >= args.max_steps:
                break
    model._router_train_mode = False
    out_dir = Path(cfg["output_dir"]) / "checkpoints" / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_ground(out_dir / "final")
    try:
        model.base_model.save_pretrained(out_dir / "peft_or_base")
        processor.save_pretrained(out_dir / "processor")
    except Exception as exc:
        rank0_print(f"[ACG-gate] save_pretrained warn: {exc}")
    rank0_print(f"[ACG-gate] saved to {out_dir}")


if __name__ == "__main__":
    main()
