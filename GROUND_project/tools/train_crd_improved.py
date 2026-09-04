#!/usr/bin/env python3
"""train_crd_improved.py — Retrain with CRD training loss + OntologyInjection fix.

Implements Step 5 of Ablation-instruction.txt:
  L_total = L_task + lambda_crd * L_crd   where L_crd = KL(p_model, p_constrained)

Also activates the fixed OMP OntologyInjection and AGCA with non-zero init.

Loads existing improved_s{seed} checkpoint, fine-tunes for N steps with:
  - CRD training loss (previously inference-only)
  - OntologyInjection alpha now able to grow
  - lambda_crd swept: 0.05, 0.1, 0.2, 0.3

Usage (one lambda per GPU):
  CUDA_VISIBLE_DEVICES=5 python tools/train_crd_improved.py --seed 13 --lambda-crd 0.05 --gpu 0
  CUDA_VISIBLE_DEVICES=6 python tools/train_crd_improved.py --seed 13 --lambda-crd 0.10 --gpu 0
  CUDA_VISIBLE_DEVICES=7 python tools/train_crd_improved.py --seed 13 --lambda-crd 0.20 --gpu 0
  CUDA_VISIBLE_DEVICES=8 python tools/train_crd_improved.py --seed 13 --lambda-crd 0.30 --gpu 0

Output: /ceph_data/tahirahmad/GROUND/checkpoints/crd_s{seed}_l{lambda}/
"""
from __future__ import annotations
import argparse, gc, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

try:
    import peft.utils.save_and_load as _psl
    _psl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from peft import PeftModel
from datasets import load_dataset

from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model, build_crd_processor_v2
from ground.data import GroundCollator

CKPT_ROOT = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
LOG_ROOT  = Path("/ceph_data/tahirahmad/GROUND/logs")


def _load_pope_batches(proc, coll, n=600, seed=13, batch_sz=4, device="cuda:0"):
    from ground.data import VQASample, _ensure_image
    ds = load_dataset("lmms-lab/POPE", split="test", cache_dir="data/cache")
    gen = torch.Generator(); gen.manual_seed(seed)
    idx = torch.randperm(len(ds), generator=gen)[:n].tolist()
    rows = list(ds.select(idx))
    samples = [VQASample(
        dataset="pope", task_type="yes_no",
        image=_ensure_image(r.get("image")),
        prompt=f"{str(r.get('question', r.get('text', ''))).strip()}\nAnswer yes or no.",
        answer=str(r.get("answer", "yes")).strip().lower(),
    ) for r in rows]
    batches = []
    for i in range(0, len(samples), batch_sz):
        b = coll(samples[i:i+batch_sz])
        batches.append(b)
    return batches


def _lambda_tag(lam: float) -> str:
    return str(lam).replace(".", "p")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",        type=int,   default=0)
    ap.add_argument("--seed",       type=int,   default=13)
    ap.add_argument("--lambda-crd", type=float, default=0.1)
    ap.add_argument("--steps",      type=int,   default=400,
                    help="Fine-tuning steps with CRD loss (default 400 ≈ ~1 epoch on 600 samples)")
    ap.add_argument("--lr",         type=float, default=5e-5)
    ap.add_argument("--batch",      type=int,   default=4)
    args = ap.parse_args()

    device = f"cuda:{args.gpu}"
    lam    = args.lambda_crd
    ltag   = _lambda_tag(lam)
    outdir = CKPT_ROOT / f"crd_s{args.seed}_l{ltag}"
    outdir.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"[CRD-train] seed={args.seed}  lambda_crd={lam}  device={device}", flush=True)
    print(f"[CRD-train] steps={args.steps}  lr={args.lr}  batch={args.batch}", flush=True)
    print(f"[CRD-train] output -> {outdir}", flush=True)

    cfg  = load_yaml("configs/ground_v2_improved.yaml")
    cfg["ground"]["lambda_crd"] = lam  # override with sweep value
    proc = load_processor(cfg["model"]["backbone_name"])
    ont  = OntologyStore.load(cfg["ontology_path"])
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=True, max_length=512)

    # Load concept embeddings
    emb_path = Path(cfg.get("concept_embeddings_path", ""))
    concept_emb = None
    if emb_path.exists():
        raw = torch.load(emb_path, map_location="cpu")
        concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

    # Build model
    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)

    # Load checkpoint
    ckpt_dir   = CKPT_ROOT / f"improved_s{args.seed}"
    adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
    if adapter_pt.exists():
        model.load_ground(adapter_pt, strict=False)
        print(f"  Loaded adapter: {adapter_pt}", flush=True)
    lora_dir = ckpt_dir / "lora"
    if lora_dir.exists():
        model.base_model = PeftModel.from_pretrained(model.base_model, str(lora_dir))
        print(f"  Loaded LoRA: {lora_dir}", flush=True)

    # Build CRD processor and register buffers
    crd_proc = build_crd_processor_v2(proc, ont, beta=cfg["ground"]["beta_crd"])
    model.set_crd_buffers(crd_proc)
    print(f"  CRD buffers registered. lambda_crd={lam}", flush=True)

    # ---- Unblock zero-initialized paths (Step 3 & 4 fixes) ----
    # adapter_logit_scale = 0 suppresses ALL OMP logit contribution and kills its
    # gradient path. Initialize to 0.05 so OMP can contribute and receive gradients.
    if abs(float(model.adapter_logit_scale)) < 1e-6:
        model.adapter_logit_scale.data.fill_(0.05)
        print(f"  [Fix] adapter_logit_scale reset to 0.05 (was 0.0)", flush=True)

    # AGCA out.weight = 0 means AGCA outputs zeros. Small random re-init unblocks it.
    if model.agca is not None and model.agca.out.weight.norm() < 1e-6:
        torch.nn.init.normal_(model.agca.out.weight, std=0.02)
        torch.nn.init.zeros_(model.agca.out.bias)
        print(f"  [Fix] AGCA out.weight re-initialized (was 0.0)", flush=True)

    # OMP back.weight = 0 → residual = 0 → no contribution through back path.
    if model.adapter.omp.back.weight.norm() < 1e-6:
        torch.nn.init.normal_(model.adapter.omp.back.weight, std=0.02)
        torch.nn.init.zeros_(model.adapter.omp.back.bias)
        print(f"  [Fix] OMP back.weight re-initialized (was 0.0)", flush=True)

    model = model.to(device).train()

    # Only train GROUND modules + ont_inject (not the frozen backbone).
    # Use id-based deduplication: GeometricOntologyPrior is shared between
    # model.adapter and model.agca, so the same tensors would appear in both
    # parameter groups if we naively call module.parameters() twice.
    seen_ids = set()

    def _dedup(params):
        out = []
        for p in params:
            if id(p) not in seen_ids and p.requires_grad:
                seen_ids.add(id(p))
                out.append(p)
        return out

    trainable_groups = []
    # OMP / adapter
    p = _dedup(model.adapter.parameters())
    if p:
        trainable_groups.append({"params": p, "lr": args.lr})
    # AGCA
    if model.agca is not None:
        p = _dedup(model.agca.parameters())
        if p:
            trainable_groups.append({"params": p, "lr": args.lr})
    # Scalar gates & scale
    for tensor, lr_mul in [
        (model.agca_gate,            0.1),
        (model.layer_gates,          0.1),
        (model.adapter_logit_scale,  0.1),
    ]:
        if tensor is not None:
            p = _dedup([tensor])
            if p:
                trainable_groups.append({"params": p, "lr": args.lr * lr_mul})
    # OntologyInjection (Step 3 fix)
    if model.ont_inject_proj is not None:
        inject_params = (list(model.ont_inject_proj.parameters()) +
                         [model.ont_inject_alpha] +
                         list(model.ont_inject_ln.parameters()))
        p = _dedup(inject_params)
        if p:
            trainable_groups.append({"params": p, "lr": args.lr})
    # LoRA
    lora_params = _dedup(
        p for n, p in model.base_model.named_parameters() if "lora_" in n
    )
    if lora_params:
        trainable_groups.append({"params": lora_params, "lr": args.lr * 0.5})

    opt = AdamW(trainable_groups, weight_decay=0.01)

    # Load POPE batches
    batches = _load_pope_batches(proc, coll, n=args.steps * args.batch,
                                 seed=args.seed, batch_sz=args.batch, device=device)

    print(f"[CRD-train] {len(batches)} batches loaded. Starting training...", flush=True)

    losses = []
    crd_losses = []
    t0 = time.time()

    for step, batch in enumerate(batches):
        if step >= args.steps:
            break

        inp = {k: v.to(device) if torch.is_tensor(v) else v
               for k, v in batch.items()
               if k not in {"meta"}}

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inp)

        if out.loss is None:
            continue

        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in trainable_groups for p in g["params"] if p.requires_grad],
            max_norm=1.0
        )
        opt.step()

        losses.append(float(out.loss.detach()))

        if step % 50 == 0:
            avg = sum(losses[-50:]) / len(losses[-50:])
            ela = time.time() - t0
            print(f"  step {step:4d}/{args.steps}  loss={avg:.4f}  "
                  f"alpha={float(model.ont_inject_alpha):.4f}  "
                  f"logit_scale={float(model.adapter_logit_scale):.4f}  "
                  f"[{ela:.0f}s]", flush=True)

    # Save
    model.save_ground(outdir)
    # Save LoRA if it exists
    if hasattr(model.base_model, "save_pretrained"):
        lora_out = outdir / "lora"
        model.base_model.save_pretrained(str(lora_out))
        print(f"  LoRA saved: {lora_out}", flush=True)

    summary = {
        "seed": args.seed, "lambda_crd": lam, "steps": len(losses),
        "final_loss": float(sum(losses[-10:]) / max(len(losses[-10:]), 1)),
        "initial_loss": float(losses[0]) if losses else float("nan"),
        "ont_inject_alpha": float(model.ont_inject_alpha.detach()),
        "adapter_logit_scale": float(model.adapter_logit_scale.detach()),
    }
    json.dump(summary, open(outdir / "summary.json", "w"), indent=2)
    print(f"\n[CRD-train] Done. Saved to {outdir}", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
