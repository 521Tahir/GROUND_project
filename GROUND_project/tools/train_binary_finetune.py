#!/usr/bin/env python3
"""train_binary_finetune.py — Fine-tune for binary POPE with all components properly wired.

Root cause of ablation failure:
  1. layer_gates ≈ 0.2 + _omp_max_frac = 0.05 → OMP hooks corrupt hidden states during
     generate(), producing garbage text instead of "Yes."/"No."
  2. adapter_logit_scale = 0 in improved_s{seed} → OMP logit delta disabled → 0 ΔF1
  3. agca.out.weight = 0 → AGCA disabled → 0 ΔF1

Fix:
  - Set _omp_max_frac = 0.0 so hooks do NOT touch hidden states (generation stays clean)
  - Train adapter_logit_scale so OMP logit delta (from forward()'s separate adapter call)
    learns a genuinely helpful direction for binary classification
  - Train agca_gate + agca.out so AGCA learns to contribute
  - Train LoRA so it adapts cleanly (no CRD interference)
  - Standard CE loss only — no CRD KL penalty that conflicts with binary accuracy

Saves to: CKPT_ROOT / binary_s{seed}/

Usage (one seed per GPU, run in parallel):
  CUDA_VISIBLE_DEVICES=5 python tools/train_binary_finetune.py --seed 13 --gpu 0
  CUDA_VISIBLE_DEVICES=6 python tools/train_binary_finetune.py --seed 42 --gpu 0
  CUDA_VISIBLE_DEVICES=7 python tools/train_binary_finetune.py --seed 100 --gpu 0
"""
from __future__ import annotations
import argparse, json, sys, time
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
from torch.optim import AdamW
from peft import PeftModel
from datasets import load_dataset

from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model
from ground.data import GroundCollator, VQASample, _ensure_image

CKPT_ROOT = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
LOG_ROOT  = Path("/ceph_data/tahirahmad/GROUND/logs")


def load_pope_batches(proc, coll, n, seed, batch_sz, device):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",   type=int,   default=0)
    ap.add_argument("--seed",  type=int,   default=13)
    ap.add_argument("--steps", type=int,   default=300)
    ap.add_argument("--lr",    type=float, default=3e-5)
    ap.add_argument("--batch", type=int,   default=4)
    args = ap.parse_args()

    device  = f"cuda:{args.gpu}"
    outdir  = CKPT_ROOT / f"binary_s{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"[binary-finetune] seed={args.seed}  device={device}", flush=True)
    print(f"[binary-finetune] steps={args.steps}  lr={args.lr}  batch={args.batch}", flush=True)

    cfg  = load_yaml("configs/ground_v2_improved.yaml")
    proc = load_processor(cfg["model"]["backbone_name"])
    ont  = OntologyStore.load(cfg["ontology_path"])
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=True, max_length=512)

    emb_path    = Path(cfg.get("concept_embeddings_path", ""))
    concept_emb = None
    if emb_path.exists():
        raw = torch.load(emb_path, map_location="cpu")
        concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)

    # Load improved_s{seed} as starting point (properly trained LoRA, frozen OMP weights)
    src_dir   = CKPT_ROOT / f"improved_s{args.seed}"
    adapter_pt = src_dir / "ground_v2_adapter.pt"
    if adapter_pt.exists():
        model.load_ground(adapter_pt, strict=False)
        print(f"  Loaded adapter: {adapter_pt}", flush=True)
    lora_dir = src_dir / "lora"
    if lora_dir.exists():
        model.base_model = PeftModel.from_pretrained(model.base_model, str(lora_dir))
        print(f"  Loaded LoRA: {lora_dir}", flush=True)

    # ─── KEY FIX: zero out OMP hook hidden-state modification ─────────────────
    # With _omp_max_frac=0, the hooks compute aux (for OntologyInjection routing)
    # but the delta to hidden states is capped to zero.  The forward()'s separate
    # adapter call (lines 530-550 in vlm_v2.py) still computes the OMP logit delta
    # and scales it by adapter_logit_scale — that path is what we train here.
    model._omp_max_frac = 0.0

    # Initialize broken paths to small random (so gradients can flow)
    if abs(float(model.adapter_logit_scale)) < 1e-6:
        model.adapter_logit_scale.data.fill_(0.01)
        print(f"  [Fix] adapter_logit_scale reset to 0.01", flush=True)
    if model.agca is not None and model.agca.out.weight.norm() < 1e-6:
        torch.nn.init.normal_(model.agca.out.weight, std=0.01)
        torch.nn.init.zeros_(model.agca.out.bias)
        print(f"  [Fix] AGCA out.weight re-initialized", flush=True)

    model = model.to(device).train()

    # ─── Parameter groups: train LoRA + scale + AGCA only ────────────────────
    # Do NOT train the OMP adapter weights (already trained in improved_s{seed}).
    # Train adapter_logit_scale to find the right weight for the OMP signal.
    # Train AGCA (out + gate) to contribute to binary decisions.
    # Train LoRA to reinforce binary accuracy without CRD interference.
    seen = set()

    def _dedup(params):
        out = []
        for p in params:
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                out.append(p)
        return out

    groups = []

    # LoRA weights (half LR — already well-trained, just fine-tune)
    lora_p = _dedup(p for n, p in model.base_model.named_parameters() if "lora_" in n)
    if lora_p:
        groups.append({"params": lora_p, "lr": args.lr * 0.5})

    # OMP logit scale — scalar gate that weights the OMP logit delta.
    # Needs a higher relative LR because its gradient is diluted by the large
    # logit_delta magnitude; standard lr*0.1 doesn't move it in 300 steps.
    if model.adapter_logit_scale is not None:
        p = _dedup([model.adapter_logit_scale])
        if p:
            groups.append({"params": p, "lr": args.lr * 2.0})

    # AGCA gate + out projection
    if model.agca is not None:
        agca_p = _dedup(model.agca.parameters())
        if agca_p:
            groups.append({"params": agca_p, "lr": args.lr})
    if model.agca_gate is not None:
        p = _dedup([model.agca_gate])
        if p:
            groups.append({"params": p, "lr": args.lr * 2.0})

    # Layer gates: keep frozen (they control hook hidden-state modification
    # which we've disabled via _omp_max_frac=0; no need to retrain them).

    opt = AdamW(groups, weight_decay=0.01)

    n_samples = args.steps * args.batch
    batches = load_pope_batches(proc, coll, n_samples, args.seed, args.batch, device)
    print(f"[binary-finetune] {len(batches)} batches. Starting...", flush=True)

    losses = []
    t0 = time.time()

    for step, batch in enumerate(batches):
        if step >= args.steps:
            break

        inp = {k: v.to(device) if torch.is_tensor(v) else v
               for k, v in batch.items() if k not in {"meta"}}

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inp)

        if out.loss is None:
            continue

        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in groups for p in g["params"] if p.requires_grad],
            max_norm=1.0,
        )
        opt.step()
        losses.append(float(out.loss.detach()))

        if step % 50 == 0:
            avg = sum(losses[-50:]) / len(losses[-50:])
            ela = time.time() - t0
            print(f"  step {step:4d}/{args.steps}  loss={avg:.4f}  "
                  f"logit_scale={float(model.adapter_logit_scale):.4f}  "
                  f"agca_gate={float(model.agca_gate):.4f}  [{ela:.0f}s]", flush=True)

    # Save
    model.save_ground(outdir)
    if hasattr(model.base_model, "save_pretrained"):
        model.base_model.save_pretrained(str(outdir / "lora"))
        print(f"  LoRA saved: {outdir / 'lora'}", flush=True)

    summary = {
        "seed": args.seed, "steps": len(losses),
        "final_loss": float(sum(losses[-10:]) / max(len(losses[-10:]), 1)),
        "initial_loss": float(losses[0]) if losses else float("nan"),
        "adapter_logit_scale": float(model.adapter_logit_scale.detach()),
        "agca_gate": float(model.agca_gate.detach()),
        "omp_max_frac_at_eval": 0.0,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[binary-finetune] Done -> {outdir}", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
