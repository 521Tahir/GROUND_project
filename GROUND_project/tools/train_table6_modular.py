#!/usr/bin/env python3
"""train_table6_modular.py — Stage-8 modules-only training for Table 6.

Diagnostics (table6_diagnostics.md) proved the joint LoRA+modules recipe caps
module influence at ~1% of the hidden state (tanh(0.2)·5% cap) → logit KL vs
no-module = 0.0000 → any ablation is guaranteed zero-delta, and the 47M-param
LoRA absorbs all task signal (GPT Stage 8).

This trainer makes the modules carry the adaptation themselves:
  - Backbone = Qwen2.5-VL-7B + merged stage-3 LoRA, FROZEN. No new LoRA.
  - Trainable: OMP adapter, AGCA (+text router), per-layer gates, geometric
    prior, CRD log_beta.
  - Influence cap raised 5% → 30% (the expected live range), gates learnable.
  - Modules stay ACTIVE at inference (per the GROUND research proposal: OMP
    corrects hidden states, AGCA biases attention, CRD reshapes logits during
    decoding) — eval_t6_modular.py mirrors this graph.

Variants (train-time AND inference-time consistent ablation):
  full / no_omp / no_agca / no_crd

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/train_table6_modular.py \
      --variant full --seed 13

Outputs:
  /ceph_data/tahirahmad/GROUND/checkpoints/t6m_{variant}_s{seed}/ground_modules.pt
"""
from __future__ import annotations
import argparse, importlib.util, json, math, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
_spec = importlib.util.spec_from_file_location("tgi", _HERE / "train_ground_improved.py")
tgi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tgi)

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-t6mod")
except ImportError:
    pass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_CEPH = Path("/ceph_data/tahirahmad/GROUND")
IMG_TOK = 151655
CAP = 0.30            # max ‖Δh‖ as fraction of ‖h‖ (was 0.05 — dead zone)
GATE_INIT = 0.5       # tanh(0.5)≈0.46 — alive from step 1
VARIANTS = ["full", "no_omp", "no_agca", "no_crd", "eu_only", "hy_only"]
# eu_only / hy_only: all modules active, but the OMP product manifold is
# restricted to one geometry factor (train AND inference — set geometry_mask).
GEOMETRY_MASK = {"eu_only": "euclidean", "hy_only": "hyperbolic"}

_ctx: dict = {}


def build(variant: str, seed: int, device, base_kind: str = "raw"):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    import glob
    snaps = glob.glob(f"{Path.home()}/.cache/huggingface/hub/"
                      f"models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        snaps[0], dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": device})
    processor = AutoProcessor.from_pretrained(snaps[0], use_fast=True)
    # base_kind="raw": modules are the ONLY adaptation (Stage-8 protocol).
    # With a stage3-SFT backbone, training task loss saturates at ~0.02 and
    # modules receive no gradient signal (verified in pilot).
    s3 = Path("outputs/ground_v2_trained") / f"seed_{seed}" / "stage_3"
    if base_kind == "stage3" and s3.exists():
        base = PeftModel.from_pretrained(base, str(s3)).merge_and_unload()
        print("  stage_3 LoRA merged (frozen backbone)", flush=True)
    else:
        print("  RAW Qwen backbone (frozen; modules carry all adaptation)",
              flush=True)
    for p in base.parameters():
        p.requires_grad_(False)
    # Gradient checkpointing to fit activations; module params provide the
    # requires_grad inputs the checkpointer needs (hooks inject them).
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    from ground.ontology import OntologyStore
    from ground.modules import (GeometricOntologyPrior, GroundAdapter,
                                AGCALayerV2, ConceptRouter)
    ont = OntologyStore.load("data/ontology/ground_ontology_v2.json")
    H = base.config.hidden_size
    prior = GeometricOntologyPrior(num_concepts=len(ont.concepts),
                                   num_roles=max(1, len(ont.roles)),
                                   d_e=64, d_h=64, tau_box=0.5, cone_K=0.1
                                   ).to(device).to(torch.bfloat16)
    geo = Path("outputs/ground_v2/geometry/geometry.pt")
    if geo.exists():
        prior.load_state_dict(torch.load(geo, map_location="cpu"
                                         ).get("prior", {}), strict=False)
    adapter = GroundAdapter(H, prior, top_k=8, eta_omp=0.05,
                            multi_step=True, omp_steps=3
                            ).to(device).to(torch.bfloat16)
    agca = AGCALayerV2(H, prior, lambda_agca=0.5, method=1,
                       disjoint_threshold=0.2).to(device).to(torch.bfloat16)
    text_router = ConceptRouter(H, prior.num_concepts, top_k=8
                                ).to(device).to(torch.bfloat16)
    layer_gates = nn.Parameter(torch.full((8,), GATE_INIT,
                                          dtype=torch.bfloat16, device=device))
    agca_gate = nn.Parameter(torch.tensor(GATE_INIT, dtype=torch.bfloat16,
                                          device=device))

    crd = None
    if variant != "no_crd":
        from ground.crd_v2 import HybridCRDProcessor
        crd = HybridCRDProcessor.from_ontology(
            processor.tokenizer, ont, beta=4.0, tau=0.8, mode="soft",
            learnable=True, expand_closure=True, min_token_chars=3,
            strict_token_map=True)
        print(f"  CRD active (beta={float(crd.beta.item()):.2f})", flush=True)

    from ground.spin import _find_decoder_layers
    dec = _find_decoder_layers(base)
    n = len(dec)
    handles = []
    if variant != "no_omp":
        for gi, li in enumerate(range(n - 8, n)):
            handles.append(dec[li].register_forward_hook(_omp_hook(
                adapter, layer_gates, gi)))
        print("  OMP hooks on 8 layers (cap 30%)", flush=True)
    if variant != "no_agca":
        handles.append(dec[n - 9].register_forward_hook(_agca_hook(
            agca, agca_gate, text_router)))
        print(f"  AGCA hook on layer {n-9} (cap 30%)", flush=True)

    mods = dict(prior=prior, adapter=adapter, agca=agca,
                text_router=text_router, layer_gates=layer_gates,
                agca_gate=agca_gate, crd=crd, ontology=ont,
                axiom_tensors={k: v.to(device)
                               for k, v in ont.axiom_tensors().items()})
    return base, processor, mods


def _capped_add(hs, delta, gate, ratios_key=None):
    gate = torch.tanh(gate).to(hs.dtype)
    hn = hs.norm(dim=-1, keepdim=True)
    dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(CAP * hn / dn, max=1.0)
    eff = gate * delta * scale
    new_hs = hs + eff
    if ratios_key:
        r = float((eff.norm(dim=-1) / hn.squeeze(-1).clamp_min(1e-6)
                   ).mean().item())
        _ctx.setdefault(ratios_key, []).append(r)
    return new_hs


def _omp_hook(adapter, layer_gates, gi):
    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if hs is None or hs.dim() != 3:
            return output
        try:
            corrected, _ = adapter(hs)
            new_hs = _capped_add(hs, corrected - hs, layer_gates[gi],
                                 "omp_ratio")
            if not torch.isfinite(new_hs).all():
                return output
            return ((new_hs,) + tuple(output[1:])
                    if isinstance(output, tuple) else new_hs)
        except Exception:
            return output
    return hook


def _agca_hook(agca, agca_gate, text_router):
    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if hs is None or hs.dim() != 3:
            return output
        vm = _ctx.get("vis_mask")
        if vm is None or vm.shape[1] != hs.shape[1]:
            return output
        try:
            delta = torch.zeros_like(hs)
            for b in range(hs.shape[0]):
                vb = vm[b]
                if not bool(vb.any()) or bool(vb.all()):
                    continue
                vis = hs[b:b + 1, vb, :]
                pooled = hs[b:b + 1, ~vb, :].mean(dim=1, keepdim=True)
                ids, w, _ = text_router(pooled)
                attended = agca(hs[b:b + 1], vis, ids[:, 0, :], w[:, 0, :])
                tmask = ~vb
                delta[b:b + 1, tmask, :] = attended[:, tmask, :].to(delta.dtype)
            if not torch.isfinite(delta).all():
                return output
            new_hs = _capped_add(hs, delta, agca_gate, "agca_ratio")
            if not torch.isfinite(new_hs).all():
                return output
            return ((new_hs,) + tuple(output[1:])
                    if isinstance(output, tuple) else new_hs)
        except Exception:
            return output
    return hook


def forward_step(model, mods, batch, device):
    b = {}
    for k, v in batch.items():
        b[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    labels = b.pop("labels").to(device)
    b.pop("answer_texts", None); b.pop("question_texts", None)
    b.pop("datasets", None)
    _ctx["vis_mask"] = (b["input_ids"] == IMG_TOK)

    out = model(**b, return_dict=True)
    logits = out.logits
    sl = logits[..., :-1, :].contiguous()
    tl = labels[..., 1:].contiguous()
    task = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1),
                           ignore_index=-100)
    ld = {"task": float(task.item())}
    total = task

    try:
        ax = mods["prior"].axiom_losses(mods["axiom_tensors"])
        for key, w in [("subsumption", 0.10), ("disjointness", 0.20),
                       ("role", 0.05)]:
            al = ax[key].to(total.dtype)
            if torch.isfinite(al):
                total = total + w * al
                ld[key] = float(al.item())
    except Exception:
        pass

    crd = mods["crd"]
    if crd is not None:
        try:
            cl_sum, n = None, 0
            for bi in range(labels.shape[0]):
                valid = (labels[bi] != -100)
                if not bool(valid.any()):
                    continue
                pos = valid.nonzero().squeeze(-1)
                lp = F.log_softmax(logits[bi:bi + 1, pos, :].float(), dim=-1)
                cl = crd.compute_crd_loss(lp, b["input_ids"][bi:bi + 1],
                                          labels[bi:bi + 1, pos])
                cl_sum = cl if cl_sum is None else cl_sum + cl
                n += 1
            if n and cl_sum is not None and torch.isfinite(cl_sum):
                total = total + 0.10 * (cl_sum / n).to(total.dtype)
                ld["crd"] = float((cl_sum / n).item())
        except Exception:
            pass

    for k in ("omp_ratio", "agca_ratio"):
        if k in _ctx and _ctx[k]:
            ld[k] = sum(_ctx[k]) / len(_ctx[k])
            _ctx[k] = []
    if not torch.isfinite(total):
        total = task
    return total, ld


def save(mods, outdir: Path, variant: str):
    outdir.mkdir(parents=True, exist_ok=True)
    blob = {
        "variant": variant, "cap": CAP,
        "prior": mods["prior"].state_dict(),
        "adapter": mods["adapter"].state_dict(),
        "agca": mods["agca"].state_dict(),
        "text_router": mods["text_router"].state_dict(),
        "layer_gates": mods["layer_gates"].detach().cpu(),
        "agca_gate": mods["agca_gate"].detach().cpu(),
    }
    if mods["crd"] is not None and isinstance(mods["crd"].log_beta, torch.Tensor):
        blob["crd_log_beta"] = mods["crd"].log_beta.detach().cpu()
    torch.save(blob, outdir / "ground_modules.pt")
    print(f"  saved → {outdir/'ground_modules.pt'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--base", default="raw", choices=["raw", "stage3"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.max_train, args.epochs = 8, 1

    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    import random as _r; _r.seed(args.seed)

    print(f"\n{'='*60}\nT6 MODULAR (Stage-8) — variant={args.variant} "
          f"seed={args.seed} cap={CAP} lr={args.lr} epochs={args.epochs}"
          f"\n{'='*60}\n", flush=True)

    model, processor, mods = build(args.variant, args.seed, device,
                                   base_kind=args.base)
    if args.variant in GEOMETRY_MASK:
        mods["adapter"].omp.geometry_mask = GEOMETRY_MASK[args.variant]
        print(f"  [geometry] OMP product manifold restricted: "
              f"{GEOMETRY_MASK[args.variant]} only", flush=True)
    outdir = _CEPH / "checkpoints" / f"t6m_{args.variant}_s{args.seed}"

    dataset = tgi.GroundTrainDataset(seed=args.seed, max_per_ds=args.max_train)
    loader = DataLoader(dataset, batch_size=1, shuffle=True,
                        collate_fn=lambda b: tgi.collate_fn(b, processor, "cuda:0"),
                        num_workers=0)
    print(f"[Data] {len(dataset)} samples", flush=True)

    params = []
    params += list(mods["adapter"].parameters())
    params += list(mods["prior"].parameters())
    if args.variant != "no_agca":
        params += list(mods["agca"].parameters())
        params += list(mods["text_router"].parameters())
        params += [mods["agca_gate"]]
    if args.variant != "no_omp":
        params += [mods["layer_gates"]]
    if mods["crd"] is not None:
        params += list(mods["crd"].parameters())
    seen, uniq = set(), []
    for p in params:
        if id(p) not in seen and p.requires_grad:
            seen.add(id(p)); uniq.append(p)
    print(f"trainable module params: {sum(p.numel() for p in uniq):,}",
          flush=True)

    opt = torch.optim.AdamW(uniq, lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * math.ceil(len(loader) / args.grad_accum)
    warmup = max(10, int(0.05 * total_steps))

    def lr_l(step):
        if step < warmup:
            return step / max(warmup, 1)
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_l)

    gstep = 0
    for epoch in range(args.epochs):
        model.eval()   # backbone frozen; dropout in modules only
        for m in (mods["adapter"], mods["agca"]):
            m.train()
        eloss, sloss = 0.0, 0.0
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        for bi, batch in enumerate(loader):
            if batch is None:
                continue
            try:
                loss, ld = forward_step(model, mods, batch, device)
                (loss / args.grad_accum).backward()
            except torch.OutOfMemoryError:
                print(f"  [OOM step {bi}] skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                del batch
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"  [WARN step {bi}] {e}", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            sloss += loss.item(); eloss += loss.item()
            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(uniq, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
                gstep += 1
                if gstep % 20 == 0:
                    nb = 20 * args.grad_accum
                    print(f"  ep{epoch} step{gstep:4d} | loss={sloss/nb:.4f} "
                          f"| lr={opt.param_groups[0]['lr']:.2e} | "
                          f"{time.time()-t0:.0f}s", flush=True)
                    print("           [" + "  ".join(
                        f"{k}={v:.3f}" for k, v in ld.items()) + "]",
                        flush=True)
                    gates = torch.tanh(mods['layer_gates'].detach().float())
                    print(f"           [gates: omp={gates.mean():.3f} "
                          f"agca={float(torch.tanh(mods['agca_gate'].detach().float())):.3f}]",
                          flush=True)
                    sloss = 0.0; t0 = time.time()
        print(f"\n[Epoch {epoch}] avg_loss={eloss/max(len(loader),1):.4f}",
              flush=True)
        save(mods, outdir, args.variant)
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
