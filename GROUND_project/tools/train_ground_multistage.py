#!/usr/bin/env python3
"""GROUND v2 Multi-Stage Training — Part 8.

6-stage curriculum:
  Stage 1 : Geometry prior  (train box/cone embeddings from axioms, no LLM)
  Stage 2 : Concept head    (frozen backbone + prior, train ConceptPredictionHead)
  Stage 3 : OMP             (frozen backbone + concept head, train adapter/OMP)
  Stage 4 : AGCA            (frozen backbone + OMP, train AGCALayerV2)
  Stage 5 : CRD calibration (evaluate CRD beta sweep; train learnable beta)
  Stage 6 : Joint E2E       (all modules + LoRA unfrozen, full fine-tuning)

Usage:
    torchrun --nproc_per_node=2 tools/train_ground_multistage.py \\
        --config configs/ground_v2_improved.yaml \\
        --seed 13 \\
        --stage all          # or 1,2,3,4,5,6

GPU safety: only runs on GPUs 5,6,7,8,9 (CUDA_VISIBLE_DEVICES must be set externally).

Output: /ceph_data/tahirahmad/GROUND/checkpoints/multistage_s{seed}/stage_{N}/
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import yaml

# ---------------------------------------------------------------------------
# Resolve output dir (ceph preferred, local fallback)
# ---------------------------------------------------------------------------
_CEPH = Path("/ceph_data/tahirahmad/GROUND")
_LOCAL = Path("outputs/ground_v2_improved")

def resolve_outdir() -> Path:
    try:
        test = _CEPH / ".write_test"
        test.touch(); test.unlink()
        return _CEPH
    except Exception:
        return _LOCAL


# ---------------------------------------------------------------------------
# DDP setup / teardown
# ---------------------------------------------------------------------------

def setup_ddp():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return local_rank


def teardown_ddp():
    dist.destroy_process_group()


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def rank0(msg: str):
    if is_main():
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Freeze helpers
# ---------------------------------------------------------------------------

def freeze_all(model: nn.Module):
    for p in model.parameters():
        p.requires_grad_(False)


def unfreeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(True)


def trainable_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Stage 1: Geometry Prior
# ---------------------------------------------------------------------------

def stage1_geometry(config: dict, outdir: Path, seed: int):
    rank0("\n[Stage 1] Training geometry prior...")
    from ground.trainer import train_geometry_prior
    from ground.ontology import OntologyStore
    from ground.utils import set_seed
    set_seed(seed)
    ontology = OntologyStore.load(config["ontology_path"])
    s1_dir = outdir / "stage_1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(config)
    cfg["geometry_checkpoint"] = str(s1_dir / "geometry.pt")
    cfg["run_mode"] = "table2"
    train_geometry_prior(cfg, ontology, seed=seed)
    rank0(f"[Stage 1] Saved → {s1_dir}/geometry.pt")
    return s1_dir / "geometry.pt"


# ---------------------------------------------------------------------------
# Stage 2: Concept Head
# ---------------------------------------------------------------------------

def stage2_concept_head(config: dict, outdir: Path, seed: int, geometry_ckpt: Path,
                        local_rank: int):
    rank0("\n[Stage 2] Training concept prediction head...")
    from ground.vlm_v2 import build_ground_v2_model
    from ground.ontology import OntologyStore
    from ground.data import build_datasets, GroundCollator
    from ground.vlm import load_processor
    from ground.utils import set_seed

    set_seed(seed)
    s2_dir = outdir / "stage_2"
    s2_dir.mkdir(parents=True, exist_ok=True)

    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"],
                               trust_remote_code=config["model"].get("trust_remote_code", True))

    # Load concept embeddings (file is a dict with keys 'concepts'/'embeddings')
    emb_path = Path(config.get("concept_embeddings_path", ""))
    if emb_path.exists():
        _raw = torch.load(emb_path, map_location="cpu")
        concept_emb = _raw["embeddings"] if isinstance(_raw, dict) else _raw
    else:
        concept_emb = None

    # Enable concept head in config
    cfg = dict(config)
    cfg["ground"] = dict(config.get("ground", {}))
    cfg["ground"]["enable_concept_head"] = True
    cfg["ground"]["lambda_concept"] = config["ground"].get("lambda_concept", 0.1)

    model = build_ground_v2_model(cfg, ontology, processor, concept_embeddings=concept_emb)

    # Load geometry checkpoint
    if geometry_ckpt.exists():
        blob = torch.load(geometry_ckpt, map_location="cpu")
        model.prior.load_state_dict(blob.get("prior", {}), strict=False)
        rank0(f"  Loaded geometry from {geometry_ckpt}")

    # Stage 2: only train concept head; freeze everything else
    freeze_all(model)
    if model.concept_head is not None:
        unfreeze(model.concept_head)

    rank0(f"  Trainable params: {trainable_count(model):,}")

    model = model.cuda(local_rank)
    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        model._set_static_graph()

    # Data
    dataset_train = build_datasets(cfg, split_kind="train")
    sampler = DistributedSampler(dataset_train, shuffle=True) if dist.is_initialized() else None
    collator = GroundCollator(processor,
                              model_type=cfg["model"].get("backbone_type", "auto"),
                              train=True)
    loader = DataLoader(
        dataset_train,
        batch_size=cfg.get("trainer", {}).get("per_device_train_batch_size", 2),
        sampler=sampler,
        shuffle=(sampler is None),
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    lr = 1e-3
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    n_epochs = 2
    total_steps = n_epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    best_loss = float("inf")
    for epoch in range(n_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        for step, batch in enumerate(loader):
            batch = {k: v.cuda(local_rank) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(**batch)
            loss = out.loss
            if loss is None or not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            scheduler.step()
            epoch_loss += loss.item()
            if step % 50 == 0:
                rank0(f"  [S2 ep{epoch} step{step}] loss={loss.item():.4f}")

        avg = epoch_loss / max(len(loader), 1)
        rank0(f"  [Stage 2 Epoch {epoch}] avg_loss={avg:.4f}")
        if is_main() and avg < best_loss:
            best_loss = avg
            m = model.module if hasattr(model, "module") else model
            if m.concept_head is not None:
                torch.save(m.concept_head.state_dict(), s2_dir / "concept_head.pt")
                rank0(f"  Saved concept head → {s2_dir}/concept_head.pt")

    return s2_dir / "concept_head.pt"


# ---------------------------------------------------------------------------
# Stage 3: OMP / Adapter
# ---------------------------------------------------------------------------

def stage3_omp(config: dict, outdir: Path, seed: int, prev_ckpts: dict, local_rank: int):
    rank0("\n[Stage 3] Training OMP / adapter layers...")
    from ground.vlm_v2 import build_ground_v2_model
    from ground.ontology import OntologyStore
    from ground.data import build_datasets, GroundCollator
    from ground.vlm import load_processor
    from ground.utils import set_seed

    set_seed(seed)
    s3_dir = outdir / "stage_3"
    s3_dir.mkdir(parents=True, exist_ok=True)

    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"],
                               trust_remote_code=config["model"].get("trust_remote_code", True))
    emb_path = Path(config.get("concept_embeddings_path", ""))
    if emb_path.exists():
        _raw = torch.load(emb_path, map_location="cpu")
        concept_emb = _raw["embeddings"] if isinstance(_raw, dict) else _raw
    else:
        concept_emb = None

    cfg = dict(config)
    cfg["ground"] = dict(config.get("ground", {}))
    cfg["ground"]["enable_concept_head"] = True

    model = build_ground_v2_model(cfg, ontology, processor, concept_embeddings=concept_emb)

    # Load previous stage checkpoints
    if "geometry" in prev_ckpts and prev_ckpts["geometry"].exists():
        blob = torch.load(prev_ckpts["geometry"], map_location="cpu")
        model.prior.load_state_dict(blob.get("prior", {}), strict=False)
    if "concept_head" in prev_ckpts and prev_ckpts["concept_head"].exists():
        if model.concept_head is not None:
            model.concept_head.load_state_dict(
                torch.load(prev_ckpts["concept_head"], map_location="cpu"), strict=False
            )

    # Stage 3: train OMP adapter + layer_gates; freeze backbone + concept head
    freeze_all(model)
    unfreeze(model.adapter)
    if model.layer_gates is not None:
        model.layer_gates.requires_grad_(True)
    model.adapter_logit_scale.requires_grad_(True)

    rank0(f"  Trainable params: {trainable_count(model):,}")
    model = model.cuda(local_rank)
    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        model._set_static_graph()

    dataset_train = build_datasets(cfg, split_kind="train")
    sampler = DistributedSampler(dataset_train, shuffle=True) if dist.is_initialized() else None
    collator = GroundCollator(processor,
                              model_type=cfg["model"].get("backbone_type", "auto"), train=True)
    loader = DataLoader(dataset_train, batch_size=2, sampler=sampler,
                        shuffle=(sampler is None), collate_fn=collator,
                        num_workers=2, pin_memory=True)

    lr = float(config.get("trainer", {}).get("learning_rate", 2e-4))
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    n_epochs = int(config.get("trainer", {}).get("num_train_epochs", 3))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs * len(loader))

    for epoch in range(n_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        for step, batch in enumerate(loader):
            batch = {k: v.cuda(local_rank) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(**batch)
            loss = out.loss
            if loss is None or not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            scheduler.step()
            if step % 100 == 0:
                rank0(f"  [S3 ep{epoch} step{step}] loss={loss.item():.4f}")

        if is_main():
            m = model.module if hasattr(model, "module") else model
            m.save_ground(s3_dir)
            rank0(f"  [Stage 3 Epoch {epoch}] Saved → {s3_dir}/")

    return s3_dir


# ---------------------------------------------------------------------------
# Stage 4: AGCA
# ---------------------------------------------------------------------------

def stage4_agca(config: dict, outdir: Path, seed: int, s3_dir: Path, local_rank: int):
    rank0("\n[Stage 4] Training AGCA v2...")
    from ground.vlm_v2 import build_ground_v2_model
    from ground.ontology import OntologyStore
    from ground.data import build_datasets, GroundCollator
    from ground.vlm import load_processor
    from ground.utils import set_seed

    set_seed(seed)
    s4_dir = outdir / "stage_4"
    s4_dir.mkdir(parents=True, exist_ok=True)

    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"],
                               trust_remote_code=config["model"].get("trust_remote_code", True))
    emb_path = Path(config.get("concept_embeddings_path", ""))
    if emb_path.exists():
        _raw = torch.load(emb_path, map_location="cpu")
        concept_emb = _raw["embeddings"] if isinstance(_raw, dict) else _raw
    else:
        concept_emb = None

    cfg = dict(config)
    cfg["ground"] = dict(config.get("ground", {}))
    cfg["ground"]["enable_concept_head"] = True

    model = build_ground_v2_model(cfg, ontology, processor, concept_embeddings=concept_emb)
    prev = s3_dir / "ground_v2_adapter.pt"
    if prev.exists():
        model.load_ground(prev, strict=False)
        rank0(f"  Loaded Stage 3 checkpoint from {prev}")

    # Stage 4: train AGCA + agca_gate; freeze everything else
    freeze_all(model)
    if model.agca is not None:
        unfreeze(model.agca)
        model.agca_gate.requires_grad_(True)

    rank0(f"  Trainable params: {trainable_count(model):,}")
    model = model.cuda(local_rank)
    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        model._set_static_graph()

    dataset_train = build_datasets(cfg, split_kind="train")
    sampler = DistributedSampler(dataset_train, shuffle=True) if dist.is_initialized() else None
    collator = GroundCollator(processor,
                              model_type=cfg["model"].get("backbone_type", "auto"), train=True)
    loader = DataLoader(dataset_train, batch_size=2, sampler=sampler,
                        shuffle=(sampler is None), collate_fn=collator,
                        num_workers=2, pin_memory=True)

    lr = 5e-4
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    n_epochs = 2
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs * len(loader))

    for epoch in range(n_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        for step, batch in enumerate(loader):
            batch = {k: v.cuda(local_rank) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(**batch)
            loss = out.loss
            if loss is None or not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            scheduler.step()
            if step % 100 == 0:
                rank0(f"  [S4 ep{epoch} step{step}] loss={loss.item():.4f}")

        if is_main():
            m = model.module if hasattr(model, "module") else model
            m.save_ground(s4_dir)
            rank0(f"  [Stage 4 Epoch {epoch}] Saved → {s4_dir}/")

    return s4_dir


# ---------------------------------------------------------------------------
# Stage 5: CRD — train learnable beta
# ---------------------------------------------------------------------------

def stage5_crd(config: dict, outdir: Path, seed: int, s4_dir: Path, local_rank: int):
    rank0("\n[Stage 5] Training learnable CRD beta...")
    from ground.vlm_v2 import build_ground_v2_model
    from ground.crd_v2 import HybridCRDProcessor
    from ground.ontology import OntologyStore
    from ground.data import build_datasets, GroundCollator
    from ground.vlm import load_processor
    from ground.utils import set_seed

    set_seed(seed)
    s5_dir = outdir / "stage_5"
    s5_dir.mkdir(parents=True, exist_ok=True)

    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"],
                               trust_remote_code=config["model"].get("trust_remote_code", True))
    emb_path = Path(config.get("concept_embeddings_path", ""))
    if emb_path.exists():
        _raw = torch.load(emb_path, map_location="cpu")
        concept_emb = _raw["embeddings"] if isinstance(_raw, dict) else _raw
    else:
        concept_emb = None
    cfg = dict(config)

    model = build_ground_v2_model(cfg, ontology, processor, concept_embeddings=concept_emb)
    prev = s4_dir / "ground_v2_adapter.pt"
    if prev.exists():
        model.load_ground(prev, strict=False)
        rank0(f"  Loaded Stage 4 checkpoint from {prev}")

    # Build CRD processor with learnable beta
    tokenizer = getattr(processor, "tokenizer", processor)
    crd = HybridCRDProcessor.from_ontology(
        tokenizer, ontology,
        beta=float(config.get("ground", {}).get("beta_crd", 4.0)),
        tau=float(config.get("ground", {}).get("crd_tau", 0.8)),
        mode="hybrid",
        learnable=True,
    )

    # Stage 5: freeze all model; train only CRD log_beta
    freeze_all(model)
    model = model.cuda(local_rank)

    opt = torch.optim.AdamW(list(crd.parameters()), lr=1e-2)

    dataset_train = build_datasets(cfg, split_kind="train")
    sampler = DistributedSampler(dataset_train, shuffle=True) if dist.is_initialized() else None
    collator = GroundCollator(processor,
                              model_type=cfg["model"].get("backbone_type", "auto"), train=True)
    loader = DataLoader(dataset_train, batch_size=4, sampler=sampler,
                        shuffle=(sampler is None), collate_fn=collator, num_workers=2)

    n_epochs = 1
    for epoch in range(n_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.eval()
        for step, batch in enumerate(loader):
            batch = {k: v.cuda(local_rank) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            labels = batch.pop("labels", None)
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    out = model(**batch)
                log_probs = F.log_softmax(out.logits.float(), dim=-1)
            input_ids = batch.get("input_ids", out.logits.new_zeros(1, 1, dtype=torch.long))
            if labels is not None:
                crd_loss = crd.compute_crd_loss(log_probs, input_ids, labels)
                if torch.isfinite(crd_loss):
                    opt.zero_grad()
                    crd_loss.backward()
                    opt.step()
            if step % 100 == 0:
                rank0(f"  [S5 step{step}] CRD loss={crd_loss.item():.4f}  beta={float(crd.beta.item()):.3f}")

    if is_main():
        torch.save({"log_beta": crd.log_beta.detach().cpu(), "tau": crd.tau}, s5_dir / "crd.pt")
        rank0(f"  Saved CRD → {s5_dir}/crd.pt  (beta={float(crd.beta.item()):.3f})")

    return s5_dir


# ---------------------------------------------------------------------------
# Stage 6: Joint End-to-End Fine-Tuning
# ---------------------------------------------------------------------------

def stage6_joint(config: dict, outdir: Path, seed: int, prev_dirs: dict, local_rank: int):
    rank0("\n[Stage 6] Joint end-to-end fine-tuning...")
    from ground.vlm_v2 import build_ground_v2_model
    from ground.ontology import OntologyStore
    from ground.data import build_datasets, GroundCollator
    from ground.vlm import load_processor
    from ground.utils import set_seed

    set_seed(seed)
    s6_dir = outdir / "stage_6"
    s6_dir.mkdir(parents=True, exist_ok=True)

    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"],
                               trust_remote_code=config["model"].get("trust_remote_code", True))
    emb_path = Path(config.get("concept_embeddings_path", ""))
    if emb_path.exists():
        _raw = torch.load(emb_path, map_location="cpu")
        concept_emb = _raw["embeddings"] if isinstance(_raw, dict) else _raw
    else:
        concept_emb = None

    cfg = dict(config)
    cfg["ground"] = dict(config.get("ground", {}))
    cfg["ground"]["enable_concept_head"] = True
    # Lower KL weight in E2E stage (reduce forgetting pressure)
    cfg["ground"]["kl_weight"] = 0.05

    model = build_ground_v2_model(cfg, ontology, processor, concept_embeddings=concept_emb)

    # Load best checkpoint from stage 4 or 5
    for k in ("stage_5", "stage_4", "stage_3"):
        ckpt = prev_dirs.get(k)
        if ckpt is not None:
            gvpt = ckpt / "ground_v2_adapter.pt"
            if gvpt.exists():
                model.load_ground(gvpt, strict=False)
                rank0(f"  Loaded checkpoint from {gvpt}")
                break

    # Stage 6: unfreeze LoRA + all GROUND modules
    # Backbone non-LoRA layers remain frozen (peft manages this)
    # Only GROUND-specific params + LoRA adapters are trainable
    for name, p in model.named_parameters():
        if any(s in name for s in ["lora_", "adapter", "agca", "prior", "graph_module",
                                    "soft_router", "concept_proj", "concept_head",
                                    "layer_gates", "adapter_logit_scale", "agca_gate"]):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)

    rank0(f"  Trainable params: {trainable_count(model):,}")
    model = model.cuda(local_rank)
    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        model._set_static_graph()

    dataset_train = build_datasets(cfg, split_kind="train")
    sampler = DistributedSampler(dataset_train, shuffle=True) if dist.is_initialized() else None
    collator = GroundCollator(processor,
                              model_type=cfg["model"].get("backbone_type", "auto"), train=True)
    bs = int(cfg.get("trainer", {}).get("per_device_train_batch_size", 2))
    ga = int(cfg.get("trainer", {}).get("gradient_accumulation_steps", 8))
    loader = DataLoader(dataset_train, batch_size=bs, sampler=sampler,
                        shuffle=(sampler is None), collate_fn=collator,
                        num_workers=4, pin_memory=True)

    lr = float(cfg.get("trainer", {}).get("learning_rate", 2e-4)) * 0.3  # lower LR for E2E
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=0.01)
    n_epochs = int(cfg.get("trainer", {}).get("num_train_epochs", 5))
    total = n_epochs * math.ceil(len(loader) / ga)
    warmup = max(1, int(0.05 * total))

    def lr_lambda(step):
        if step < warmup:
            return step / max(warmup, 1)
        progress = (step - warmup) / max(total - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_loss = float("inf")
    global_step = 0
    for epoch in range(n_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            batch = {k: v.cuda(local_rank) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                out = model(**batch)
            loss = out.loss
            if loss is None or not torch.isfinite(loss):
                continue
            (loss / ga).backward()
            epoch_loss += loss.item()
            if (step + 1) % ga == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                if global_step % 50 == 0:
                    rank0(f"  [S6 ep{epoch} step{global_step}] loss={loss.item():.4f}")

        avg = epoch_loss / max(len(loader), 1)
        rank0(f"  [Stage 6 Epoch {epoch}] avg_loss={avg:.4f}")
        if is_main():
            m = model.module if hasattr(model, "module") else model
            m.save_ground(s6_dir)
            # Also save LoRA adapter separately
            from peft import get_peft_model_state_dict
            try:
                lora_state = get_peft_model_state_dict(m.base_model)
                torch.save(lora_state, s6_dir / "lora_adapter.pt")
            except Exception:
                pass
            if avg < best_loss:
                best_loss = avg
                m.save_ground(s6_dir / "best")
            rank0(f"  Saved → {s6_dir}/")

    return s6_dir


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ground_v2_improved.yaml")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--stage", default="all",
                    help="'all' or comma-separated list: 1,2,3,4,5,6")
    ap.add_argument("--outdir", default="")
    args = ap.parse_args()

    # DDP
    local_rank = 0
    if "LOCAL_RANK" in os.environ:
        local_rank = setup_ddp()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    outdir = Path(args.outdir) if args.outdir else resolve_outdir()
    outdir = outdir / "checkpoints" / f"multistage_s{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    stages = list(range(1, 7)) if args.stage == "all" else [int(x) for x in args.stage.split(",")]
    rank0(f"Running stages: {stages}  seed={args.seed}  outdir={outdir}")

    ckpts: dict = {}
    s3_dir = outdir / "stage_3"
    s4_dir = outdir / "stage_4"
    s5_dir = outdir / "stage_5"

    if 1 in stages:
        geo_pt = stage1_geometry(config, outdir, args.seed)
        ckpts["geometry"] = geo_pt
    else:
        ckpts["geometry"] = outdir / "stage_1" / "geometry.pt"

    if 2 in stages:
        ch_pt = stage2_concept_head(config, outdir, args.seed, ckpts["geometry"], local_rank)
        ckpts["concept_head"] = ch_pt
    else:
        ckpts["concept_head"] = outdir / "stage_2" / "concept_head.pt"

    if 3 in stages:
        s3_dir = stage3_omp(config, outdir, args.seed, ckpts, local_rank)

    if 4 in stages:
        s4_dir = stage4_agca(config, outdir, args.seed, s3_dir, local_rank)

    if 5 in stages:
        s5_dir = stage5_crd(config, outdir, args.seed, s4_dir, local_rank)

    if 6 in stages:
        stage6_joint(config, outdir, args.seed,
                     {"stage_5": s5_dir, "stage_4": s4_dir, "stage_3": s3_dir},
                     local_rank)

    rank0(f"\nAll done. Outputs under: {outdir}")
    if dist.is_initialized():
        teardown_ddp()


if __name__ == "__main__":
    main()
