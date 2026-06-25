from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch
from torch.optim import AdamW
from tqdm.auto import tqdm

from .data import GroundCollator, build_dataloader, build_datasets
from .ontology import OntologyStore
from .utils import count_parameters, rank0_print, set_seed
from .vlm import build_ground_model, load_processor


def linear_warmup_cosine(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * max(step, 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_geometry_prior(config: Dict[str, Any], ontology: OntologyStore, seed: int = 13) -> None:
    from .modules import GeometricOntologyPrior

    set_seed(seed)
    out_path = Path(config["geometry_checkpoint"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prior = GeometricOntologyPrior(
        num_concepts=len(ontology.concepts),
        num_roles=max(1, len(ontology.roles)),
        d_e=int(config["ground"].get("d_e", 64)),
        d_h=int(config["ground"].get("d_h", 64)),
        tau_box=float(config["ground"].get("tau_box", 0.5)),
        cone_K=float(config["ground"].get("cone_K", 0.1)),
    )
    # Run on GPU when available — the prior is tiny but the per-step axiom losses over
    # thousands of pairs are ~100x faster on GPU (CPU was ~8 s/it -> hours).
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior = prior.to(device)
    ax = {k: v.to(device) for k, v in ontology.axiom_tensors().items()}
    opt = AdamW(prior.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = 500 if config.get("run_mode") == "small" else 2000
    pbar = tqdm(range(steps), disable=not True, desc="geometry")
    for step in pbar:
        opt.zero_grad(set_to_none=True)
        losses = prior.axiom_losses(ax)
        loss = losses["subsumption"] + losses["disjointness"] + 0.5 * losses["role"] + 0.5 * losses["cone"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            pbar.set_postfix({k: f"{float(v.detach()):.4f}" for k, v in losses.items()})
    cpu_state = {k: v.detach().cpu() for k, v in prior.state_dict().items()}
    torch.save({"prior": cpu_state, "concepts": ontology.concepts, "roles": ontology.roles}, out_path)
    rank0_print(f"Saved geometry to {out_path}")


def train_ground(config: Dict[str, Any], seed: int) -> None:
    try:
        from accelerate import Accelerator
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Install accelerate to train GROUND") from exc

    import datetime, os
    # Extend NCCL timeout to 2 hours to handle large batches / slow GQA samples.
    os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "7200")
    os.environ.setdefault("NCCL_TIMEOUT", "7200")

    set_seed(seed, deterministic=bool(config.get("training", {}).get("deterministic", False)))
    accelerator = Accelerator(
        gradient_accumulation_steps=int(config.get("training", {}).get("gradient_accumulation_steps", 1)),
        mixed_precision=str(config.get("training", {}).get("mixed_precision", "bf16")),
    )
    ontology = OntologyStore.load(config["ontology_path"])
    processor = load_processor(config["model"]["backbone_name"], trust_remote_code=bool(config["model"].get("trust_remote_code", True)))
    dataset = build_datasets(config, split_kind="train")
    _maxlen = config.get("training", {}).get("max_seq_length")
    collator = GroundCollator(processor, model_type=config["model"].get("backbone_type", "auto"), train=True,
                              max_length=int(_maxlen) if _maxlen else None)
    dataloader = build_dataloader(dataset, collator, config, split_kind="train")
    model = build_ground_model(config, ontology, processor)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters. Check LoRA and GROUND adapter config.")
    opt = AdamW(params, lr=float(config["training"].get("learning_rate", 1e-4)), weight_decay=float(config["training"].get("weight_decay", 0.01)))
    epochs = int(config["training"].get("epochs", 1))
    max_steps_cfg = config["training"].get("max_steps")
    total_steps = int(max_steps_cfg) if max_steps_cfg else max(1, math.ceil(len(dataloader) * epochs / accelerator.gradient_accumulation_steps))
    warmup_steps = int(total_steps * float(config["training"].get("warmup_ratio", 0.03)))
    model, opt, dataloader = accelerator.prepare(model, opt, dataloader)
    rank0_print("Parameter counts:", count_parameters(accelerator.unwrap_model(model)))
    global_step = 0
    log_every = int(config["training"].get("log_every", 20))
    save_every = int(config["training"].get("save_every_steps", 1000))
    base_lr = float(config["training"].get("learning_rate", 1e-4))
    output_dir = Path(config["output_dir"]) / "checkpoints" / f"seed_{seed}"
    for epoch in range(epochs):
        pbar = tqdm(dataloader, disable=not accelerator.is_local_main_process, desc=f"train seed={seed} epoch={epoch}")
        lr = base_lr  # initialise so set_postfix never fails before first sync
        for batch in pbar:
            # Retry loop: handles OOM by clearing cache and retrying the same batch.
            _oom_retries = 0
            _skip = False
            _loss = None
            while True:
                try:
                    with accelerator.accumulate(model):
                        out = model(**batch)
                        loss = out.loss
                        if loss is None or not torch.isfinite(loss):
                            rank0_print(f"[WARN] Non-finite loss at step {global_step}, skipping")
                            opt.zero_grad(set_to_none=True)
                            _skip = True
                            break
                        accelerator.backward(loss)
                        # Optimizer step lives inside accumulate so grad-accum works correctly.
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(params, float(config["training"].get("max_grad_norm", 1.0)))
                        lr = linear_warmup_cosine(global_step, total_steps, warmup_steps, base_lr)
                        for group in opt.param_groups:
                            group["lr"] = lr
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        _loss = loss
                    break  # success
                except torch.OutOfMemoryError:
                    _oom_retries += 1
                    rank0_print(f"[OOM] step={global_step} retry={_oom_retries}, freeing cache, retry in 30s...")
                    opt.zero_grad(set_to_none=True)
                    import gc as _gc, time as _time
                    _gc.collect()
                    torch.cuda.empty_cache()
                    _time.sleep(30)
                    if _oom_retries > 10:
                        rank0_print("[OOM] Too many retries, skipping batch.")
                        _skip = True
                        break
            if _skip:
                continue
            if accelerator.sync_gradients:
                global_step += 1
                if global_step % log_every == 0 and _loss is not None:
                    pbar.set_postfix({"loss": f"{float(_loss.detach()):.4f}", "lr": f"{lr:.2e}"})
                if save_every and global_step % save_every == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        unwrap = accelerator.unwrap_model(model)
                        unwrap.save_ground(output_dir / f"step_{global_step}")
                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrap = accelerator.unwrap_model(model)
        unwrap.save_ground(output_dir / "final")
        # Save LoRA/base adapter when available.
        try:
            unwrap.base_model.save_pretrained(output_dir / "peft_or_base")
            processor.save_pretrained(output_dir / "processor")
        except Exception as exc:
            rank0_print(f"[WARN] save_pretrained failed: {exc}")
        rank0_print(f"Saved final checkpoint to {output_dir}")
