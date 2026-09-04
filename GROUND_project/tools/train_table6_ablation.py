#!/usr/bin/env python3
"""train_table6_ablation.py — Train-time ablation for Table 6.

Reuses the exact GROUND-v2-Impr. training pipeline (train_ground_improved.py:
Qwen2.5-VL-7B + merged stage_3 LoRA + fresh LoRA + GROUND modules) but fixes
two genuine wiring bugs so every module actually contributes during training:

  BUG 1: AGCA was constructed and optimised but never invoked in forward_step
         → wired here as a forward hook on decoder layer n-9, following the
         reference convention in vlm_v2._apply_agca (visual mask from
         <|image_pad|> tokens, pooled text-concept routing, gated delta on
         text positions with the same 5% norm cap used by the OMP hooks).
  BUG 2: The CRD training-loss block was a no-op (try/pass)
         → wired here via HybridCRDProcessor.compute_crd_loss on the answer
         positions only (memory-safe: log_softmax over ~answer-length slice,
         not the full sequence).

Variants (train-time ablation — module removed from TRAINING, eval identical):
  full     : OMP hooks + AGCA hook + CRD loss + concept head + axiom losses
  no_omp   : OMP hooks removed (adapter params excluded from optimiser)
  no_agca  : AGCA hook not installed (agca/text-router params excluded)
  no_crd   : CRD loss weight 0 (log_beta excluded)

Evaluation: identical to the Table-2 protocol (plain model.generate,
max_new_tokens=24, resolve_letter + relaxed match), restricted to
pope / scienceqa / muslr, 600 samples. Predictions are dumped to JSONL so
OCR/OVC can be computed with the ocr_v2 checks.

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/train_table6_ablation.py \
      --variant full --seed 13

Outputs:
  /ceph_data/tahirahmad/GROUND/checkpoints/t6_{variant}_s{seed}/   (lora/ + ground_v2_adapter.pt)
  /ceph_data/tahirahmad/GROUND/ablations/t6/{variant}_s{seed}.json
  /ceph_data/tahirahmad/GROUND/ablations/t6/preds_t6_{variant}_s{seed}.jsonl
"""
from __future__ import annotations
import argparse, importlib.util, json, math, os, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))

# Load the original training pipeline as a module (main() is __main__-guarded)
_spec = importlib.util.spec_from_file_location("tgi", _HERE / "train_ground_improved.py")
tgi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tgi)

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-t6abl")
except ImportError:
    pass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_CEPH   = Path("/ceph_data/tahirahmad/GROUND")
_ABLDIR = _CEPH / "ablations" / "t6"
IMG_TOK = 151655  # <|image_pad|> for Qwen2.5-VL (vlm_v2 default)

VARIANTS = ["full", "no_omp", "no_agca", "no_crd"]

# Shared context between forward_step and the AGCA hook.
_ctx: dict = {}


# ---------------------------------------------------------------------------
# AGCA forward hook (genuine wiring — BUG 1 fix)
# ---------------------------------------------------------------------------

def make_agca_hook(agca, agca_gate, text_router):
    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if hs is None or hs.dim() != 3:
            return output
        vm = _ctx.get("vis_mask")
        # Only active during training forward_step (vis_mask set + length match).
        # During generate() eval the hook is inert — matching the Table-2
        # protocol where the merged LoRA model is evaluated without modules.
        if vm is None or vm.shape[1] != hs.shape[1]:
            return output
        try:
            delta = torch.zeros_like(hs)
            for b in range(hs.shape[0]):
                vb = vm[b]
                if not bool(vb.any()) or bool(vb.all()):
                    continue
                visual = hs[b:b + 1, vb, :]
                text_full = hs[b:b + 1]
                # Pooled text-concept routing (vlm_v2 convention: [1, K])
                pooled = hs[b:b + 1, ~vb, :].mean(dim=1, keepdim=True)
                ids, w, _ = text_router(pooled)          # [1, 1, K]
                ids, w = ids[:, 0, :], w[:, 0, :]        # [1, K]
                attended = agca(text_full, visual, ids, w)
                tmask = ~vb
                delta[b:b + 1, tmask, :] = attended[:, tmask, :].to(delta.dtype)
            if not torch.isfinite(delta).all():
                return output
            gate = torch.tanh(agca_gate).to(hs.dtype)
            hn = hs.norm(dim=-1, keepdim=True)
            dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = torch.clamp(0.05 * hn / dn, max=1.0)
            new_hs = hs + gate * delta * scale
            if not torch.isfinite(new_hs).all():
                return output
            _ctx["agca_delta_norm"] = float(dn.mean().item())
            return (new_hs,) + tuple(output[1:]) if isinstance(output, tuple) else new_hs
        except Exception:
            return output
    return hook


# ---------------------------------------------------------------------------
# forward_step with CRD loss (BUG 2 fix) + vis_mask publication
# ---------------------------------------------------------------------------

def forward_step_v2(model, modules, batch, device, crd):
    prior = modules["prior"]
    ch    = modules["concept_head"]
    ax    = modules["axiom_tensors"]

    b = {}
    for k, v in batch.items():
        b[k] = v.to(device) if isinstance(v, torch.Tensor) else v

    labels         = b.pop("labels").to(device)
    answer_texts   = b.pop("answer_texts", [])
    question_texts = b.pop("question_texts", [])
    b.pop("datasets", None)

    # Publish visual mask for the AGCA hook
    _ctx["vis_mask"] = (b["input_ids"] == IMG_TOK)

    # NOTE: vis_mask must stay set through backward — gradient checkpointing
    # re-runs the decoder layers (and this hook) during recomputation, and the
    # hook must behave identically both times or checkpointing errors out.
    out = model(**b, output_hidden_states=True, return_dict=True)
    logits = out.logits
    hidden_states = out.hidden_states

    sl = logits[..., :-1, :].contiguous()
    tl = labels[..., 1:].contiguous()
    task_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=-100)

    loss_dict = {"task": float(task_loss.item())}
    total = tgi.LOSS_WEIGHTS["task"] * task_loss

    # Concept head loss (unchanged from original pipeline)
    if hidden_states is not None and len(hidden_states) > 0:
        hidden = hidden_states[-1].float()
        if answer_texts and ch is not None:
            valid_mask = (labels != -100)
            try:
                cl = ch.compute_loss(hidden, answer_texts, question_texts, mask=valid_mask)
                if torch.isfinite(cl):
                    total = total + tgi.LOSS_WEIGHTS["concept"] * cl.to(total.dtype)
                    loss_dict["concept"] = float(cl.item())
            except Exception:
                pass

    # Axiom losses (unchanged)
    try:
        ax_losses = prior.axiom_losses({k: v for k, v in ax.items()})
        for key in ("subsumption", "disjointness", "role"):
            al = ax_losses[key].to(total.dtype)
            if torch.isfinite(al):
                total = total + tgi.LOSS_WEIGHTS[key] * al
                loss_dict[key] = float(al.item())
    except Exception:
        pass

    # CRD differentiable loss — answer positions only (memory-safe)
    if crd is not None:
        try:
            cl_sum, n = None, 0
            for bi in range(labels.shape[0]):
                valid_b = (labels[bi] != -100)
                if not bool(valid_b.any()):
                    continue
                pos = valid_b.nonzero().squeeze(-1)
                lp = F.log_softmax(logits[bi:bi + 1, pos, :].float(), dim=-1)
                cl_b = crd.compute_crd_loss(lp, b["input_ids"][bi:bi + 1],
                                            labels[bi:bi + 1, pos])
                cl_sum = cl_b if cl_sum is None else cl_sum + cl_b
                n += 1
            if n and cl_sum is not None and torch.isfinite(cl_sum):
                cl = cl_sum / n
                total = total + tgi.LOSS_WEIGHTS["crd"] * cl.to(total.dtype)
                loss_dict["crd"] = float(cl.item())
        except Exception:
            pass

    if "agca_delta_norm" in _ctx:
        loss_dict["agca_dn"] = _ctx.pop("agca_delta_norm")

    if not torch.isfinite(total):
        total = task_loss
    return total, loss_dict


# ---------------------------------------------------------------------------
# Evaluation — Table-2 protocol, pope/scienceqa/muslr, dumps preds for OCR
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_and_dump(model, processor, seed: int, variant: str,
                      max_n: int, device_str: str) -> dict:
    import re, random
    from qwen_vl_utils import process_vision_info

    def norm(t):
        t = str(t).lower().strip()
        t = re.sub(r"[^\w\s]", " ", t)
        return " ".join(t.split())

    def yes_no(t):
        n = norm(t)
        return 1 if n.startswith("yes") or "yes" in n.split() else 0

    _LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    _CHOICE_RE = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)

    def resolve_letter(pred, prompt):
        m = _LETTER_RE.match(str(pred))
        if not m:
            return pred
        opts = {om.group(1).upper(): om.group(2).strip()
                for om in _CHOICE_RE.finditer(str(prompt))}
        return opts.get(m.group(1).upper(), pred)

    def is_correct(pred, gold, prompt, ds):
        if ds == "pope":
            return int(yes_no(pred) == yes_no(gold))
        pred_r = resolve_letter(pred, prompt)
        p, g = norm(pred_r), norm(gold)
        return int(p == g or (g and g in p) or (g and p in g))

    model.eval()
    _ctx["vis_mask"] = None   # ensure AGCA hook is inert during generate()
    results = {}
    _ABLDIR.mkdir(parents=True, exist_ok=True)
    preds_path = _ABLDIR / f"preds_t6_{variant}_s{seed}.jsonl"
    fout = open(preds_path, "w")

    for ds in ["pope", "scienceqa", "muslr"]:
        raw = tgi._try_load_dataset(ds, seed, max_n)
        if not raw:
            print(f"  [SKIP] {ds}: no data", flush=True)
            continue
        dataset = tgi.GroundTrainDataset.__new__(tgi.GroundTrainDataset)
        dataset.samples = []
        for r in raw:
            s = tgi.GroundTrainDataset._parse(dataset, r, ds)
            if s:
                dataset.samples.append(s)

        corrects, tp, fp, fn = [], 0, 0, 0
        t0 = time.time()
        for i, s in enumerate(dataset.samples[:max_n]):
            try:
                msgs = [{"role": "user", "content": [
                    {"type": "image", "image": s["image"]},
                    {"type": "text",  "text":  s["prompt"]},
                ]}]
                text = processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True)
                img_in, _ = process_vision_info(msgs)
                inputs = processor(text=[text], images=img_in,
                                   padding=True, return_tensors="pt").to(device_str)
                out = model.generate(**inputs, max_new_tokens=24,
                                     do_sample=False, use_cache=True)
                pred_ids = out[0, inputs["input_ids"].shape[1]:]
                pred = processor.tokenizer.decode(
                    pred_ids, skip_special_tokens=True).strip()
            except Exception:
                pred = ""
            c = is_correct(pred, s["answer"], s["prompt"], ds)
            corrects.append(c)
            if ds == "pope":
                py, gy = yes_no(pred), yes_no(s["answer"])
                if py == 1 and gy == 1: tp += 1
                elif py == 1 and gy == 0: fp += 1
                elif py == 0 and gy == 1: fn += 1
            fout.write(json.dumps({
                "method": f"t6_{variant}", "seed": seed, "dataset": ds,
                "sample_id": i, "prompt": s["prompt"], "answer": s["answer"],
                "prediction": pred,
            }, ensure_ascii=False) + "\n")
            fout.flush()
            if (i + 1) % 100 == 0:
                print(f"    [{ds}] {i+1}  acc={sum(corrects)/len(corrects)*100:.1f}%  "
                      f"({time.time()-t0:.0f}s)", flush=True)

        acc = sum(corrects) / max(len(corrects), 1) * 100
        results[ds] = round(acc, 1)
        if ds == "pope":
            prec = tp / max(tp + fp, 1)
            rec  = tp / max(tp + fn, 1)
            f1   = 2 * prec * rec / max(prec + rec, 1e-9) * 100
            results["pope_f1"] = round(f1, 1)
        print(f"  {ds:12s}: {acc:.1f}% ({sum(corrects)}/{len(corrects)})", flush=True)

    fout.close()
    print(f"  preds → {preds_path}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant",    required=True, choices=VARIANTS)
    ap.add_argument("--seed",       type=int, default=13)
    ap.add_argument("--epochs",     type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr",         type=float, default=2e-4)
    ap.add_argument("--max-train",  type=int, default=3000)
    ap.add_argument("--max-eval",   type=int, default=600)
    ap.add_argument("--eval-only",  action="store_true")
    ap.add_argument("--smoke",      action="store_true",
                    help="tiny run: 8 samples/ds, 1 epoch, eval 4/ds")
    args = ap.parse_args()

    if args.smoke:
        args.max_train, args.epochs, args.max_eval = 8, 1, 4

    variant = args.variant
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_str = "cuda:0"

    # Identical RNG state across variants → identical LoRA init & data order.
    torch.manual_seed(args.seed)
    import random as _rnd; _rnd.seed(args.seed)

    print(f"\n{'='*60}\nTable-6 train-time ablation — variant={variant}  seed={args.seed}"
          f"\nepochs={args.epochs}  lr={args.lr}  max_train={args.max_train}/ds"
          f"\n{'='*60}\n", flush=True)

    ckpt_out = _CEPH / "checkpoints" / f"t6_{variant}_s{args.seed}"
    ckpt_out.mkdir(parents=True, exist_ok=True)

    # ── Build model via the original pipeline ─────────────────────
    lora_ckpt = ckpt_out if (args.eval_only and (ckpt_out / "lora").exists()) else None
    model, processor, modules = tgi.build_model(args.seed, device,
                                                checkpoint_dir=lora_ckpt)

    # Variant: remove OMP hooks entirely
    if variant == "no_omp":
        for h in modules["hooks"]:
            h.remove()
        modules["hooks"] = []
        print("  [ablate] OMP hooks removed", flush=True)

    # AGCA hook (BUG 1 fix) on decoder layer n-9, outside the OMP-hooked range
    from ground.spin import _find_decoder_layers
    from ground.modules import ConceptRouter
    text_router, agca_hook_handle = None, None
    if variant != "no_agca":
        dec = _find_decoder_layers(model)
        if dec is not None and len(dec) > 9:
            text_router = ConceptRouter(
                model.config.hidden_size, modules["prior"].num_concepts, top_k=8
            ).to(device).to(torch.bfloat16)
            agca_hook_handle = dec[len(dec) - 9].register_forward_hook(
                make_agca_hook(modules["agca"], modules["agca_gate"], text_router))
            print(f"  AGCA hook on decoder layer {len(dec)-9}", flush=True)
    else:
        print("  [ablate] AGCA hook not installed", flush=True)

    # CRD loss (BUG 2 fix)
    crd = None
    if variant != "no_crd":
        from ground.crd_v2 import HybridCRDProcessor
        crd = HybridCRDProcessor.from_ontology(
            processor.tokenizer, modules["ontology"],
            beta=4.0, tau=0.8, mode="soft", learnable=True,
            expand_closure=True, min_token_chars=3, strict_token_map=True)
        print(f"  CRD loss active (beta={float(crd.beta.item()):.2f}, learnable)", flush=True)
    else:
        print("  [ablate] CRD loss disabled", flush=True)

    if args.eval_only:
        results = evaluate_and_dump(model, processor, args.seed, variant,
                                    args.max_eval, device_str)
        print(f"\n[EVAL-ONLY] {variant} s{args.seed}: {results}", flush=True)
        return

    # ── Data ───────────────────────────────────────────────────────
    print(f"\n[Data] loading (seed={args.seed}, max={args.max_train}/ds)…", flush=True)
    dataset = tgi.GroundTrainDataset(seed=args.seed, max_per_ds=args.max_train)
    _collate = lambda b: tgi.collate_fn(b, processor, device_str)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=_collate, num_workers=0, pin_memory=False)
    print(f"[Data] {len(dataset)} samples", flush=True)

    # ── Optimizer: same groups as original, variant-filtered ─────
    _seen: set = set()
    def _dedup(params):
        out = []
        for p in params:
            if id(p) not in _seen and p.requires_grad:
                _seen.add(id(p)); out.append(p)
        return out

    groups = [(_dedup(model.parameters()), args.lr)]
    if variant != "no_omp":
        groups.append((_dedup(modules["adapter"].parameters()), args.lr * 2))
        if modules.get("layer_gates") is not None:
            groups.append((_dedup([modules["layer_gates"]]), args.lr))
    if variant != "no_agca":
        agca_p = list(modules["agca"].parameters()) + list(text_router.parameters())
        groups.append((_dedup(agca_p), args.lr * 2))
        groups.append((_dedup([modules["agca_gate"]]), args.lr * 2))
    groups.append((_dedup(modules["concept_head"].parameters()), args.lr * 5))
    if crd is not None:
        crd_p = _dedup(list(crd.parameters()))
        if crd_p:
            groups.append((crd_p, args.lr * 2))

    param_groups = [{"params": pl, "lr": lr} for pl, lr in groups if pl]
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    total_steps = args.epochs * math.ceil(len(loader) / args.grad_accum)
    warmup = max(10, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / max(warmup, 1)
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # ── Training ───────────────────────────────────────────────────
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        for m in (modules["adapter"], modules["agca"], modules["concept_head"]):
            m.train()
        epoch_loss, step_loss = 0.0, 0.0
        opt.zero_grad(set_to_none=True)
        t0 = time.time()

        for batch_idx, batch in enumerate(loader):
            if batch is None:
                continue
            # Guard forward AND backward: rare long-sequence batches can OOM
            # during backward on 47.5GB GPUs (also seen in the original
            # improved training at step 580). Skip the batch, free cache.
            try:
                loss, ld = forward_step_v2(model, modules, batch, device, crd)
                (loss / args.grad_accum).backward()
            except torch.OutOfMemoryError as e:
                print(f"  [OOM step {batch_idx}] batch skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                del batch
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"  [WARN step {batch_idx}] {e}", flush=True)
                opt.zero_grad(set_to_none=True)
                continue

            step_loss += loss.item(); epoch_loss += loss.item()

            if (batch_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for pg in param_groups for p in pg["params"]], 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
                global_step += 1
                if global_step % 20 == 0:
                    nb = 20 * args.grad_accum
                    print(f"  ep{epoch} step{global_step:4d} | "
                          f"loss={step_loss/nb:.4f} | "
                          f"lr={opt.param_groups[0]['lr']:.2e} | "
                          f"{time.time()-t0:.0f}s", flush=True)
                    print("           [last-batch: " +
                          "  ".join(f"{k}={v:.3f}" for k, v in ld.items()) + "]",
                          flush=True)
                    step_loss = 0.0; t0 = time.time()

        print(f"\n[Epoch {epoch}] avg_loss={epoch_loss/max(len(loader),1):.4f}",
              flush=True)

        # Save every epoch
        blob = {
            "prior":       modules["prior"].state_dict(),
            "adapter":     modules["adapter"].state_dict(),
            "agca":        modules["agca"].state_dict(),
            "agca_gate":   modules["agca_gate"].detach().cpu(),
            "adapter_logit_scale": modules["adapter_logit_scale"].detach().cpu(),
            "concept_head": modules["concept_head"].state_dict(),
            "variant":     variant,
        }
        if modules.get("layer_gates") is not None:
            blob["layer_gates"] = modules["layer_gates"].detach().cpu()
        if text_router is not None:
            blob["agca_text_router"] = text_router.state_dict()
        if crd is not None and isinstance(crd.log_beta, torch.Tensor):
            blob["crd_log_beta"] = crd.log_beta.detach().cpu()
        torch.save(blob, ckpt_out / "ground_v2_adapter.pt")
        try:
            model.save_pretrained(str(ckpt_out / "lora"))
        except Exception as e:
            print(f"  [WARN] LoRA save failed: {e}", flush=True)

    # ── Evaluation ─────────────────────────────────────────────────
    print(f"\n{'='*60}\n[Evaluation] {variant} s{args.seed}  "
          f"max={args.max_eval}/ds\n{'='*60}", flush=True)
    results = evaluate_and_dump(model, processor, args.seed, variant,
                                args.max_eval, device_str)

    _ABLDIR.mkdir(parents=True, exist_ok=True)
    res_path = _ABLDIR / f"{variant}_s{args.seed}.json"
    with open(res_path, "w") as f:
        json.dump({"variant": variant, "seed": args.seed,
                   "epochs": args.epochs, "max_train": args.max_train,
                   "results": results}, f, indent=2)
    print(f"\nResults → {res_path}\n{results}", flush=True)


if __name__ == "__main__":
    main()
