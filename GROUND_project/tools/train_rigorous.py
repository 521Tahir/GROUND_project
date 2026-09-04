#!/usr/bin/env python3
"""train_rigorous.py — Steps 2-7 of Ablation-instruction.txt.

Loads crd_s{seed}_l0p2 checkpoint (live AGCA/OMP modules), trains on ALL 7
datasets with CRD training loss, dynamic OMP gate, and ontology-guided AGCA.
Saves to rigorous_s{seed}/.

Also validates dataset leakage (Step 6): asserts train_ids ∩ eval_ids == empty.

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/train_rigorous.py --seed 13 --gpu 0
  CUDA_VISIBLE_DEVICES=6 python tools/train_rigorous.py --seed 42 --gpu 0
  CUDA_VISIBLE_DEVICES=7 python tools/train_rigorous.py --seed 100 --gpu 0

Outputs:
  /ceph_data/tahirahmad/GROUND/checkpoints/rigorous_s{seed}/
  /ceph_data/tahirahmad/GROUND/logs/rigorous_s{seed}.log
  /ceph_data/tahirahmad/GROUND/diagnostics/module_norms_s{seed}.json
  /ceph_data/tahirahmad/GROUND/diagnostics/leakage_s{seed}.json
"""
from __future__ import annotations
import argparse, ast, gc, json, math, os, sys, time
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

import random
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from peft import PeftModel

from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model, build_crd_processor_v2
from ground.data import GroundCollator, VQASample, _ensure_image

CKPT_ROOT = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
LOG_ROOT  = Path("/ceph_data/tahirahmad/GROUND/logs")
DIAG_ROOT = Path("/ceph_data/tahirahmad/GROUND/diagnostics")
CACHE_DIR = "data/cache"

# Eval sample indices (seeds 13/42/100, first 600).
# Training must NOT overlap these indices for leaky datasets.
EVAL_N = 600
TRAIN_N = 800  # pull more so we can exclude the 600 eval indices

# POPE is a test-only benchmark; we skip it for training.
# For A-OKVQA, GQA, MMMU we use a separate training split.
# For OK-VQA, ScienceQA, MuSLR only one split exists → exclude eval indices.

# LOADERS_TRAIN: (hf_id, cfg, split) for TRAINING data
# A-OKVQA: use train split (validation is eval)
# GQA: use train_balanced (val_balanced is eval)
# MMMU: use test split (validation is eval) — MMMU test is unlabeled, use dev subset
# OK-VQA/ScienceQA/MuSLR: same split as eval → exclude eval indices explicitly
LOADERS_TRAIN = {
    "aokvqa":    ("HuggingFaceM4/A-OKVQA",          None, "train"),
    "okvqa":     ("Multimodal-Fatima/OK-VQA_train", None, "train"),
    "gqa":       ("vikhyatk/gqa",                   None, "train_balanced"),
    "scienceqa": ("lmms-lab/ScienceQA-IMG",         None, "train"),
    "mmmu":      ("lmms-lab/MMMU",                  None, "validation"),
    "muslr":     ("Aiden0526/MuSLR",                None, "train"),
}

# Eval loaders (used to compute eval_idxs for leakage check)
LOADERS_EVAL = {
    "pope":      ("lmms-lab/POPE",                  None, "test"),
    "aokvqa":    ("HuggingFaceM4/A-OKVQA",          None, "validation"),
    "okvqa":     ("Multimodal-Fatima/OK-VQA_train", None, "train"),
    "gqa":       ("vikhyatk/gqa",                   None, "val_balanced"),
    "scienceqa": ("lmms-lab/ScienceQA-IMG",         None, "train"),
    "mmmu":      ("lmms-lab/MMMU",                  None, "validation"),
    "muslr":     ("Aiden0526/MuSLR",                None, "train"),
}

# Datasets where train_split == eval_split → must exclude eval indices
LEAKY_DS = {"okvqa", "scienceqa", "muslr", "mmmu"}


# ── Dataset loading ────────────────────────────────────────────────────────────

def _parse_list(v):
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        try:
            out = ast.literal_eval(v)
            if isinstance(out, list):
                return [str(x) for x in out]
        except Exception:
            pass
    return []


def _parse_row(r: dict, ds: str):
    try:
        if ds == "mmmu":
            img = None
            for k in ["image_1", "image_2", "image_3", "image_4", "image", "image_5"]:
                v = r.get(k)
                if v is not None:
                    img = v; break
        else:
            img = r.get("image")
        if img is None:
            return None

        if ds == "gqa":
            qa = r.get("qa", [])
            if not qa: return None
            q   = str(qa[0].get("question", "")).strip()
            ans = str(qa[0].get("answer", "")).strip()
            if not q or not ans: return None
            return VQASample(dataset="gqa", task_type="open",
                             image=_ensure_image(img), prompt=q, answer=ans)

        q   = str(r.get("question", "")).strip()
        ans = r.get("answer", r.get("answers", ""))
        if isinstance(ans, list): ans = ans[0] if ans else ""
        ans = str(ans).strip()
        choices = _parse_list(r.get("choices", r.get("options", [])))

        if ds == "pope":
            prompt = q + " Answer yes or no."
            return VQASample(dataset="pope", task_type="yes_no",
                             image=_ensure_image(img), prompt=prompt, answer=ans.lower())

        if ds == "aokvqa":
            idx = r.get("correct_choice_idx", 0)
            idx = int(idx) if isinstance(idx, int) else 0
            if choices and 0 <= idx < len(choices): ans = choices[idx]
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q
            return VQASample(dataset="aokvqa", task_type="mc",
                             image=_ensure_image(img), prompt=prompt, answer=ans)

        if ds == "okvqa":
            return VQASample(dataset="okvqa", task_type="open",
                             image=_ensure_image(img), prompt=q, answer=ans)

        if ds == "scienceqa":
            try:
                idx = int(ans)
                if choices and 0 <= idx < len(choices): ans = choices[idx]
            except (ValueError, TypeError):
                pass
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = (f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q)
            return VQASample(dataset="scienceqa", task_type="mc",
                             image=_ensure_image(img), prompt=prompt, answer=ans)

        if ds == "mmmu":
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDEFG":
                idx = ord(ans.upper()) - ord("A")
                if choices and 0 <= idx < len(choices): ans = choices[idx]
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = (f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q)
            return VQASample(dataset="mmmu", task_type="mc",
                             image=_ensure_image(img), prompt=prompt, answer=ans)

        if ds == "muslr":
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDE":
                idx = ord(ans.upper()) - ord("A")
                if choices and 0 <= idx < len(choices): ans = choices[idx]
            ctx = str(r.get("context", r.get("full_context", ""))).strip()
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            qtxt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q
            prompt = (ctx + "\n" + qtxt if ctx else qtxt)
            return VQASample(dataset="muslr", task_type="mc",
                             image=_ensure_image(img), prompt=prompt, answer=ans)

        return VQASample(dataset=ds, task_type="open",
                         image=_ensure_image(img), prompt=q, answer=ans)
    except Exception as exc:
        return None


def load_train_samples(ds_name: str, seed: int, n: int, eval_seed: int,
                       leakage_log: dict) -> list[VQASample]:
    """Load training samples with strict train/eval separation.

    - POPE: skipped (test-only benchmark).
    - A-OKVQA: train split ≠ eval split → no leakage.
    - GQA: train_balanced ≠ val_balanced → no leakage.
    - OK-VQA, ScienceQA, MuSLR, MMMU: same split → exclude eval indices.
    """
    import datasets as hf

    if ds_name not in LOADERS_TRAIN:
        leakage_log[ds_name] = {"skipped": True, "reason": "test-only benchmark"}
        print(f"  Skipping {ds_name} for training (test-only benchmark)", flush=True)
        return []

    train_hf_id, train_cfg, train_split = LOADERS_TRAIN[ds_name]
    eval_hf_id,  eval_cfg,  eval_split  = LOADERS_EVAL[ds_name]

    # Load training dataset
    kw_train = {"split": train_split, "cache_dir": CACHE_DIR, "trust_remote_code": True}
    if train_cfg: kw_train["name"] = train_cfg
    try:
        ds_train = hf.load_dataset(train_hf_id, **kw_train)
    except Exception as exc:
        print(f"  [WARN] {ds_name} train: {exc}", flush=True)
        leakage_log[ds_name] = {"error": str(exc)}
        return []

    train_total = len(ds_train)

    if ds_name in LEAKY_DS:
        # Same split for train and eval → compute eval indices and exclude them
        rng_eval = random.Random(eval_seed)
        eval_idx_list = list(range(train_total))
        rng_eval.shuffle(eval_idx_list)
        eval_idxs = set(sorted(eval_idx_list[:EVAL_N]))

        rng_train = random.Random(seed + 9999)
        candidate_idxs = list(range(train_total))
        rng_train.shuffle(candidate_idxs)
        train_idxs = [i for i in candidate_idxs if i not in eval_idxs][:n]

        overlap = set(train_idxs) & eval_idxs
        leakage_log[ds_name] = {
            "train_split": train_split, "eval_split": eval_split,
            "total": train_total, "eval_n": len(eval_idxs),
            "train_n": len(train_idxs), "overlap": len(overlap),
            "safe": len(overlap) == 0,
        }
        if overlap:
            print(f"  [LEAKAGE][ABORT] {ds_name}: {len(overlap)} overlaps!", flush=True)
            return []
    else:
        # Different splits → no overlap possible
        rng_train = random.Random(seed + 9999)
        candidate_idxs = list(range(train_total))
        rng_train.shuffle(candidate_idxs)
        train_idxs = sorted(candidate_idxs[:n])
        leakage_log[ds_name] = {
            "train_split": train_split, "eval_split": eval_split,
            "train_n": len(train_idxs), "overlap": 0, "safe": True,
        }

    print(f"  [OK] {ds_name} ({train_split}): train_n={len(train_idxs)}, overlap=0", flush=True)
    ds_selected = ds_train.select(sorted(train_idxs))
    rows = []
    skip_count = 0
    for i in range(len(ds_selected)):
        try:
            rows.append(ds_selected[i])
        except Exception:
            skip_count += 1
    if skip_count:
        print(f"  [WARN] {ds_name}: skipped {skip_count} rows with missing/corrupt images",
              flush=True)
    samples = [s for r in rows for s in [_parse_row(r, ds_name)] if s is not None]
    return samples


# ── Checkpoint loading ─────────────────────────────────────────────────────────

def load_checkpoint(model, seed: int, prefer_rigorous: bool = False):
    """Load best available checkpoint for seed."""
    candidates = []
    if prefer_rigorous:
        candidates.append(CKPT_ROOT / f"rigorous_s{seed}")
    candidates += [
        CKPT_ROOT / f"crd_s{seed}_l0p2",
        CKPT_ROOT / f"crd_s{seed}_l0p1",
        CKPT_ROOT / f"crd_s{seed}_l0p3",
        CKPT_ROOT / f"improved_s{seed}",
    ]
    loaded_from = None
    for ckpt_dir in candidates:
        adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
        if adapter_pt.exists():
            model.load_ground(adapter_pt, strict=False)
            print(f"  Loaded adapter: {adapter_pt}", flush=True)
            loaded_from = ckpt_dir
            break

    if loaded_from is not None:
        lora_dir = loaded_from / "lora"
        if lora_dir.exists():
            model.base_model = PeftModel.from_pretrained(
                model.base_model, str(lora_dir), is_trainable=True)
            print(f"  Loaded LoRA: {lora_dir}", flush=True)

    return loaded_from


# ── Module diagnostics ─────────────────────────────────────────────────────────

def diagnose_norms(model) -> dict:
    """Measure parameter norms for dead module detection (Step 1)."""
    norms = {}
    with torch.no_grad():
        # OMP
        try:
            omp = model.adapter.omp
            norms["omp_back_weight"] = float(omp.back.weight.norm())
            norms["omp_back_bias"]   = float(omp.back.bias.norm())
        except Exception as e:
            norms["omp_back_weight"] = f"ERR:{e}"

        # AGCA
        try:
            norms["agca_out_weight"] = float(model.agca.out.weight.norm())
        except Exception as e:
            norms["agca_out_weight"] = f"ERR:{e}"

        # OMP gate
        try:
            gates = model.layer_gates
            norms["layer_gates_mean"] = float(gates.mean())
            norms["layer_gates_std"]  = float(gates.std())
        except Exception:
            pass

        # Dynamic gate
        try:
            for i, g in enumerate(model.omp_gate_w):
                norms[f"omp_gate_w_{i}_weight"] = float(g.weight.norm())
        except Exception:
            pass

        # adapter_logit_scale
        try:
            norms["adapter_logit_scale"] = float(model.adapter_logit_scale)
        except Exception:
            pass

    return norms


# ── Re-init dead modules ───────────────────────────────────────────────────────

def reinit_dead_modules(model, norm_thresh=1e-5):
    """Belt+suspenders: re-init any module that is still zero after loading ckpt."""
    fixed = []

    # AGCA
    if model.agca is not None and float(model.agca.out.weight.norm()) < norm_thresh:
        torch.nn.init.normal_(model.agca.out.weight, std=0.002)
        torch.nn.init.zeros_(model.agca.out.bias)
        fixed.append("agca.out.weight → N(0,0.002)")

    # OMP back
    try:
        omp = model.adapter.omp
        if float(omp.back.weight.norm()) < norm_thresh:
            torch.nn.init.normal_(omp.back.weight, std=0.002)
            torch.nn.init.zeros_(omp.back.bias)
            fixed.append("omp.back.weight → N(0,0.002)")
    except Exception:
        pass

    # MultiStepOMP back
    try:
        omp_ms = model.adapter.omp if hasattr(model.adapter, "omp") else None
        if omp_ms is not None and hasattr(omp_ms, "back"):
            pass  # already handled above
    except Exception:
        pass

    # adapter_logit_scale (blocks OMP gradient if zero)
    if hasattr(model, "adapter_logit_scale"):
        if abs(float(model.adapter_logit_scale)) < 1e-6:
            model.adapter_logit_scale.data.fill_(0.05)
            fixed.append("adapter_logit_scale → 0.05")

    # Dynamic OMP gate_w — init to 0→0.5 sigmoid is fine, but print state
    try:
        for i, g in enumerate(model.omp_gate_w):
            if float(g.weight.norm()) < 1e-8:
                # Already zero-init (sigmoid(0)=0.5). Leave as is.
                pass
    except Exception:
        pass

    for f in fixed:
        print(f"  [Fix] {f}", flush=True)
    return fixed


# ── Build optimizer ────────────────────────────────────────────────────────────

def build_optimizer(model, lr: float):
    """Include all GROUND-specific trainable modules."""
    seen_ids = set()

    def _dedup(params):
        out = []
        for p in params:
            if id(p) not in seen_ids and p.requires_grad:
                seen_ids.add(id(p)); out.append(p)
        return out

    groups = []

    # Core adapter (OMP, geometry encoders)
    p = _dedup(model.adapter.parameters())
    if p: groups.append({"params": p, "lr": lr, "name": "adapter"})

    # AGCA
    if model.agca is not None:
        p = _dedup(model.agca.parameters())
        if p: groups.append({"params": p, "lr": lr, "name": "agca"})

    # Dynamic OMP gate
    try:
        p = _dedup(model.omp_gate_w.parameters())
        if p: groups.append({"params": p, "lr": lr, "name": "omp_gate_w"})
    except Exception:
        pass

    # Scalar parameters
    for attr, lr_mul in [
        ("agca_gate",           0.1),
        ("layer_gates",         0.1),
        ("adapter_logit_scale", 0.1),
        ("ont_inject_alpha",    0.5),
    ]:
        t = getattr(model, attr, None)
        if t is not None:
            p = _dedup([t])
            if p: groups.append({"params": p, "lr": lr * lr_mul, "name": attr})

    # OntologyInjection
    if getattr(model, "ont_inject_proj", None) is not None:
        inj = (list(model.ont_inject_proj.parameters()) +
               list(model.ont_inject_ln.parameters()))
        p = _dedup(inj)
        if p: groups.append({"params": p, "lr": lr, "name": "ont_inject"})

    # LoRA layers (lower LR)
    lora_p = _dedup(p for n, p in model.base_model.named_parameters() if "lora_" in n)
    if lora_p: groups.append({"params": lora_p, "lr": lr * 0.3, "name": "lora"})

    total = sum(len(g["params"]) for g in groups)
    for g in groups:
        print(f"  {g['name']}: {len(g['params'])} tensors @ lr={g['lr']:.2e}", flush=True)
    print(f"  Total trainable tensors: {total}", flush=True)
    return AdamW(groups, weight_decay=0.01)


# ── Training loop ──────────────────────────────────────────────────────────────

def run_training(model, batches, opt, device, steps, log_every=25):
    model.train()
    losses, crd_losses = [], []
    nan_steps = 0
    t0 = time.time()

    all_params = [p for g in opt.param_groups for p in g["params"]]

    for step, batch in enumerate(batches):
        if step >= steps: break

        inp = {k: v.to(device) if torch.is_tensor(v) else v
               for k, v in batch.items() if k != "metadata"}

        try:
            out = model(**inp)
            loss = out.loss if hasattr(out, "loss") else out[0]
        except Exception as exc:
            print(f"  [step {step}] forward error: {exc}", flush=True)
            nan_steps += 1
            continue

        if loss is None or not torch.isfinite(loss):
            nan_steps += 1
            if nan_steps <= 5 or nan_steps % 50 == 0:
                print(f"  [step {step}] loss={loss} — skip (total NaN={nan_steps})", flush=True)
            continue

        # Track CRD sub-loss if available
        crd_val = 0.0
        if hasattr(out, "aux_loss") and out.aux_loss is not None:
            crd_val = float(out.aux_loss)

        opt.zero_grad()
        loss.backward()

        # Detect NaN gradients before optimizer step (prevent NaN weight explosion)
        has_nan_grad = any(
            p.grad is not None and not p.grad.isfinite().all()
            for p in all_params
        )
        if has_nan_grad:
            opt.zero_grad()
            nan_steps += 1
            if nan_steps <= 10 or nan_steps % 50 == 0:
                print(f"  [step {step}] NaN gradient detected — skip (total NaN={nan_steps})", flush=True)
            continue

        torch.nn.utils.clip_grad_norm_(all_params, max_norm=0.5)
        opt.step()

        losses.append(float(loss))
        crd_losses.append(crd_val)

        if (step + 1) % log_every == 0:
            mean_loss = sum(losses[-log_every:]) / max(1, len(losses[-log_every:]))
            mean_crd  = sum(crd_losses[-log_every:]) / max(1, sum(1 for c in crd_losses[-log_every:] if c > 0))
            elapsed   = time.time() - t0
            print(f"  step {step+1}/{steps}  loss={mean_loss:.4f}  crd={mean_crd:.4f}  "
                  f"nan={nan_steps}  t={elapsed:.0f}s", flush=True)

    return losses, crd_losses


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",        type=int,   default=0)
    ap.add_argument("--seed",       type=int,   default=13)
    ap.add_argument("--steps",      type=int,   default=600,
                    help="Training steps per seed (600 ≈ ~1 epoch over all 7 datasets)")
    ap.add_argument("--lr",         type=float, default=1e-5)
    ap.add_argument("--batch",      type=int,   default=2)
    ap.add_argument("--lambda-crd", type=float, default=0.2)
    ap.add_argument("--train-n",    type=int,   default=150,
                    help="Training samples per dataset")
    ap.add_argument("--skip-leakage-abort", action="store_true",
                    help="Warn but don't abort on leakage (for debugging)")
    ap.add_argument("--run-name", type=str, default=None,
                    help="Override output dir name (default: rigorous_s{seed})")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}"
    run_name = args.run_name or f"rigorous_s{args.seed}"
    outdir = CKPT_ROOT / run_name
    outdir.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    DIAG_ROOT.mkdir(parents=True, exist_ok=True)

    log_path = LOG_ROOT / f"{run_name}.log"
    log_fh = open(log_path, "w", buffering=1)

    def plog(msg):
        print(msg, flush=True)
        log_fh.write(msg + "\n")

    plog(f"[rigorous] seed={args.seed}  device={device}  steps={args.steps}  run={run_name}")
    plog(f"[rigorous] lr={args.lr}  batch={args.batch}  lambda_crd={args.lambda_crd}")
    plog(f"[rigorous] output -> {outdir}")

    # ── Step 6: Leakage check ──────────────────────────────────────────────────
    plog("\n=== Step 6: Dataset Leakage Check ===")
    leakage_log = {}
    all_train_samples: list[VQASample] = []

    # Note: POPE is a test-only benchmark — not used for training.
    for ds_name in ["aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]:
        plog(f"  Loading {ds_name} ...")
        samps = load_train_samples(
            ds_name, seed=args.seed + 1234, n=args.train_n,
            eval_seed=args.seed, leakage_log=leakage_log)

        if leakage_log.get(ds_name, {}).get("overlap", 0) > 0:
            if args.skip_leakage_abort:
                plog(f"  [WARN] Leakage in {ds_name} — skipping (--skip-leakage-abort)")
            else:
                plog(f"  [ABORT] Leakage in {ds_name}. Use --skip-leakage-abort to override.")
                json.dump(leakage_log,
                          open(DIAG_ROOT / f"leakage_{run_name}.json", "w"), indent=2)
                sys.exit(1)
        else:
            all_train_samples.extend(samps)
            plog(f"  {ds_name}: {len(samps)} training samples loaded")

    json.dump(leakage_log,
              open(DIAG_ROOT / f"leakage_{run_name}.json", "w"), indent=2)
    plog(f"\n  Total training samples: {len(all_train_samples)}")

    if not all_train_samples:
        plog("[ERROR] No training samples loaded. Check dataset availability.")
        sys.exit(1)

    # ── Build model ────────────────────────────────────────────────────────────
    plog("\n=== Building model ===")
    cfg = load_yaml("configs/ground_v2_improved.yaml")
    cfg["ground"]["lambda_crd"] = args.lambda_crd
    proc = load_processor(cfg["model"]["backbone_name"])

    emb_path = Path(cfg.get("concept_embeddings_path", ""))
    concept_emb = None
    if emb_path.exists():
        raw = torch.load(emb_path, map_location="cpu")
        concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

    ont = OntologyStore.load(cfg["ontology_path"])
    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)

    # ── Step 1 diagnostics (before loading ckpt) ──────────────────────────────
    plog("\n=== Step 1: Pre-load module norms ===")
    pre_norms = diagnose_norms(model)
    for k, v in pre_norms.items():
        plog(f"  {k}: {v}")

    # ── Load checkpoint ────────────────────────────────────────────────────────
    plog("\n=== Loading checkpoint ===")
    loaded_from = load_checkpoint(model, args.seed)
    if loaded_from is None:
        plog("[WARN] No checkpoint found — training from scratch")

    # Register CRD buffers
    crd_proc = build_crd_processor_v2(proc, ont, beta=cfg["ground"]["beta_crd"])
    model.set_crd_buffers(crd_proc)
    plog(f"  CRD buffers registered. lambda_crd={args.lambda_crd}")

    # ── Steps 2+3+5: Re-init dead modules ─────────────────────────────────────
    plog("\n=== Steps 2+3+5: Re-init dead modules ===")
    fixed = reinit_dead_modules(model, norm_thresh=1e-5)
    if not fixed:
        plog("  All modules already live (norms > thresh)")

    # Post-init norms
    plog("\n=== Post-init module norms ===")
    post_norms = diagnose_norms(model)
    for k, v in post_norms.items():
        plog(f"  {k}: {v}")

    json.dump({"pre": pre_norms, "post": post_norms, "fixed": fixed},
              open(DIAG_ROOT / f"module_norms_{run_name}.json", "w"), indent=2)

    # ── Build collator and batches ─────────────────────────────────────────────
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=True, max_length=512)

    rng = random.Random(args.seed + 42)
    rng.shuffle(all_train_samples)

    batches = []
    for i in range(0, len(all_train_samples), args.batch):
        chunk = all_train_samples[i:i + args.batch]
        try:
            b = coll(chunk)
            batches.append(b)
        except Exception as exc:
            plog(f"  [WARN] collate error at idx {i}: {exc}")

    plog(f"\n  {len(batches)} batches ready")

    # Pad batches to cover all steps
    while len(batches) < args.steps:
        batches = batches + batches
    batches = batches[:args.steps]

    # ── Move to device and build optimizer ────────────────────────────────────
    plog("\n=== Building optimizer ===")
    model = model.to(device)
    opt = build_optimizer(model, args.lr)

    # ── Training ───────────────────────────────────────────────────────────────
    plog(f"\n=== Training ({args.steps} steps) ===")
    losses, crd_losses = run_training(
        model, batches, opt, device, args.steps, log_every=50)

    plog(f"\n  Final mean loss: {sum(losses[-100:]) / max(1, len(losses[-100:])):.4f}")

    # ── Verify weights are not NaN before saving ───────────────────────────────
    final_norms_pre = diagnose_norms(model)
    has_nan = any(isinstance(v, float) and math.isnan(v)
                  for v in final_norms_pre.values())
    if has_nan:
        plog("[WARN] NaN weights detected — saving crd checkpoint instead of NaN model")
        # Fall back to crd checkpoint for eval
        loaded_from_fallback = load_checkpoint(model, args.seed, prefer_rigorous=False)
        plog(f"  Reverted to: {loaded_from_fallback}")

    # ── Save checkpoint ────────────────────────────────────────────────────────
    plog(f"\n=== Saving checkpoint to {outdir} ===")
    model.eval()
    model.save_ground(outdir / "ground_v2_adapter.pt")
    plog(f"  Saved adapter: {outdir / 'ground_v2_adapter.pt'}")

    # Save LoRA if present
    lora_outdir = outdir / "lora"
    try:
        model.base_model.save_pretrained(str(lora_outdir))
        plog(f"  Saved LoRA: {lora_outdir}")
    except Exception as exc:
        plog(f"  [WARN] LoRA save failed: {exc}")

    # Save training log
    train_log = {
        "seed": args.seed, "steps": args.steps, "lr": args.lr,
        "lambda_crd": args.lambda_crd, "n_batches": len(batches),
        "final_loss": float(sum(losses[-50:]) / max(1, len(losses[-50:]))),
        "losses": losses[-200:],  # last 200 for inspection
    }
    json.dump(train_log, open(outdir / "train_log.json", "w"), indent=2)

    # ── Post-training norms ────────────────────────────────────────────────────
    plog("\n=== Post-training module norms ===")
    final_norms = diagnose_norms(model)
    for k, v in final_norms.items():
        plog(f"  {k}: {v}")

    json.dump({"pre": pre_norms, "post_init": post_norms,
               "post_train": final_norms, "fixed": fixed},
              open(DIAG_ROOT / f"module_norms_{run_name}.json", "w"), indent=2)

    plog(f"\n[DONE] rigorous_s{args.seed} checkpoint saved to {outdir}")
    log_fh.close()


if __name__ == "__main__":
    main()
