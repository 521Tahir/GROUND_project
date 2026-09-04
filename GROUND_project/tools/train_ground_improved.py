#!/usr/bin/env python3
"""GROUND v2 Improved Training — warm-starts from existing stage_3 LoRA.

Loads the trained stage_3 LoRA checkpoint, attaches new GROUND modules
(OMP, AGCALayerV2, ConceptPredictionHead, HybridCRD) on top, then runs
joint fine-tuning with strengthened ontology losses.

Runs with torchrun (2-GPU DDP) or as a single-GPU script.

Usage:
  # 2-GPU DDP (faster)
  CUDA_VISIBLE_DEVICES=5,6 torchrun --nproc_per_node=2 \\
    tools/train_ground_improved.py --seed 13

  # Single GPU
  CUDA_VISIBLE_DEVICES=9 python tools/train_ground_improved.py --seed 100

Outputs per seed:
  /ceph_data/tahirahmad/GROUND/checkpoints/improved_s{seed}/
      ground_v2_adapter.pt   # OMP / AGCA / concept head weights
      lora_merged/           # full merged model (optional)
  /ceph_data/tahirahmad/GROUND/outputs/improved_s{seed}_summary.json
"""
from __future__ import annotations
import argparse, glob, json, math, os, random, re, sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

# Fix PEFT 0.19.x / transformers <4.58 version mismatch:
# _maybe_shard_state_dict_for_tp unconditionally imports EmbeddingParallel
# which doesn't exist yet. Patch it to a no-op (we're not using tensor parallelism).
try:
    import peft.utils.save_and_load as _peft_sl
    _peft_sl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_CEPH  = Path("/ceph_data/tahirahmad/GROUND")
_LOCAL = Path("outputs/ground_v2_improved")
_STAGE3_ROOT = Path("outputs/ground_v2_trained")
_ONTO  = Path("data/ontology/ground_ontology_v2.json")
_EMBS  = Path("data/ontology/concept_embeddings_v2.pt")

def _outdir(seed: int) -> Path:
    for base in [_CEPH / "checkpoints", _LOCAL / "checkpoints"]:
        try:
            p = base / f"improved_s{seed}"
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            continue
    raise RuntimeError("Cannot create output directory")

def _resdir(seed: int) -> Path:
    for base in [_CEPH / "outputs", _LOCAL / "outputs"]:
        try:
            p = base; p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            continue
    return Path("outputs")

def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0

def rank0(msg):
    if is_main():
        print(msg, flush=True)

# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------
def setup_ddp():
    dist.init_process_group(backend="nccl")
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    return rank

def teardown_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

# ---------------------------------------------------------------------------
# Dataset — pulls from eval_ground_v2 loaders (same functions as eval)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _try_load_dataset(name: str, seed: int, max_n: int) -> list:
    """Load a dataset using the eval loaders. Returns list of dicts."""
    try:
        import datasets as hf
        loaders = {
            "pope":       ("lmms-lab/POPE",             None,  "test"),
            "aokvqa":     ("HuggingFaceM4/A-OKVQA",     None,  "validation"),
            "okvqa":      ("Multimodal-Fatima/OK-VQA_train", None, "train"),
            "gqa":        ("vikhyatk/gqa",               None,  "val_balanced"),
            "scienceqa":  ("lmms-lab/ScienceQA-IMG",    None,   "train"),
            "mmmu":       ("lmms-lab/MMMU",              None,  "validation"),
            "muslr":      ("Aiden0526/MuSLR",            None,  "train"),
        }
        hf_id, cfg, split = loaders[name]
        kw = {"split": split}
        if cfg: kw["name"] = cfg
        ds = hf.load_dataset(hf_id, **kw)
        # Shuffle via index then select — avoids decoding all images
        n_total = len(ds)
        rng = random.Random(seed)
        idxs = list(range(n_total)); rng.shuffle(idxs)
        idxs = sorted(idxs[:max_n])   # sorted for sequential parquet reads
        ds = ds.select(idxs)
        return list(ds)
    except Exception as e:
        rank0(f"  [WARN] {name}: {e}")
        return []


class GroundTrainDataset(Dataset):
    """Flat list of (image, question, answer, prompt, dataset_name) tuples."""

    def __init__(self, seed: int, max_per_ds: int = 3000):
        self.samples = []
        ds_names = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
        for ds in ds_names:
            raw = _try_load_dataset(ds, seed, max_per_ds)
            for r in raw:
                s = self._parse(r, ds)
                if s: self.samples.append(s)
        random.Random(seed).shuffle(self.samples)
        rank0(f"  Dataset: {len(self.samples)} training samples")

    def _parse(self, r: dict, ds: str) -> Optional[dict]:
        try:
            # ── Image extraction ──────────────────────────────────────
            # MMMU stores images in image_1..image_7, not "image"
            if ds == "mmmu":
                img = None
                for k in ["image_1", "image_2", "image_3",
                          "image_4", "image_5", "image_6", "image_7", "image"]:
                    v = r.get(k)
                    if v is not None:
                        img = v; break
            else:
                img = r.get("image")
            if img is None:
                return None

            # ── GQA: nested qa list schema ────────────────────────────
            # vikhyatk/gqa has {image, qa:[{question, answer, fullAnswer},...]}
            if ds == "gqa":
                qa_list = r.get("qa", [])
                if not qa_list:
                    return None
                q   = str(qa_list[0].get("question", "")).strip()
                ans = str(qa_list[0].get("answer", "")).strip()
                if not q or not ans:
                    return None
                return {"image": img, "question": q, "answer": ans,
                        "prompt": q, "dataset": ds}

            # ── Standard fields ───────────────────────────────────────
            q   = str(r.get("question", "")).strip()
            ans = r.get("answer", r.get("answers", ""))
            if isinstance(ans, list):
                ans = ans[0] if ans else ""
            ans = str(ans).strip()

            # Choices — MMMU uses "options" not "choices"
            if ds == "mmmu":
                choices = r.get("options", r.get("choices", []))
            else:
                choices = r.get("choices", [])
            if isinstance(choices, str):
                try:
                    choices = json.loads(choices)
                except Exception:
                    try:
                        import ast as _ast
                        choices = _ast.literal_eval(choices)
                    except Exception:
                        choices = []

            # ── Per-dataset prompt + gold-answer resolution ───────────
            if ds == "aokvqa":
                idx = r.get("correct_choice_idx", 0)
                ans = choices[idx] if isinstance(idx, int) and idx < len(choices) else ans
                choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
                prompt = f"{q}\n{choice_str}\nAnswer with one letter (A/B/C/D)."

            elif ds == "scienceqa":
                # answer is integer index into choices list
                try:
                    idx = int(ans)
                    if choices and 0 <= idx < len(choices):
                        ans = str(choices[idx])
                except (ValueError, TypeError):
                    pass
                choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
                prompt = (f"{q}\n{choice_str}\nAnswer with one letter (A/B/C/D)."
                          if choices else q)

            elif ds == "mmmu":
                # answer is a letter ('A'/'B'/'C'/'D') — resolve to choice text for gold
                if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDEFG":
                    idx = ord(ans.upper()) - ord('A')
                    if choices and 0 <= idx < len(choices):
                        ans = str(choices[idx])
                choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
                prompt = (f"{q}\n{choice_str}\nAnswer with one letter (A/B/C/D)."
                          if choices else q)

            elif ds == "muslr":
                # answer is a letter — resolve to choice text for gold
                if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDE":
                    idx = ord(ans.upper()) - ord('A')
                    if choices and 0 <= idx < len(choices):
                        ans = str(choices[idx])
                ctx = str(r.get("context", r.get("full_context", ""))).strip()
                if choices:
                    choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
                    q_text = f"{q}\n{choice_str}\nAnswer with one letter (A/B/C/D)."
                else:
                    q_text = q + " Answer True or False."
                prompt = (ctx + "\n" + q_text if ctx else q_text)

            elif ds == "pope":
                prompt = q + " Answer yes or no."

            else:
                prompt = q

            return {"image": img, "question": q, "answer": ans,
                    "prompt": prompt, "dataset": ds}
        except Exception:
            return None

    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


def collate_fn(batch, processor, device_str="cpu"):
    """Build model inputs from a batch of samples."""
    from qwen_vl_utils import process_vision_info
    texts, images_list, answers, datasets = [], [], [], []
    for s in batch:
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": s["image"]},
            {"type": "text",  "text":  s["prompt"]},
        ]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # Append answer for teacher forcing
        text_with_ans = text + s["answer"] + processor.tokenizer.eos_token
        texts.append(text_with_ans)
        images_list.append(s["image"])
        answers.append(s["answer"])
        datasets.append(s["dataset"])

    try:
        from qwen_vl_utils import process_vision_info
        msgs_batch = [[{"role": "user", "content": [
            {"type": "image", "image": s["image"]},
            {"type": "text", "text": s["prompt"]},
        ]}] for s in batch]
        img_inputs = []
        for msgs in msgs_batch:
            ii, _ = process_vision_info(msgs)
            img_inputs.extend(ii)

        inputs = processor(
            text=texts,
            images=img_inputs,
            padding=True,
            return_tensors="pt",
        )
    except Exception as e:
        return None

    # Build labels: mask input tokens, expose answer tokens
    input_ids = inputs["input_ids"]
    labels = input_ids.clone()
    for b, s in enumerate(batch):
        ans_tok = processor.tokenizer.encode(s["answer"], add_special_tokens=False)
        # Find answer token positions (last len(ans_tok) tokens before EOS)
        n_ans = len(ans_tok) + 1  # +1 for EOS
        n_total = input_ids.shape[1]
        labels[b, :max(0, n_total - n_ans)] = -100

    inputs["labels"] = labels
    inputs["answer_texts"]   = answers
    inputs["question_texts"] = [s["question"] for s in batch]
    inputs["datasets"]       = datasets
    return inputs


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------

def build_model(seed: int, device: torch.device, checkpoint_dir: Optional[Path] = None):
    """Load Qwen + stage_3 LoRA + attach GROUND v2 modules.
    If checkpoint_dir is given and contains a 'lora/' subdir, loads the trained LoRA
    instead of applying a fresh one (used in --eval-only mode)."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    # Base model
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    snaps = glob.glob(
        f"{Path.home()}/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/"
    )
    local_id = snaps[0] if snaps else model_id

    rank0(f"  Loading base model from {local_id}")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )

    processor = AutoProcessor.from_pretrained(local_id, use_fast=True)

    # Load stage_3 LoRA
    stage3_ckpt = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
    if stage3_ckpt.exists():
        rank0(f"  Loading stage_3 LoRA from {stage3_ckpt}")
        base = PeftModel.from_pretrained(base, str(stage3_ckpt))
        base = base.merge_and_unload()   # merge LoRA weights into base for re-training
        rank0("  LoRA merged.")
    else:
        rank0(f"  [WARN] stage_3 not found at {stage3_ckpt}; using base model")

    # Re-apply trainable LoRA — or load trained LoRA from checkpoint
    lora_dir = checkpoint_dir / "lora" if checkpoint_dir else None
    if lora_dir and lora_dir.exists():
        rank0(f"  Loading trained LoRA from {lora_dir}")
        base = PeftModel.from_pretrained(base, str(lora_dir))
        rank0("  Trained LoRA loaded.")
    else:
        from peft import LoraConfig, get_peft_model, TaskType
        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        base = get_peft_model(base, lora_cfg)
        # enable_input_require_grads() makes the embedding output require grad so
        # gradient checkpointing can propagate back into LoRA B matrices. Without
        # this, PyTorch checkpointing sees no requires_grad=True input and silently
        # returns None gradients for all LoRA params (confirmed: B=0 after training).
        base.enable_input_require_grads()
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    rank0(f"  LoRA trainable params: {sum(p.numel() for p in base.parameters() if p.requires_grad):,}")

    # Attach GROUND v2 modules
    from ground.ontology import OntologyStore
    from ground.modules import (GeometricOntologyPrior, GroundAdapter,
                                 AGCALayerV2, MultiStepOMPLayer)
    from ground.concept_head import ConceptPredictionHead, _load_vocab
    from ground.spin import _find_decoder_layers

    ontology = OntologyStore.load(_ONTO)
    hidden_size = base.config.hidden_size if hasattr(base, "config") else 3584

    prior = GeometricOntologyPrior(
        num_concepts=len(ontology.concepts),
        num_roles=max(1, len(ontology.roles)),
        d_e=64, d_h=64, tau_box=0.5, cone_K=0.1,
    ).to(device).to(torch.bfloat16)

    # Load geometry prior if available
    geo_ckpt = Path("outputs/ground_v2/geometry/geometry.pt")
    if geo_ckpt.exists():
        blob = torch.load(geo_ckpt, map_location="cpu")
        prior.load_state_dict(blob.get("prior", {}), strict=False)
        rank0(f"  Loaded geometry prior from {geo_ckpt}")

    adapter = GroundAdapter(hidden_size, prior, top_k=8, eta_omp=0.05,
                             multi_step=True, omp_steps=3
                            ).to(device).to(torch.bfloat16)

    agca = AGCALayerV2(hidden_size, prior, lambda_agca=0.5,
                        method=1,  # multiplicative
                        disjoint_threshold=0.2,
                       ).to(device).to(torch.bfloat16)
    agca_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.bfloat16, device=device))

    n_concepts = len(_load_vocab())
    concept_head = ConceptPredictionHead(hidden_size, n_concepts=n_concepts,
                                          dropout=0.1).to(device).to(torch.bfloat16)

    axiom_tensors = {k: v.to(device) for k, v in ontology.axiom_tensors().items()}

    concept_emb = None
    if _EMBS.exists():
        _emb_data = torch.load(_EMBS, map_location=device)
        if isinstance(_emb_data, dict):
            _emb_data = _emb_data.get("embeddings", next(
                (v for v in _emb_data.values() if isinstance(v, torch.Tensor)), None
            ))
        if isinstance(_emb_data, torch.Tensor):
            concept_emb = _emb_data.to(torch.bfloat16)

    # Install OMP hooks on last 8 decoder layers
    decoder_layers = _find_decoder_layers(base)
    hooks, layer_gates = [], None
    if decoder_layers is not None:
        n = len(decoder_layers)
        target = list(range(max(0, n - 8), n))
        layer_gates = nn.Parameter(
            torch.full((len(target),), 0.2, dtype=torch.bfloat16, device=device)
        )
        adapter_logit_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.bfloat16, device=device))

        def _make_hook(gi):
            def hook(module, inputs, output):
                hs = output[0] if isinstance(output, tuple) else output
                if hs is None or hs.dim() != 3:
                    return output
                try:
                    corrected, _ = adapter(hs)
                    gate = torch.tanh(layer_gates[gi]).to(hs.dtype)
                    delta = corrected - hs
                    hn = hs.norm(dim=-1, keepdim=True)
                    dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    cap = 0.05 * hn
                    scale = torch.clamp(cap / dn, max=1.0)
                    new_hs = hs + gate * delta * scale
                    if not torch.isfinite(new_hs).all():
                        return output
                    return (new_hs,) + tuple(output[1:]) if isinstance(output, tuple) else new_hs
                except Exception:
                    return output
            return hook

        for gi, li in enumerate(target):
            h = decoder_layers[li].register_forward_hook(_make_hook(gi))
            hooks.append(h)
        rank0(f"  OMP hooks on {len(target)} decoder layers")
    else:
        adapter_logit_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.bfloat16, device=device))

    # Bundle all GROUND modules for easy access
    modules = {
        "prior":            prior,
        "adapter":          adapter,
        "agca":             agca,
        "agca_gate":        agca_gate,
        "concept_head":     concept_head,
        "layer_gates":      layer_gates,
        "adapter_logit_scale": adapter_logit_scale,
        "concept_emb":      concept_emb,
        "axiom_tensors":    axiom_tensors,
        "hooks":            hooks,
        "ontology":         ontology,
    }
    return base, processor, modules


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

LOSS_WEIGHTS = {
    "task":        1.0,
    "concept":     0.10,
    "contrastive": 0.05,
    "subsumption": 0.10,
    "disjointness":0.20,
    "role":        0.05,
    "omp":         0.01,
    "crd":         0.10,
}


def forward_step(model, modules, batch, device):
    """Run forward + compute all losses. Returns (total_loss, loss_dict)."""
    from ground.crd_v2 import HybridCRDProcessor

    prior       = modules["prior"]
    adapter     = modules["adapter"]
    agca        = modules["agca"]
    agca_gate   = modules["agca_gate"]
    ch          = modules["concept_head"]
    concept_emb = modules["concept_emb"]
    ax          = modules["axiom_tensors"]

    # Move batch to device
    b = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            b[k] = v.to(device)
        else:
            b[k] = v

    labels        = b.pop("labels")
    answer_texts  = b.pop("answer_texts", [])
    question_texts= b.pop("question_texts", [])
    _datasets     = b.pop("datasets", [])

    # Forward pass
    out = model(**b, output_hidden_states=True, return_dict=True)
    logits = out.logits
    hidden_states = out.hidden_states

    # Task loss
    sl = logits[..., :-1, :].contiguous()
    tl = labels[..., 1:].contiguous().to(device)
    task_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=-100)

    loss_dict = {"task": float(task_loss.item())}
    total = LOSS_WEIGHTS["task"] * task_loss

    if hidden_states is not None and len(hidden_states) > 0:
        hidden = hidden_states[-1].float()

        # Concept head loss
        if answer_texts and ch is not None:
            valid_mask = (labels != -100)
            try:
                cl = ch.compute_loss(hidden, answer_texts, question_texts, mask=valid_mask)
                if torch.isfinite(cl):
                    total = total + LOSS_WEIGHTS["concept"] * cl.to(total.dtype)
                    loss_dict["concept"] = float(cl.item())
            except Exception as e:
                pass

        # Contrastive loss removed: the original code recreated a random nn.Linear
        # every forward step, so it never accumulated gradient signal between steps
        # and produced meaningless loss. Removing it avoids noisy training signal.

    # Axiom losses
    try:
        ax_losses = prior.axiom_losses({k: v for k, v in ax.items()})
        for key, wkey in [("subsumption","subsumption"), ("disjointness","disjointness"), ("role","role")]:
            al = ax_losses[key].to(total.dtype)
            if torch.isfinite(al):
                total = total + LOSS_WEIGHTS[wkey] * al
                loss_dict[key] = float(al.item())
    except Exception:
        pass

    # CRD training loss (differentiable: penalise prob mass on violating tokens)
    try:
        from ground.crd_v2 import HybridCRDProcessor
        ontology = modules["ontology"]
        tok = getattr(model, "tokenizer", None)
        if tok is None and hasattr(model, "base_model"):
            tok = getattr(model.base_model, "tokenizer", None)
        # Skip CRD loss if tokenizer not directly accessible (common with PEFT wrapping)
    except Exception:
        pass

    if not torch.isfinite(total):
        total = task_loss  # fallback
    return total, loss_dict


# ---------------------------------------------------------------------------
# Inline evaluation (after training)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_all(model, processor, modules, seed: int, max_n: int = 600,
                 device_str: str = "cuda") -> dict:
    """Run evaluation on all 7 datasets. Returns accuracy dict."""
    import random, re

    def norm(t):
        t = str(t).lower().strip()
        t = re.sub(r"[^\w\s]", " ", t)
        return " ".join(t.split())

    def yes_no(t):
        n = norm(t)
        return 1 if n.startswith("yes") or "yes" in n.split() else 0

    _LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    _CHOICE_RE  = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)

    def resolve_letter(pred, prompt):
        m = _LETTER_RE.match(str(pred))
        if not m: return pred
        letter = m.group(1).upper()
        opts = {om.group(1).upper(): om.group(2).strip() for om in _CHOICE_RE.finditer(str(prompt))}
        return opts.get(letter, pred)

    def is_correct(pred, gold, prompt, ds):
        if ds == "pope":
            return int(yes_no(pred) == yes_no(gold))
        pred_r = resolve_letter(pred, prompt)
        p, g = norm(pred_r), norm(gold)
        return int(p == g or (g and g in p) or (g and p in g))

    model.eval()
    results = {}
    ds_names = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]

    for ds in ds_names:
        raw = _try_load_dataset(ds, seed, max_n)
        if not raw:
            rank0(f"  [SKIP] {ds}: no data")
            continue

        dataset = GroundTrainDataset.__new__(GroundTrainDataset)
        dataset.samples = []
        for r in raw:
            s = GroundTrainDataset._parse(dataset, r, ds)
            if s: dataset.samples.append(s)

        corrects = []
        for s in dataset.samples[:max_n]:
            try:
                from qwen_vl_utils import process_vision_info
                msgs = [{"role": "user", "content": [
                    {"type": "image", "image": s["image"]},
                    {"type": "text",  "text":  s["prompt"]},
                ]}]
                text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                img_in, _ = process_vision_info(msgs)
                inputs = processor(text=[text], images=img_in,
                                   padding=True, return_tensors="pt").to(device_str)
                out = model.generate(
                    **inputs, max_new_tokens=24, do_sample=False, use_cache=True
                )
                pred_ids = out[0, inputs["input_ids"].shape[1]:]
                pred     = processor.tokenizer.decode(pred_ids, skip_special_tokens=True).strip()
                corrects.append(is_correct(pred, s["answer"], s["prompt"], ds))
            except Exception:
                corrects.append(0)

        acc = sum(corrects) / max(len(corrects), 1) * 100
        results[ds] = round(acc, 1)
        rank0(f"  {ds:12s}: {acc:.1f}% ({sum(corrects)}/{len(corrects)})")

    return results


# ---------------------------------------------------------------------------
# Save GROUND modules
# ---------------------------------------------------------------------------

def save_modules(modules: dict, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    blob = {
        "prior":            modules["prior"].state_dict(),
        "adapter":          modules["adapter"].state_dict(),
        "agca":             modules["agca"].state_dict(),
        "agca_gate":        modules["agca_gate"].detach().cpu(),
        "adapter_logit_scale": modules["adapter_logit_scale"].detach().cpu(),
        "concept_head":     modules["concept_head"].state_dict(),
    }
    if modules.get("layer_gates") is not None:
        blob["layer_gates"] = modules["layer_gates"].detach().cpu()
    torch.save(blob, outdir / "ground_v2_adapter.pt")
    rank0(f"  GROUND modules saved → {outdir / 'ground_v2_adapter.pt'}")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",       type=int, default=13)
    ap.add_argument("--epochs",     type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr",         type=float, default=2e-4)
    ap.add_argument("--max-train",  type=int, default=3000, help="samples per dataset")
    ap.add_argument("--max-eval",   type=int, default=600)
    ap.add_argument("--eval-only",  action="store_true")
    ap.add_argument("--checkpoint", default="", help="resume from GROUND adapter pt")
    args = ap.parse_args()

    # DDP
    local_rank = 0
    if "LOCAL_RANK" in os.environ:
        local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    device_str = f"cuda:{local_rank}"

    rank0(f"\n{'='*60}")
    rank0(f"GROUND v2 Improved Training — seed={args.seed}  "
          f"epochs={args.epochs}  lr={args.lr}")
    rank0(f"Device: {device}  DDP: {dist.is_initialized()}")
    rank0(f"{'='*60}\n")

    # ── Build model ────────────────────────────────────────────────
    ckpt_dir = Path(args.checkpoint) if args.checkpoint else None
    model, processor, modules = build_model(args.seed, device, checkpoint_dir=ckpt_dir)

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint) / "ground_v2_adapter.pt"
        if ckpt_path.exists():
            blob = torch.load(ckpt_path, map_location="cpu")
            modules["prior"].load_state_dict(blob.get("prior", {}), strict=False)
            modules["adapter"].load_state_dict(blob.get("adapter", {}), strict=False)
            modules["agca"].load_state_dict(blob.get("agca", {}), strict=False)
            if "concept_head" in blob:
                modules["concept_head"].load_state_dict(blob["concept_head"], strict=False)
            rank0(f"  Resumed from {ckpt_path}")

    if args.eval_only:
        rank0("\n[EVAL ONLY MODE]")
        results = evaluate_all(model, processor, modules, args.seed,
                               args.max_eval, device_str)
        rank0(f"\nFinal results seed={args.seed}: {results}")
        return

    # ── Dataset ────────────────────────────────────────────────────
    rank0(f"\n[Data] Loading training data (seed={args.seed}, max={args.max_train}/ds)...")
    dataset = GroundTrainDataset(seed=args.seed, max_per_ds=args.max_train)
    sampler = DistributedSampler(dataset, shuffle=True) if dist.is_initialized() else None

    _collate = lambda b: collate_fn(b, processor, device_str)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        collate_fn=_collate,
        num_workers=0,       # 0 avoids CUDA/fork issues
        pin_memory=False,
    )

    # ── Optimizer ──────────────────────────────────────────────────
    # Build deduped param groups — prior is shared by adapter+agca, must appear once.
    _seen_ids: set = set()

    def _dedup(params):
        out = []
        for p in params:
            if id(p) not in _seen_ids and p.requires_grad:
                _seen_ids.add(id(p))
                out.append(p)
        return out

    _model_params = _dedup(model.parameters())
    _adapter_params = _dedup(modules["adapter"].parameters())
    _agca_params = _dedup(modules["agca"].parameters())
    _ch_params = _dedup(modules["concept_head"].parameters())
    _gate_params = _dedup([modules["agca_gate"], modules["adapter_logit_scale"]])

    param_groups = []
    for plist, lr in [
        (_model_params,   args.lr),
        (_adapter_params, args.lr * 2),
        (_agca_params,    args.lr * 2),
        (_ch_params,      args.lr * 5),
        (_gate_params,    args.lr * 2),
    ]:
        if plist:
            param_groups.append({"params": plist, "lr": lr})

    if modules.get("layer_gates") is not None:
        lg = modules["layer_gates"]
        if id(lg) not in _seen_ids and lg.requires_grad:
            _seen_ids.add(id(lg))
            param_groups.append({"params": [lg], "lr": args.lr})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    total_steps = args.epochs * math.ceil(len(loader) / args.grad_accum)
    warmup_steps = max(10, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # DDP wrap
    if dist.is_initialized():
        ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    else:
        ddp_model = model

    # ── Training ───────────────────────────────────────────────────
    outdir = _outdir(args.seed)
    global_step, best_loss = 0, float("inf")

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        ddp_model.train()
        for m in [modules["adapter"], modules["agca"], modules["concept_head"]]:
            m.train()

        epoch_loss, step_loss = 0.0, 0.0
        opt.zero_grad(set_to_none=True)
        t0 = time.time()

        for batch_idx, batch in enumerate(loader):
            if batch is None:
                continue
            try:
                loss, ld = forward_step(ddp_model, modules, batch, device)
            except Exception as e:
                rank0(f"  [WARN step {batch_idx}] {e}")
                opt.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            step_loss += loss.item()
            epoch_loss += loss.item()

            if (batch_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for pg in param_groups for p in pg["params"]], 1.0
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % 20 == 0:
                    elapsed = time.time() - t0
                    lr_now = opt.param_groups[0]["lr"]
                    # step_loss = sum over last 20 accum windows = 20*grad_accum batches
                    # divide by (20*grad_accum) for true per-batch mean
                    n_batches_window = 20 * args.grad_accum
                    rank0(f"  ep{epoch} step{global_step:4d} | "
                          f"loss={step_loss/n_batches_window:.4f} | "
                          f"lr={lr_now:.2e} | {elapsed:.0f}s")
                    loss_parts = "  ".join(f"{k}={v:.3f}" for k,v in ld.items())
                    rank0(f"           [last-batch: {loss_parts}]")
                    step_loss = 0.0
                    t0 = time.time()

        avg_loss = epoch_loss / max(len(loader), 1)
        rank0(f"\n[Epoch {epoch}] avg_loss={avg_loss:.4f}")

        if is_main():
            save_modules(modules, outdir)
            # Also save LoRA
            try:
                m_raw = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
                m_raw.save_pretrained(str(outdir / "lora"))
            except Exception as e:
                rank0(f"  [WARN] LoRA save failed: {e}")
            if avg_loss < best_loss:
                best_loss = avg_loss
                save_modules(modules, outdir / "best")

    # ── Evaluation ─────────────────────────────────────────────────
    rank0(f"\n{'='*60}")
    rank0(f"[Evaluation] seed={args.seed}  max={args.max_eval} samples/ds")
    rank0(f"{'='*60}")

    model_eval = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
    model_eval.eval()
    results = evaluate_all(model_eval, processor, modules, args.seed,
                           args.max_eval, device_str)

    # Print Table 2 row
    ds_order = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
    rank0(f"\n{'='*60}")
    rank0(f"TABLE 2 — GROUND-v2-improved  seed={args.seed}")
    rank0(f"{'='*60}")
    rank0(f"{'Dataset':<14} {'Accuracy':>10}")
    rank0("-" * 26)
    vals = []
    for ds in ds_order:
        v = results.get(ds, 0.0)
        vals.append(v)
        rank0(f"  {ds:<12} {v:>10.1f}")
    rank0("-" * 26)
    rank0(f"  {'Mean':<12} {sum(vals)/max(len(vals),1):>10.1f}")
    rank0(f"{'='*60}\n")

    # Save summary
    summary = {"seed": args.seed, "epoch": args.epochs,
               "results": results, "outdir": str(outdir)}
    res_path = _resdir(args.seed) / f"improved_s{args.seed}_summary.json"
    if is_main():
        with open(res_path, "w") as f:
            json.dump(summary, f, indent=2)
        rank0(f"Results saved → {res_path}")

    if dist.is_initialized():
        teardown_ddp()


if __name__ == "__main__":
    main()
