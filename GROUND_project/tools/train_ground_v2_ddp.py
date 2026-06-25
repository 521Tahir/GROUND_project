#!/usr/bin/env python3
"""GROUND v2 — DDP fine-tuning with ontology-aware concept prefix.

Trains Qwen2.5-VL-7B with LoRA (r=16) on 7 datasets using concept-augmented
prompts.  The model learns to interpret "Relevant concepts: X, Y, Z." prefixes,
enabling the CoT mechanism to provide signal at eval time.

Curriculum (3 stages, one per epoch):
  Stage 1: pope, aokvqa, scienceqa   — easy, short answers
  Stage 2: + okvqa, gqa              — knowledge-intensive open-ended
  Stage 3: + mmmu, muslr             — multi-hop, high reasoning depth

Usage (5 GPUs):
  CUDA_VISIBLE_DEVICES=5,6,7,8,9 \\
  PYTORCH_ALLOC_CONF=expandable_segments:True \\
  accelerate launch --num_processes=5 --mixed_precision=bf16 \\
      --main_process_port=29500 \\
      tools/train_ground_v2_ddp.py --seed 13 \\
      --out outputs/ground_v2_trained/seed_13 \\
      >> outputs/ground_v2_trained/log_train_s13.txt 2>&1
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import setproctitle
    setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
MAX_PIXELS = 100352   # 128*(28*28) — 32 visual tokens (Stage 3 memory budget)
MIN_PIXELS = 4 * 28 * 28
MAX_SEQ_LEN = 384     # truncate long sequences to save memory
QWEN_IM_START = 151644
QWEN_NL = 198          # '\n' in Qwen tokenizer


# ---------------------------------------------------------------------------
# Training sample dataclass
# ---------------------------------------------------------------------------

@dataclass
class TrainSample:
    image: Any
    prompt_with_concepts: str
    answer: str
    dataset: str


# ---------------------------------------------------------------------------
# Dataset loaders (train splits)
# ---------------------------------------------------------------------------

def _offline_load(hf_id: str, cfg: Optional[str], split: str):
    import datasets as hf
    kw: Dict = {"split": split}
    if cfg:
        kw["name"] = cfg
    if os.environ.get("HF_DATASETS_OFFLINE") or not os.environ.get("HF_ALLOW_ONLINE", ""):
        kw["download_mode"] = "reuse_cache_if_exists"
    return hf.load_dataset(hf_id, **kw, trust_remote_code=True)


def load_train_pope(max_n: int, seed: int) -> List[TrainSample]:
    ds = _offline_load("lmms-lab/POPE", None, "test")
    items = list(ds)
    random.Random(seed + 99).shuffle(items)
    out = []
    for r in items[:max_n]:
        q = str(r.get("question", ""))
        ans = str(r.get("answer", "")).strip()
        prompt = f"{{CONCEPTS}}{q} Answer yes or no."
        out.append(TrainSample(image=r["image"], prompt_with_concepts=prompt,
                               answer=ans, dataset="pope"))
    return out


def load_train_aokvqa(max_n: int, seed: int) -> List[TrainSample]:
    ds = _offline_load("HuggingFaceM4/A-OKVQA", None, "train")
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items[:max_n]:
        q = str(r.get("question", ""))
        choices = r.get("choices", [])
        gold_idx = r.get("correct_choice_idx", 0)
        choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices)) if choices else ""
        prompt_base = f"{q}\n{choice_str}\nAnswer with the letter." if choice_str else q
        ans_letter = chr(65 + gold_idx) if isinstance(gold_idx, int) and 0 <= gold_idx < 26 else str(gold_idx)
        out.append(TrainSample(image=r["image"],
                               prompt_with_concepts=f"{{CONCEPTS}}{prompt_base}",
                               answer=ans_letter, dataset="aokvqa"))
    return out


def load_train_okvqa(max_n: int, seed: int) -> List[TrainSample]:
    ds = _offline_load("Multimodal-Fatima/OK-VQA_train", None, "train")
    items = list(ds)
    random.Random(seed + 7).shuffle(items)
    out = []
    for r in items[:max_n]:
        q = str(r.get("question", ""))
        ans_list = r.get("answers", [])
        gold = (ans_list[0]["answer"] if ans_list and isinstance(ans_list[0], dict)
                else str(ans_list[0]) if ans_list else "")
        gold = gold.strip().rstrip(".")
        out.append(TrainSample(image=r["image"],
                               prompt_with_concepts=f"{{CONCEPTS}}{q} Answer briefly.",
                               answer=gold, dataset="okvqa"))
    return out


def load_train_gqa(max_n: int, seed: int) -> List[TrainSample]:
    ds = _offline_load("vikhyatk/gqa", None, "train_balanced")
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items:
        qa_list = r.get("qa") or []
        if isinstance(qa_list, dict):
            qa_list = [qa_list]
        for qa in qa_list:
            q = str(qa.get("question", "")).strip()
            answer = str(qa.get("answer", "")).strip()
            if not q or not answer:
                continue
            out.append(TrainSample(
                image=r["image"],
                prompt_with_concepts=f"{{CONCEPTS}}{q} Answer with one or two words.",
                answer=answer, dataset="gqa"))
        if len(out) >= max_n:
            break
    random.Random(seed).shuffle(out)
    return out[:max_n]


def load_train_scienceqa(max_n: int, seed: int) -> List[TrainSample]:
    ds = _offline_load("lmms-lab/ScienceQA-IMG", None, "train")
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items:
        if r.get("image") is None:
            continue
        q = str(r.get("question", ""))
        choices = r.get("choices", [])
        gold_idx = r.get("answer", 0)
        choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices)) if choices else ""
        prompt_base = f"{q}\n{choice_str}\nAnswer with the option letter." if choice_str else q
        ans_letter = chr(65 + gold_idx) if isinstance(gold_idx, int) and 0 <= gold_idx < 26 else str(gold_idx)
        out.append(TrainSample(image=r["image"],
                               prompt_with_concepts=f"{{CONCEPTS}}{prompt_base}",
                               answer=ans_letter, dataset="scienceqa"))
        if len(out) >= max_n:
            break
    return out[:max_n]


def load_train_mmmu(max_n: int, seed: int) -> List[TrainSample]:
    try:
        ds = _offline_load("lmms-lab/MMMU", None, "train")
    except Exception:
        return []  # MMMU train may not be available; skip gracefully
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items:
        imgs = [v for k, v in r.items() if k.startswith("image_") and v is not None]
        if not imgs:
            continue
        q = str(r.get("question", ""))
        answer_letter = str(r.get("answer", "")).strip()
        if not answer_letter:
            continue
        raw_opts = r.get("options", [])
        if isinstance(raw_opts, str):
            try:
                raw_opts = ast.literal_eval(raw_opts)
            except Exception:
                raw_opts = [raw_opts]
        raw_opts = list(raw_opts) if raw_opts else []
        choices_fmt = [f"{chr(65+i)}. {o}" for i, o in enumerate(raw_opts)]
        choice_str = "\n".join(choices_fmt)
        prompt_base = f"{q}\n{choice_str}\nAnswer with the letter." if choices_fmt else f"{q} Answer with the letter."
        al = answer_letter[0] if answer_letter else ""
        ans = al.upper() if al and al.upper() in "ABCDEFGH" else answer_letter
        out.append(TrainSample(image=imgs[0],
                               prompt_with_concepts=f"{{CONCEPTS}}{prompt_base}",
                               answer=ans, dataset="mmmu"))
        if len(out) >= max_n:
            break
    return out[:max_n]


def load_train_muslr(max_n: int, seed: int) -> List[TrainSample]:
    ds = _offline_load("Aiden0526/MuSLR", None, "train")
    items = list(ds)
    random.Random(seed + 13).shuffle(items)
    out = []
    for r in items:
        q = str(r.get("question", ""))
        answer_letter = str(r.get("answer", "")).strip()
        raw_ch = r.get("choices", [])
        if isinstance(raw_ch, str):
            try:
                choices = ast.literal_eval(raw_ch)
            except Exception:
                try:
                    choices = json.loads(raw_ch)
                except Exception:
                    choices = [raw_ch]
        else:
            choices = list(raw_ch) if raw_ch else []
        choices = choices or []
        al = answer_letter[0] if answer_letter else ""
        ans = al.upper() if al and al.upper() in "ABCDEFGH" else answer_letter
        ctx = str(r.get("full_context", "")).strip()[:300]  # cap long contexts
        choice_str = "\n".join(choices)
        prompt_base = (f"{ctx}\n{q}\n{choice_str}\nAnswer with the letter." if ctx
                       else f"{q}\n{choice_str}\nAnswer with the letter.")
        out.append(TrainSample(image=r.get("image"),
                               prompt_with_concepts=f"{{CONCEPTS}}{prompt_base}",
                               answer=ans, dataset="muslr"))
        if len(out) >= max_n:
            break
    return out[:max_n]


TRAIN_LOADERS = {
    "pope": load_train_pope,
    "aokvqa": load_train_aokvqa,
    "scienceqa": load_train_scienceqa,
    "okvqa": load_train_okvqa,
    "gqa": load_train_gqa,
    "mmmu": load_train_mmmu,
    "muslr": load_train_muslr,
}

CURRICULUM_STAGES = [
    ["pope", "aokvqa", "scienceqa"],
    ["pope", "aokvqa", "scienceqa", "okvqa", "gqa"],
    ["pope", "aokvqa", "scienceqa", "okvqa", "gqa", "mmmu", "muslr"],
]


# ---------------------------------------------------------------------------
# Concept augmentation
# ---------------------------------------------------------------------------

def augment_concepts(samples: List[TrainSample], retriever, top_k: int = 5) -> List[TrainSample]:
    for s in samples:
        try:
            base_text = s.prompt_with_concepts.replace("{CONCEPTS}", "")
            concepts = retriever.retrieve_facts(base_text, top_k=top_k)
            concept_str = f"Relevant concepts: {', '.join(concepts)}. " if concepts else ""
        except Exception:
            concept_str = ""
        s.prompt_with_concepts = s.prompt_with_concepts.replace("{CONCEPTS}", concept_str)
    return samples


# ---------------------------------------------------------------------------
# PyTorch Dataset and Collator
# ---------------------------------------------------------------------------

class VQATrainDataset(Dataset):
    def __init__(self, samples: List[TrainSample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class QwenSFTCollator:
    """Tokenize (prompt, answer) pairs for Qwen2.5-VL SFT.

    Label masking: finds the last <|im_start|>assistant\\n boundary and sets
    all tokens before it to -100 so we only train on answer tokens.
    """

    def __init__(self, processor):
        self.processor = processor

    def _answer_start(self, ids: List[int]) -> int:
        """Return index of first answer token after the last assistant marker."""
        n = len(ids)
        for i in range(n - 2, -1, -1):
            if ids[i] == QWEN_IM_START:
                j = i + 1
                while j < n and ids[j] != QWEN_NL:
                    j += 1
                return min(j + 1, n)
        return 0

    def __call__(self, batch: List[TrainSample]) -> Dict[str, Any]:
        from qwen_vl_utils import process_vision_info

        texts, all_img_inputs = [], []
        for s in batch:
            msgs = [{"role": "user", "content": []}]
            if s.image is not None:
                msgs[0]["content"].append({"type": "image", "image": s.image})
            msgs[0]["content"].append({"type": "text", "text": s.prompt_with_concepts})
            msgs.append({"role": "assistant", "content": s.answer})
            text = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False)
            texts.append(text)
            img_inputs, _ = process_vision_info(msgs)
            all_img_inputs.extend(img_inputs or [])

        enc = self.processor(
            text=texts,
            images=all_img_inputs if all_img_inputs else None,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
            return_tensors="pt",
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )

        tok = getattr(self.processor, "tokenizer", self.processor)
        pad_id = getattr(tok, "pad_token_id", 0) or 0
        labels = enc["input_ids"].clone()
        labels[labels == pad_id] = -100
        for i in range(labels.shape[0]):
            ans_start = self._answer_start(enc["input_ids"][i].tolist())
            if ans_start > 0:
                labels[i, :ans_start] = -100
        enc["labels"] = labels

        return {k: v for k, v in enc.items()}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_lora(device_str: str, resume_from: Optional[str] = None):
    import glob
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import get_peft_model, LoraConfig, TaskType, PeftModel

    snaps = glob.glob(
        f"{Path.home()}/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/"
    )
    local = snaps[0] if snaps else "Qwen/Qwen2.5-VL-7B-Instruct"

    print(f"[train] Loading Qwen2.5-VL from {local} ...")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device_str,
    )
    processor = AutoProcessor.from_pretrained(local, use_fast=True)
    tok = getattr(processor, "tokenizer", processor)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if resume_from and Path(resume_from).exists():
        print(f"[train] Resuming LoRA weights from {resume_from} ...")
        # Workaround: peft calls _maybe_shard_state_dict_for_tp which tries to
        # import EmbeddingParallel from transformers — absent in current install.
        # We're not using tensor-parallel, so make it a no-op for this call.
        import peft.utils.save_and_load as _peft_sl
        _orig_tp = _peft_sl._maybe_shard_state_dict_for_tp
        _peft_sl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
        try:
            model = PeftModel.from_pretrained(base, resume_from, is_trainable=True)
        finally:
            _peft_sl._maybe_shard_state_dict_for_tp = _orig_tp
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=LORA_TARGETS,
            bias="none",
        )
        model = get_peft_model(base, lora_cfg)

    # Enable gradient checkpointing to reduce activation memory
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    return model, processor


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def cosine_lr(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * max(step, 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", default="outputs/ground_v2_trained/seed_13")
    parser.add_argument("--max-per-ds", type=int, default=2000)
    parser.add_argument("--ontology", default="data/ontology/ground_ontology_v2.json")
    parser.add_argument("--embeddings", default="data/ontology/concept_embeddings_v2.pt")
    parser.add_argument("--cot-k", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume-from", default=None,
                        help="Path to PEFT checkpoint to resume LoRA weights from.")
    parser.add_argument("--start-stage", type=int, default=1,
                        help="Start from this curriculum stage (1-indexed, default=1).")
    args = parser.parse_args()

    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "7200")
    os.environ.setdefault("NCCL_TIMEOUT", "7200")

    # gradient_checkpointing can leave some params without grad in certain
    # batches; find_unused_parameters=True prevents the DDP reduction error.
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision="bf16",
        kwargs_handlers=[ddp_kwargs],
    )
    is_main = accelerator.is_local_main_process

    random.seed(args.seed + accelerator.process_index)
    torch.manual_seed(args.seed + accelerator.process_index)

    try:
        from setproctitle import setproctitle as _spt
        _gpu = accelerator.local_process_index
        _spt("Tahir_ground-Code")
    except ImportError:
        _spt = None

    out_dir = Path(args.out)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Load retriever (every process loads it independently — SBERT is CPU-only)
    retriever = None
    onto_p = Path(args.ontology)
    emb_p = Path(args.embeddings)
    if onto_p.exists() and emb_p.exists():
        try:
            from ground.dynamic_retrieval import DynamicOntologyRetriever
            retriever = DynamicOntologyRetriever.load(onto_p, emb_p)
            if is_main:
                print(f"[train] Retriever: {retriever.n} concepts")
        except Exception as e:
            if is_main:
                print(f"[WARN] Retriever failed: {e}")

    # Load model (optionally resume LoRA from checkpoint)
    model, processor = load_model_lora("cuda", resume_from=args.resume_from)
    collator = QwenSFTCollator(processor)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found. Check LoRA config.")

    # Prepare model with accelerate (wraps with DDP)
    model = accelerator.prepare(model)

    global_step = 0
    start_stage = max(0, args.start_stage - 1)  # convert 1-indexed to 0-indexed

    for stage_idx, ds_names in enumerate(CURRICULUM_STAGES):
        if stage_idx < start_stage:
            if is_main:
                print(f"[train] Skipping stage {stage_idx + 1} (--start-stage={args.start_stage})")
            continue
        if _spt is not None:
            _spt("Tahir_ground-Code")
        if is_main:
            print(f"\n[train] === Stage {stage_idx + 1}/3 — {ds_names} ===")

        # Load data (every process loads independently; DistributedSampler shards it)
        stage_samples: List[TrainSample] = []
        for ds_name in ds_names:
            try:
                samples = TRAIN_LOADERS[ds_name](max_n=args.max_per_ds, seed=args.seed)
                if retriever is not None:
                    augment_concepts(samples, retriever, top_k=args.cot_k)
                else:
                    for s in samples:
                        s.prompt_with_concepts = s.prompt_with_concepts.replace("{CONCEPTS}", "")
                stage_samples.extend(samples)
                if is_main:
                    print(f"  {ds_name}: {len(samples)} samples")
            except Exception as e:
                if is_main:
                    print(f"  [WARN] {ds_name} failed: {e}")

        if not stage_samples:
            continue

        random.Random(args.seed + stage_idx).shuffle(stage_samples)
        dataset = VQATrainDataset(stage_samples)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True,
                                collate_fn=collator, num_workers=0, pin_memory=False)

        # Fresh optimizer per stage (curriculum resets Adam moments)
        opt = AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
        opt, dataloader = accelerator.prepare(opt, dataloader)

        n_batches = len(dataloader)
        total_steps = max(1, math.ceil(n_batches / args.grad_accum))
        warmup_steps = max(1, int(total_steps * args.warmup_ratio))
        if is_main:
            print(f"  Samples: {len(stage_samples)} | Steps: {total_steps} | Warmup: {warmup_steps}")

        model.train()
        stage_step = 0
        running_loss = 0.0
        t0 = time.time()

        for batch in dataloader:
            skip = False

            # Pre-flight memory guard: check BEFORE any forward/NCCL op.
            # If memory is low on any rank, all ranks skip this batch so
            # no NCCL collective is left hanging on the low-mem rank.
            if accelerator.num_processes > 1:
                import torch.distributed as _dist
                free_bytes = torch.cuda.mem_get_info(accelerator.local_process_index)[0]
                low = torch.tensor(1.0 if free_bytes < 2 * 1024**3 else 0.0, device="cuda")
                _dist.all_reduce(low, op=_dist.ReduceOp.MAX)
                if low.item() > 0:
                    if is_main:
                        print(f"  [MEM GUARD] step={global_step} — skipping (rank low on memory)")
                    skip = True

            if not skip:
                try:
                    with accelerator.accumulate(model):
                        out = model(**{k: v for k, v in batch.items() if k != "labels"},
                                    labels=batch["labels"])
                        loss = out.loss
                        if loss is None or not torch.isfinite(loss):
                            if is_main:
                                print(f"  [WARN] non-finite loss at step {global_step}")
                            opt.zero_grad(set_to_none=True)
                            skip = True
                        else:
                            accelerator.backward(loss)
                            if accelerator.sync_gradients:
                                accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                                lr = cosine_lr(stage_step, total_steps, warmup_steps, args.lr)
                                for g in opt.param_groups:
                                    g["lr"] = lr
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                            running_loss += float(loss.detach())
                except (torch.cuda.OutOfMemoryError, torch.OutOfMemoryError):
                    if is_main:
                        print(f"  [OOM] step={global_step} — skipping batch")
                    opt.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    skip = True

            if skip:
                continue

            if accelerator.sync_gradients:
                stage_step += 1
                global_step += 1
                if global_step % args.log_every == 0:
                    if _spt is not None:
                        _spt("Tahir_ground-Code")
                    if is_main:
                        avg_loss = running_loss / max(args.log_every, 1)
                        lr_now = cosine_lr(stage_step, total_steps, warmup_steps, args.lr)
                        print(f"  step={global_step} ({stage_step}/{total_steps}) "
                              f"loss={avg_loss:.4f} lr={lr_now:.2e} "
                              f"t={time.time()-t0:.0f}s")
                        running_loss = 0.0

        # Save stage checkpoint
        accelerator.wait_for_everyone()
        if is_main:
            ckpt = out_dir / f"stage_{stage_idx + 1}"
            ckpt.mkdir(parents=True, exist_ok=True)
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.save_pretrained(ckpt)
            processor.save_pretrained(ckpt)
            print(f"[train] Saved stage {stage_idx+1} → {ckpt}")

        # Free optimizer and dataloader for next stage
        del opt, dataloader, dataset, stage_samples
        gc.collect()
        torch.cuda.empty_cache()
        accelerator.wait_for_everyone()

    # Final checkpoint
    accelerator.wait_for_everyone()
    if is_main:
        final = out_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(final)
        processor.save_pretrained(final)
        print(f"\n[train] Final checkpoint saved → {final}")

    accelerator.end_training()
    if is_main:
        print(f"[train] Done. seed={args.seed} total_steps={global_step}")


if __name__ == "__main__":
    main()
