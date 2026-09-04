from __future__ import annotations

import ast
import base64
import io
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from .utils import rank0_print, safe_str


@dataclass
class VQASample:
    dataset: str
    task_type: str
    image: Any
    prompt: str
    answer: str
    choices: Optional[List[str]] = None
    sample_id: Optional[str] = None
    raw: Optional[Dict[str, Any]] = None


def _first_existing(record: Dict[str, Any], fields: Sequence[str]) -> Any:
    for f in fields:
        if f in record and record[f] is not None:
            return record[f]
    return None


def _ensure_image(obj: Any) -> Any:
    if obj is None:
        return Image.new("RGB", (32, 32), color=(255, 255, 255))
    if isinstance(obj, Image.Image):
        return obj.convert("RGB")
    if isinstance(obj, (list, tuple)) and obj:
        return _ensure_image(obj[0])
    if isinstance(obj, dict):
        if "bytes" in obj and obj["bytes"] is not None:
            return Image.open(io.BytesIO(obj["bytes"])).convert("RGB")
        if "path" in obj and obj["path"]:
            return Image.open(obj["path"]).convert("RGB")
    if isinstance(obj, bytes):
        return Image.open(io.BytesIO(obj)).convert("RGB")
    if isinstance(obj, str):
        p = Path(obj)
        if p.exists():
            return Image.open(p).convert("RGB")
        # Some datasets store base64 strings.
        try:
            return Image.open(io.BytesIO(base64.b64decode(obj))).convert("RGB")
        except Exception:
            return Image.new("RGB", (32, 32), color=(255, 255, 255))
    return obj


def _resize_max(img: Any, max_side: int) -> Any:
    """Downscale a PIL image so its longest side <= max_side (keep aspect, no upscaling).
    Used for LLaVA-NeXT to keep anyres tiling to a single tile (bounded token count)."""
    try:
        w, h = img.size
    except Exception:
        return img
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)


def _answer_from_record(answer_obj: Any, choices: Optional[List[str]]) -> str:
    if answer_obj is None:
        return ""
    if isinstance(answer_obj, list):
        if not answer_obj:
            return ""
        # VQA-style answer list: use the first normalized answer.
        first = answer_obj[0]
        if isinstance(first, dict):
            for key in ("answer", "text", "label"):
                if key in first:
                    return safe_str(first[key])
        return safe_str(first)
    if isinstance(answer_obj, dict):
        for key in ("answer", "text", "label", "value"):
            if key in answer_obj:
                return safe_str(answer_obj[key])
        return safe_str(answer_obj)
    if isinstance(answer_obj, int) and choices:
        if 0 <= answer_obj < len(choices):
            return safe_str(choices[answer_obj])
    if isinstance(answer_obj, str) and choices:
        stripped = answer_obj.strip()
        # Accept A/B/C/D or 1/2/3/4 labels.
        if len(stripped) == 1 and stripped.upper().isalpha():
            idx = ord(stripped.upper()) - ord("A")
            if 0 <= idx < len(choices):
                return safe_str(choices[idx])
        if stripped.isdigit():
            idx = int(stripped)
            if 0 <= idx < len(choices):
                return safe_str(choices[idx])
            if 1 <= idx <= len(choices):
                return safe_str(choices[idx - 1])
    return safe_str(answer_obj)


def build_prompt(question: str, choices: Optional[List[str]], task_type: str) -> str:
    question = question.strip()
    if choices:
        labels = [chr(ord("A") + i) for i in range(len(choices))]
        choice_text = "\n".join(f"{lab}. {choice}" for lab, choice in zip(labels, choices))
        return f"{question}\nChoices:\n{choice_text}\nAnswer with the correct option or short answer."
    if task_type == "yes_no":
        return f"{question}\nAnswer yes or no."
    if task_type == "symbolic":
        # MuSLR boolean entailment: the benchmark only accepts True/False, so force
        # a definite verdict instead of hedging ("Unknown"), which always scores 0.
        return f"{question}\nBased only on the context, answer with exactly one word: True or False."
    return f"{question}\nAnswer concisely."


def _coerce_list(obj: Any) -> Any:
    """Parse string-encoded Python/JSON lists, e.g. MMMU options stored as
    "['$6', '$7', '$8', '$9']" or MuSLR choices as '["A. ...", "B. ..."]'."""
    if isinstance(obj, str):
        s = obj.strip()
        if s.startswith("[") and s.endswith("]"):
            for parser in (ast.literal_eval, _json_loads):
                try:
                    parsed = parser(s)
                    if isinstance(parsed, (list, tuple)):
                        return list(parsed)
                except Exception:
                    continue
    return obj


def _json_loads(s: str) -> Any:
    import json
    return json.loads(s)


def _strip_choice_prefix(text: str) -> str:
    """Remove a leading option label like 'A. ' / 'B) ' from a choice string."""
    return re.sub(r"^\s*[A-Za-z][.)]\s*", "", safe_str(text)).strip()


def _flatten_nested(record: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten nested list-of-dicts fields (e.g. GQA's 'qa' list) into the record."""
    out = dict(record)
    for key in ("qa", "qas", "annotations"):
        val = out.get(key)
        if isinstance(val, (list, tuple)) and val and isinstance(val[0], dict):
            for k, v in val[0].items():
                if k not in out:
                    out[k] = v
    return out


def standardize_record(record: Dict[str, Any], recipe: Dict[str, Any]) -> VQASample:
    record = _flatten_nested(record)   # handles GQA qa:[{question,answer,fullAnswer}]
    image = _ensure_image(_first_existing(record, recipe.get("image_fields", ["image"])))
    question = safe_str(_first_existing(record, recipe.get("question_fields", ["question"]))).strip()
    choices_obj = _coerce_list(_first_existing(record, recipe.get("choices_fields", [])))
    choices: Optional[List[str]] = None
    if isinstance(choices_obj, dict):
        choices = [safe_str(v) for _, v in sorted(choices_obj.items())]
    elif isinstance(choices_obj, (list, tuple)):
        choices = [safe_str(v) for v in choices_obj]
    # Strip any embedded "A. " / "B) " prefixes so build_prompt re-labels cleanly.
    if choices:
        choices = [_strip_choice_prefix(c) for c in choices]
    answer_obj = _first_existing(record, recipe.get("answer_fields", ["answer"]))
    answer = _answer_from_record(answer_obj, choices).strip()
    if not question:
        # MuSLR and some symbolic datasets may use text/rule fields.
        fallback = []
        for key in ("query", "text", "premise", "rules", "statement"):
            if key in record:
                fallback.append(safe_str(record[key]))
        question = "\n".join(fallback).strip() or "What is the correct answer?"
    task_type = recipe.get("task_type", "vqa")
    # Prepend logical-reasoning context (e.g. MuSLR premises) so the model can reason.
    context_obj = _first_existing(record, ["full_context", "context", "premises", "rules"])
    context = safe_str(context_obj).strip() if context_obj is not None else ""
    if context and context.lower() not in question.lower():
        question = f"Context:\n{context}\n\nQuestion: {question}"
    sample_id = safe_str(_first_existing(record, ["id", "question_id", "sample_id", "index"])).strip() or None
    return VQASample(
        dataset=recipe.get("name", "unknown"),
        task_type=task_type,
        image=image,
        prompt=build_prompt(question, choices, task_type),
        answer=answer,
        choices=choices,
        sample_id=sample_id,
        raw=record,
    )


class HFDatasetWrapper(Dataset[VQASample]):
    def __init__(self, recipe: Dict[str, Any], split: str, max_samples: Optional[int], cache_dir: Optional[str] = None, streaming: bool = False, offset: int = 0, fold: Optional[Dict[str, int]] = None, fold_role: Optional[str] = None) -> None:
        super().__init__()
        try:
            from datasets import load_dataset
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("Please install datasets>=3.0.0") from exc
        self.recipe = recipe
        self.split = split
        hf_id = recipe["hf_id"]
        kwargs: Dict[str, Any] = {
            "split": split,
            "cache_dir": cache_dir,
            "streaming": streaming,
            "trust_remote_code": bool(recipe.get("trust_remote_code", False)),
        }
        config_name = recipe.get("config_name")
        try:
            if config_name:
                ds = load_dataset(hf_id, config_name, **kwargs)
            else:
                ds = load_dataset(hf_id, **kwargs)
        except Exception as exc:
            raise RuntimeError(f"Failed to load dataset {hf_id} split={split}. Override config fields if the HF schema changed. Original error: {exc}") from exc
        if streaming:
            # offset not supported for streaming; skip then take.
            if offset:
                ds = ds.skip(offset)
            ds = list(ds.take(max_samples or 1000000))
        elif fold is not None:
            # k-fold CV: select this fold's train/test indices from the FULL split,
            # ignoring offset/max windowing so train and test partitions are exact.
            tr, te = fold_indices(len(ds), fold["n_folds"], fold["fold_idx"], fold["seed"])
            idx = tr if fold_role == "train" else te
            ds = ds.select(idx)
        else:
            total = len(ds)
            import os as _os
            import numpy as _np
            subset_seed = _os.environ.get("GROUND_EVAL_SUBSET_SEED")
            if subset_seed is not None and max_samples is not None:
                # Seed-resampled evaluation subset (multi-seed protocol for
                # deterministic zero-shot baselines): draw max_samples rows
                # uniformly from the split instead of the fixed window.
                rng = _np.random.default_rng(int(subset_seed))
                idx = sorted(rng.permutation(total)[: int(max_samples)].tolist())
                ds = ds.select(idx)
            else:
                start = min(int(offset), total)
                if max_samples is not None:
                    end = min(start + int(max_samples), total)
                else:
                    end = total
                ds = ds.select(range(start, end))
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> VQASample:
        return standardize_record(dict(self.ds[idx]), self.recipe)


def fold_indices(total: int, n_folds: int, fold_idx: int, seed: int) -> Tuple[List[int], List[int]]:
    """Deterministic k-fold split. Returns (train_idx, test_idx) for fold `fold_idx`.
    Used by BOTH training (build_datasets) and eval so the held-out fold is identical."""
    import numpy as _np
    perm = _np.random.default_rng(seed).permutation(total)
    folds = _np.array_split(perm, n_folds)
    test = sorted(int(i) for i in folds[fold_idx])
    train = sorted(int(i) for k in range(n_folds) if k != fold_idx for i in folds[k])
    return train, test


def _kfold_from_env() -> Optional[Dict[str, int]]:
    n = os.environ.get("GROUND_KFOLD_N")
    if not n:
        return None
    return {"n_folds": int(n), "fold_idx": int(os.environ.get("GROUND_KFOLD_IDX", 0)),
            "seed": int(os.environ.get("GROUND_KFOLD_SEED", 1234))}


def build_datasets(config: Dict[str, Any], split_kind: str) -> Dataset[VQASample]:
    data_cfg = config.get("data", {})
    cache_dir = config.get("cache_dir")
    streaming = bool(data_cfg.get("streaming", False))
    # split_kind: train -> training; eval/val -> validation; test -> held-out test
    max_key = {
        "train": "max_train_samples_per_dataset",
        "eval": "max_eval_samples_per_dataset",
        "val": "max_eval_samples_per_dataset",
        "test": "max_test_samples_per_dataset",
    }.get(split_kind, "max_eval_samples_per_dataset")
    split_key = {"train": "split_train", "eval": "split_eval",
                 "val": "split_eval", "test": "split_test"}.get(split_kind, "split_eval")
    max_samples = data_cfg.get(max_key)
    # When a dataset has no held-out split (split_train == split_eval/split_test), the
    # eval/test windows are the FIRST `max_eval`/`max_test` rows. To avoid training on
    # those exact rows (test-set leakage), training is OFFSET past the eval+test window
    # so the train samples are disjoint from everything evaluated. Datasets with a real
    # separate train split (aokvqa/scienceqa/gqa) get offset 0.
    eval_n = int(data_cfg.get("max_eval_samples_per_dataset", 0) or 0)
    test_n = int(data_cfg.get("max_test_samples_per_dataset", 0) or 0)
    kfold = _kfold_from_env()
    fold_role = "train" if split_kind == "train" else "test"
    datasets: List[Dataset[VQASample]] = []
    for recipe in data_cfg.get("datasets", []):
        # Test falls back to the validation split when no labeled test split exists.
        split = recipe.get(split_key) or (recipe.get("split_eval") if split_kind == "test" else None)
        if not split:
            continue
        offset = 0
        if split_kind == "train":
            s_train = recipe.get("split_train")
            s_eval = recipe.get("split_eval")
            s_test = recipe.get("split_test") or s_eval  # test falls back to eval
            # collision with eval and/or test on the same underlying split
            holdout = 0
            if s_train == s_eval:
                holdout = max(holdout, eval_n)
            if s_train == s_test:
                holdout = max(holdout, eval_n)  # val/test share the first window for these
            offset = holdout
        try:
            datasets.append(HFDatasetWrapper(recipe, split=split, max_samples=max_samples, cache_dir=cache_dir, streaming=streaming, offset=offset, fold=kfold, fold_role=fold_role))
            tag = f"fold={kfold['fold_idx']}/{kfold['n_folds']}({fold_role})" if kfold else f"offset={offset}"
            rank0_print(f"Loaded {recipe.get('name')} split={split} max={max_samples} {tag}")
        except Exception as exc:
            rank0_print(f"[WARN] Skipping dataset {recipe.get('name')} because it failed to load: {exc}")
    if not datasets:
        raise RuntimeError("No datasets loaded. Check internet/cache/Hugging Face dataset names.")
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def qwen_messages(image: Any, prompt: str, answer: Optional[str] = None) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def mllama_messages(prompt: str, answer: Optional[str] = None) -> List[Dict[str, Any]]:
    """Llama-3.2-Vision (Mllama) chat format. The image is passed separately to the
    processor; the content carries an {'type':'image'} placeholder -> <|image|>."""
    messages: List[Dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


class GroundCollator:
    def __init__(self, processor: Any, model_type: str = "auto", train: bool = True, max_length: Optional[int] = None) -> None:
        self.processor = processor
        self.model_type = model_type
        self.train = train
        self.max_length = max_length

    def _format_text(self, sample: VQASample, include_answer: bool) -> str:
        answer = sample.answer if include_answer else None
        mt = self.model_type.lower()
        if hasattr(self.processor, "apply_chat_template") and "qwen" in mt:
            return self.processor.apply_chat_template(
                qwen_messages(sample.image, sample.prompt, answer=answer),
                tokenize=False,
                add_generation_prompt=not include_answer,
            )
        if hasattr(self.processor, "apply_chat_template") and ("mllama" in mt or "llama_vision" in mt):
            return self.processor.apply_chat_template(
                mllama_messages(sample.prompt, answer=answer),
                tokenize=False,
                add_generation_prompt=not include_answer,
            )
        if hasattr(self.processor, "apply_chat_template") and include_answer:
            messages = [
                {"role": "user", "content": f"<image>\n{sample.prompt}"},
                {"role": "assistant", "content": sample.answer},
            ]
            return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if "llava" in self.model_type.lower():
            text = f"USER: <image>\n{sample.prompt}\nASSISTANT:"
            if include_answer:
                text += f" {sample.answer}"
            return text
        text = f"<image>\n{sample.prompt}"
        if include_answer:
            text += f"\n{sample.answer}"
        return text

    def __call__(self, samples: Sequence[VQASample]) -> Dict[str, Any]:
        include_answer = self.train
        texts = [self._format_text(s, include_answer=include_answer) for s in samples]
        images = [s.image for s in samples]
        mt = self.model_type.lower()
        is_llava_next = "next" in mt or "v1.6" in mt or "v1_6" in mt
        # LLaVA-NeXT uses anyres tiling: the processor expands <image> into a large,
        # variable number of placeholder tokens. Two failure modes follow: (a) full-res
        # anyres explodes the sequence (OOM), and (b) truncation=max_length chops some
        # image placeholders, desyncing them from the image features (token-count
        # mismatch). Fix: downscale to a single ~336px tile and never truncate.
        if is_llava_next:
            images = [_resize_max(im, 336) for im in images]
        # Generation (eval/test) needs LEFT padding so every sequence's real last
        # token is at position -1 — this is what makes batched decoding correct and
        # lets us raise the batch size to fill GPU memory. Training uses right pad.
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "right" if self.train else "left"
        kwargs: Dict[str, Any] = {
            "text": texts,
            "images": images,
            "return_tensors": "pt",
            "padding": True,
        }
        if self.max_length and not is_llava_next:
            kwargs["truncation"] = True
            kwargs["max_length"] = self.max_length
        # Cap visual tokens for Qwen2.5-VL to prevent OOM from native-res images.
        # max_pixels=200704 = 256*(28*28) → ≤256 patches → ≤64 visual tokens after pool.
        if "qwen" in self.model_type.lower():
            kwargs["min_pixels"] = 4 * 28 * 28    # 3136 — keep image meaningful
            kwargs["max_pixels"] = 256 * 28 * 28  # 200704 — 64 visual tokens
        batch = self.processor(**kwargs)
        if self.train:
            labels = batch["input_ids"].clone()
            pad_id = getattr(getattr(self.processor, "tokenizer", None), "pad_token_id", None)
            if pad_id is None:
                pad_id = 0
            labels[labels == pad_id] = -100
            batch["labels"] = labels
        batch["meta"] = [
            {
                "dataset": s.dataset,
                "task_type": s.task_type,
                "answer": s.answer,
                "choices": s.choices,
                "sample_id": s.sample_id,
                "prompt": s.prompt,
            }
            for s in samples
        ]
        return batch


def build_dataloader(dataset: Dataset[VQASample], collator: GroundCollator, config: Dict[str, Any], split_kind: str) -> torch.utils.data.DataLoader:
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    batch_size = int(train_cfg.get("train_batch_size_per_device" if split_kind == "train" else "eval_batch_size_per_device", 1))
    num_workers = int(data_cfg.get("num_workers", 4))
    prefetch_factor = int(data_cfg.get("prefetch_factor", 2)) if num_workers > 0 else None
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split_kind == "train"),
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor,
        drop_last=(split_kind == "train"),
    )
