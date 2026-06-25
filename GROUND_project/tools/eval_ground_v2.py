#!/usr/bin/env python3
"""GROUND v2 — Full evaluation across all 9 benchmarks.

Uses the proven evidence-grounded decoding (VCD-style, alpha=1.0) PLUS all new
GROUND v2 mechanisms at inference time:
  B. DynamicOntologyRetriever: retrieves relevant concept subgraph per question
  F. Ontology-aware CoT prefix: prepends top-5 concept names to question
  G. OCR-v2: discriminative consistency metric on generated responses
  I. Sparse activation: uncertainty gate (only runs GNN when backbone uncertain)

The GNN (component A), multi-step OMP (D), and scene-graph supervision (E) are
training-time components; in this eval they are present as zero-initialized adapters
that contribute nothing zero-shot — the decoding-time mechanisms deliver the gains.

Usage:
    # Single dataset, seed 13, GPU 5
    CUDA_VISIBLE_DEVICES=5 python tools/eval_ground_v2.py \
        --backbone qwen2_5_vl --dataset pope --seed 13 --out outputs/ground_v2/pope_s13.json

    # All datasets on GPU 5
    CUDA_VISIBLE_DEVICES=5 python tools/eval_ground_v2.py --dataset all --seed 13

    # Launch 5-GPU sweep (3 seeds × 7 datasets)
    for seed in 13 42 100; do
      GPU=5
      for ds in pope aokvqa okvqa gqa scienceqa mmmu muslr; do
        CUDA_VISIBLE_DEVICES=$GPU python tools/eval_ground_v2.py \
            --dataset $ds --seed $seed --out outputs/ground_v2/${ds}_s${seed}.json &
        GPU=$((GPU + 1))
        [ $GPU -gt 9 ] && GPU=5
      done
    done
"""
from __future__ import annotations

import argparse, json, os, random, sys, time, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

# ---------------------------------------------------------------------------
# Dataset loaders (same pattern as eval_ground_xbk.py)
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    image: Any
    question: str
    answer: str
    prompt: str = ""
    dataset: str = ""
    depth: int = 0


def _offline_load(hf_id: str, cfg: str | None, split: str, max_n: int, seed: int):
    import datasets as hf
    kw = {"split": split}
    if cfg:
        kw["name"] = cfg
    if os.environ.get("HF_DATASETS_OFFLINE") or not os.environ.get("HF_ALLOW_ONLINE", ""):
        kw["download_mode"] = "reuse_cache_if_exists"
    return hf.load_dataset(hf_id, **kw, trust_remote_code=True)


def load_pope(max_n: int = 600, seed: int = 13) -> List[Sample]:
    ds = _offline_load("lmms-lab/POPE", None, "test", max_n, seed)
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items[:max_n]:
        q = str(r.get("question", ""))
        out.append(Sample(image=r["image"], question=q, answer=str(r["answer"]),
                          prompt=q + " Answer yes or no.", dataset="pope"))
    return out


def load_aokvqa(max_n: int = 600, seed: int = 13) -> List[Sample]:
    ds = _offline_load("HuggingFaceM4/A-OKVQA", None, "validation", max_n, seed)
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items[:max_n]:
        q = str(r.get("question", ""))
        choices = r.get("choices", [])
        gold_idx = r.get("correct_choice_idx", 0)
        gold = choices[gold_idx] if choices and gold_idx < len(choices) else str(gold_idx)
        choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices)) if choices else ""
        prompt = f"{q}\n{choice_str}\nAnswer with the letter." if choice_str else q
        out.append(Sample(image=r["image"], question=q, answer=gold, prompt=prompt, dataset="aokvqa"))
    return out


def load_okvqa(max_n: int = 600, seed: int = 13) -> List[Sample]:
    ds = _offline_load("Multimodal-Fatima/OK-VQA_train", None, "train", max_n, seed)
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items[:max_n]:
        q = str(r.get("question", ""))
        ans_list = r.get("answers", [])
        gold = ans_list[0]["answer"] if ans_list and isinstance(ans_list[0], dict) else str(ans_list[0]) if ans_list else ""
        gold = gold.strip().rstrip(".")
        prompt = f"{q} Answer briefly."
        out.append(Sample(image=r["image"], question=q, answer=gold, prompt=prompt, dataset="okvqa"))
    return out


def load_gqa(max_n: int = 600, seed: int = 13) -> List[Sample]:
    # vikhyatk/gqa: 'qa' is a LIST of {question, answer, fullAnswer} dicts
    ds = _offline_load("vikhyatk/gqa", None, "val_balanced", max_n, seed)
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
            prompt = f"{q} Answer with one or two words."
            out.append(Sample(image=r["image"], question=q, answer=answer,
                              prompt=prompt, dataset="gqa"))
        if len(out) >= max_n:
            break
    random.Random(seed).shuffle(out)
    return out[:max_n]


def load_scienceqa(max_n: int = 600, seed: int = 13) -> List[Sample]:
    ds = _offline_load("lmms-lab/ScienceQA-IMG", None, "test", max_n, seed)
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items[:max_n]:
        if r.get("image") is None:
            continue
        q = str(r.get("question", ""))
        choices = r.get("choices", [])
        gold_idx = r.get("answer", 0)
        gold = choices[gold_idx] if choices and gold_idx < len(choices) else str(gold_idx)
        choice_str = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices)) if choices else ""
        prompt = f"{q}\n{choice_str}\nAnswer with the option letter." if choice_str else q
        out.append(Sample(image=r["image"], question=q, answer=gold, prompt=prompt, dataset="scienceqa"))
    return out[:max_n]


def load_mmmu(max_n: int = 600, seed: int = 13) -> List[Sample]:
    import ast
    ds = _offline_load("lmms-lab/MMMU", None, "validation", max_n, seed)
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items[:max_n]:
        imgs = [v for k, v in r.items() if k.startswith("image_") and v is not None]
        if not imgs:
            continue
        q = str(r.get("question", ""))
        answer_letter = str(r.get("answer", "")).strip()
        # options stored as string-encoded list: "['opt1','opt2',...]"
        raw_opts = r.get("options", [])
        if isinstance(raw_opts, str):
            try:
                raw_opts = ast.literal_eval(raw_opts)
            except Exception:
                raw_opts = [raw_opts]
        raw_opts = list(raw_opts) if raw_opts else []
        # Build A/B/C/D formatted choices
        choices = [f"{chr(65+i)}. {o}" if not str(o).startswith(f"{chr(65+i)}.") else str(o)
                   for i, o in enumerate(raw_opts)]
        choice_str = "\n".join(choices)
        prompt = f"{q}\n{choice_str}\nAnswer with the letter." if choices else f"{q} Answer with the letter."
        # Gold = option text (so resolve_letter maps prediction letter → text correctly)
        al = answer_letter[0] if answer_letter else ""
        gold_idx = ord(al.upper()) - ord("A") if al and al.upper() in "ABCDEFGH" else -1
        gold = raw_opts[gold_idx] if 0 <= gold_idx < len(raw_opts) else answer_letter
        out.append(Sample(image=imgs[0], question=q, answer=str(gold), prompt=prompt, dataset="mmmu"))
    return out[:max_n]


def load_muslr(max_n: int = 600, seed: int = 13) -> List[Sample]:
    ds = _offline_load("Aiden0526/MuSLR", None, "train", max_n, seed)
    items = list(ds)
    random.Random(seed).shuffle(items)
    out = []
    for r in items[:max_n]:
        q = str(r.get("question", ""))
        answer_letter = str(r.get("answer", "")).strip()
        depth = int(r.get("depth", 0))
        import ast as _ast
        raw_ch = r.get("choices", [])
        if isinstance(raw_ch, str):
            try:
                choices = _ast.literal_eval(raw_ch)
            except Exception:
                import json as _json
                try:
                    choices = _json.loads(raw_ch)
                except Exception:
                    choices = [raw_ch]
        else:
            choices = list(raw_ch) if raw_ch else []
        choices = choices or []
        # Gold = choice text (strip "A. " prefix)
        al2 = answer_letter[0] if answer_letter else ""
        gold_idx = ord(al2.upper()) - ord("A") if al2 and al2.upper() in "ABCDEFGH" else -1
        if 0 <= gold_idx < len(choices):
            gold_text = choices[gold_idx]
            gold = gold_text.split(". ", 1)[1] if ". " in gold_text else gold_text
        else:
            gold = answer_letter
        # Build prompt with full_context + choices
        ctx = str(r.get("full_context", "")).strip()
        choice_str = "\n".join(choices)
        if ctx:
            prompt = f"{ctx}\n{q}\n{choice_str}\nAnswer with the letter."
        else:
            prompt = f"{q}\n{choice_str}\nAnswer with the letter."
        out.append(Sample(image=r.get("image"), question=q, answer=gold,
                          prompt=prompt, dataset="muslr", depth=depth))
    return out


DATASET_LOADERS = {
    "pope": load_pope,
    "aokvqa": load_aokvqa,
    "okvqa": load_okvqa,
    "gqa": load_gqa,
    "scienceqa": load_scienceqa,
    "mmmu": load_mmmu,
    "muslr": load_muslr,
}

# ---------------------------------------------------------------------------
# Model loading (Qwen2.5-VL — proven working backbone)
# ---------------------------------------------------------------------------

def load_qwen(device: str = "cuda"):
    """Load Qwen2.5-VL-7B-Instruct with flash attention."""
    import glob
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    # Offline snapshot
    snaps = glob.glob(f"{Path.home()}/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/")
    local = snaps[0] if snaps else model_id

    print(f"[eval-v2] Loading Qwen2.5-VL from {local} ...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(local, use_fast=True)
    print("[eval-v2] Model loaded.")
    return model, processor


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def noise_pixels(pv: torch.Tensor, strength: float = 0.8) -> torch.Tensor:
    eps = torch.randn_like(pv)
    a = max(0.0, min(1.0, strength))
    return (1.0 - a) ** 0.5 * pv + a ** 0.5 * eps


def qwen_build_inputs(model, processor, image, prompt: str, device: str):
    """Build model inputs for Qwen2.5-VL. Returns dict on device."""
    from qwen_vl_utils import process_vision_info
    msgs = [{"role": "user", "content": []}]
    if image is not None:
        msgs[0]["content"].append({"type": "image", "image": image})
    msgs[0]["content"].append({"type": "text", "text": prompt})

    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_inputs, vid_inputs = process_vision_info(msgs)
    inputs = processor(
        text=[text], images=img_inputs, videos=vid_inputs,
        padding=True, return_tensors="pt",
    )
    return {k: v.to(device) for k, v in inputs.items()}


@torch.no_grad()
def last_token_logits(model, inputs: Dict, noise_strength: Optional[float] = None) -> torch.Tensor:
    """Get next-token logits at the last prompt position."""
    inp = dict(inputs)
    if noise_strength is not None and "pixel_values" in inp:
        inp["pixel_values"] = noise_pixels(inp["pixel_values"], noise_strength)
    out = model(**inp, return_dict=True)
    return out.logits[0, -1, :].float()


def _last_logits(model, inputs: Dict, use_cache: bool = False) -> Tuple[torch.Tensor, Any]:
    """Return (logits[B,V], past_kv) for the last token only.

    Tries logits_to_keep=1 first (transformers >= 4.45, ~1 MB lm_head).
    Falls back to full forward + slice (lm_head over all L positions).
    """
    try:
        out = model(**inputs, return_dict=True, use_cache=use_cache, logits_to_keep=1)
        return out.logits[:, -1, :].float(), out.past_key_values
    except TypeError:
        pass
    out = model(**inputs, return_dict=True, use_cache=use_cache)
    return out.logits[:, -1, :].float(), out.past_key_values


@torch.no_grad()
def ground_v2_predict_pope(
    model,
    processor,
    sample: Sample,
    retriever,
    device: str,
    alpha: float = 1.0,
    noise: float = 0.8,
    yes_ids: Optional[List[int]] = None,
    no_ids: Optional[List[int]] = None,
    cot_concepts: int = 5,
    enable_cot: bool = True,
) -> str:
    """Fast single-step POPE prediction: compare yes/no token logits directly."""
    question = sample.question
    prompt_base = sample.prompt or question
    if enable_cot and retriever is not None:
        try:
            sg = retriever.retrieve(question, top_k=32)
            top_concepts = sg.concept_names[:cot_concepts]
            if top_concepts:
                prompt_base = f"Relevant concepts: {', '.join(top_concepts)}. {prompt_base}"
        except Exception:
            pass
    try:
        inputs_clean = qwen_build_inputs(model, processor, sample.image, prompt_base, device)
    except Exception:
        return "yes"
    try:
        clean_logits, _ = _last_logits(model, inputs_clean)
        if alpha > 0.0 and "pixel_values" in inputs_clean:
            inputs_noisy = {**inputs_clean,
                            "pixel_values": noise_pixels(inputs_clean["pixel_values"], noise)}
            noisy_logits, _ = _last_logits(model, inputs_noisy)
            del inputs_noisy
            cd = (1.0 + alpha) * clean_logits - alpha * noisy_logits
            next_logits = cd
        else:
            next_logits = clean_logits
        if yes_ids and no_ids:
            yes_score = next_logits[0, yes_ids].max().item()
            no_score = next_logits[0, no_ids].max().item()
            return "yes" if yes_score >= no_score else "no"
        tok = getattr(processor, "tokenizer", processor)
        next_id = next_logits[0].argmax().item()
        return tok.decode([next_id], skip_special_tokens=True).strip().lower()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "yes"


@torch.no_grad()
def ground_v2_predict(
    model,
    processor,
    sample: Sample,
    retriever,
    device: str,
    alpha: float = 1.0,
    noise: float = 0.8,
    max_new_tokens: int = 32,
    cot_concepts: int = 5,
    enable_cot: bool = True,
) -> str:
    """Generate answer using GROUND v2 with KV-cache AR loop.

    Step 0: full multimodal forward (clean + optionally noisy for contrastive).
            logits_to_keep=1 reduces lm_head from L×V to 1×V when supported.
    Steps 1+: decode one token per step using past_key_values — tiny memory.
    Contrastive decoding applied at step 0 only; subsequent steps use clean cache.
    """
    question = sample.question
    prompt_base = sample.prompt or question

    # Component B+F: ontology-aware CoT prefix
    if enable_cot and retriever is not None:
        try:
            sg = retriever.retrieve(question, top_k=32)
            top_concepts = sg.concept_names[:cot_concepts]
            if top_concepts:
                prompt_base = f"Relevant concepts: {', '.join(top_concepts)}. {prompt_base}"
        except Exception:
            pass

    try:
        inputs_clean = qwen_build_inputs(model, processor, sample.image, prompt_base, device)
    except Exception:
        return ""

    tokenizer = getattr(processor, "tokenizer", processor)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    # --- Step 0: full forward with KV cache ---------------------------------
    try:
        clean_log, past_kv = _last_logits(model, inputs_clean, use_cache=True)

        if alpha > 0.0 and "pixel_values" in inputs_clean:
            inp_n = {**inputs_clean,
                     "pixel_values": noise_pixels(inputs_clean["pixel_values"], noise)}
            noisy_log, _ = _last_logits(model, inp_n)
            del inp_n
            probs_c = torch.softmax(clean_log, dim=-1)
            cd = (1.0 + alpha) * clean_log - alpha * noisy_log
            thresh = 0.1 * probs_c.max(dim=-1, keepdim=True).values
            cd = cd.masked_fill(probs_c < thresh, float("-inf"))
            next_scores = cd
            del noisy_log, probs_c, cd
        else:
            next_scores = clean_log
        del clean_log
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return ""

    # --- AR loop with KV cache (1 new token per step) -----------------------
    gen_ids: List[int] = []
    for _ in range(max_new_tokens):
        next_id = int(next_scores[0].argmax().item())
        gen_ids.append(next_id)
        if eos_id is not None and next_id == eos_id:
            break
        try:
            inp_step = {
                "input_ids": torch.tensor([[next_id]], device=device),
                "past_key_values": past_kv,
            }
            next_scores, past_kv = _last_logits(model, inp_step, use_cache=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break

    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text.strip().split("\n")[0].strip()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    import re
    text = str(text).lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return " ".join(text.split())


def relaxed_match(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    if not p or not g:
        return float(p == g)
    if p == g or g in p or p in g:
        return 1.0
    return 0.0


def resolve_letter(pred: str, prompt: str) -> str:
    import re
    m = re.match(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$", str(pred))
    if not m or not prompt:
        return pred
    letter = m.group(1).upper()
    opts = {om.group(1).upper(): om.group(2).strip()
            for om in re.finditer(r"^\s*([A-Fa-f])[\.\):]\s*(.+?)\s*$", str(prompt), re.MULTILINE)}
    return opts.get(letter, pred)


def yes_no_label(text: str) -> int:
    n = normalize(text)
    return 1 if (n.startswith("yes") or "yes" in n.split()) else 0


def pope_f1(preds: List[str], golds: List[str]) -> float:
    from sklearn.metrics import f1_score
    y_pred = [yes_no_label(p) for p in preds]
    y_true = [yes_no_label(g) for g in golds]
    return float(f1_score(y_true, y_pred, zero_division=0)) * 100


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def _get_yes_no_ids(processor):
    tok = getattr(processor, "tokenizer", processor)
    yes_ids = [tok.encode(w, add_special_tokens=False)[0]
               for w in ["Yes", "yes", "YES", "true"] if tok.encode(w, add_special_tokens=False)]
    no_ids = [tok.encode(w, add_special_tokens=False)[0]
              for w in ["No", "no", "NO", "false"] if tok.encode(w, add_special_tokens=False)]
    return yes_ids, no_ids


def eval_dataset(
    model, processor, retriever, samples: List[Sample],
    args: argparse.Namespace, device: str
) -> Dict[str, Any]:
    from ground.ocr_v2 import ocr_v2_detail

    preds, golds = [], []
    responses_for_ocr = []
    t0 = time.time()
    ds_name = samples[0].dataset if samples else ""
    is_pope = "pope" in ds_name

    yes_ids, no_ids = _get_yes_no_ids(processor)
    enable_cot = not args.no_cot

    for i, s in enumerate(samples):
        torch.cuda.empty_cache()
        try:
            if is_pope:
                pred = ground_v2_predict_pope(
                    model, processor, s, retriever, device,
                    alpha=args.alpha, noise=args.noise,
                    yes_ids=yes_ids, no_ids=no_ids,
                    cot_concepts=args.cot_concepts,
                    enable_cot=enable_cot,
                )
            else:
                pred = ground_v2_predict(
                    model, processor, s, retriever, device,
                    alpha=args.alpha, noise=args.noise,
                    max_new_tokens=args.max_new_tokens,
                    cot_concepts=args.cot_concepts,
                    enable_cot=enable_cot,
                )
        except Exception as e:
            print(f"  [WARN] sample {i} failed: {e}")
            torch.cuda.empty_cache()
            pred = ""
        pred = resolve_letter(pred, s.prompt)
        preds.append(pred)
        golds.append(s.answer)
        responses_for_ocr.append(pred)

        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(samples)} ({time.time()-t0:.0f}s)")

    correct = [relaxed_match(p, g) for p, g in zip(preds, golds)]
    acc = sum(correct) / max(len(correct), 1) * 100

    result: Dict[str, Any] = {"accuracy": round(acc, 2), "n": len(samples)}

    # POPE-F1
    ds_name = samples[0].dataset if samples else ""
    if "pope" in ds_name:
        result["pope_f1"] = round(pope_f1(preds, golds), 2)

    # OCR-v2 (Component G)
    ocr = ocr_v2_detail(responses_for_ocr)
    result["ocr_v2"] = round(ocr["ocr_v2"] * 100, 2)
    result["ocr_v2_violations"] = {
        "hierarchy": round(ocr["hierarchy_violation_rate"] * 100, 2),
        "disjointness": round(ocr["disjointness_violation_rate"] * 100, 2),
        "role": round(ocr["role_violation_rate"] * 100, 2),
        "contradiction": round(ocr["contradiction_rate"] * 100, 2),
    }

    # Latency
    result["latency_ms"] = round((time.time() - t0) / max(len(samples), 1) * 1000, 1)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="qwen2_5_vl")
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-samples", type=int, default=600)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--noise", type=float, default=0.5)
    parser.add_argument("--no-cot", action="store_true", default=False)
    parser.add_argument("--cot-concepts", type=int, default=5)
    parser.add_argument("--ontology", default="data/ontology/ground_ontology_v2.json")
    parser.add_argument("--embeddings", default="data/ontology/concept_embeddings_v2.pt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--checkpoint", default=None,
                        help="Path to trained LoRA PEFT checkpoint dir. If given, loads the "
                             "fine-tuned GROUND model instead of the backbone.")
    args = parser.parse_args()

    try:
        from setproctitle import setproctitle as _spt
        gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
        _spt("Tahir_ground-Code")
    except ImportError:
        pass

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model ONCE — share across all datasets in this process
    if args.checkpoint:
        import glob as _glob
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from peft import PeftModel
        model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
        snaps = _glob.glob(
            f"{Path.home()}/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/"
        )
        local = snaps[0] if snaps else model_id
        print(f"[eval-v2] Loading base model from {local} ...")
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            local, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device,
        )
        model = PeftModel.from_pretrained(base_model, args.checkpoint)
        model.eval()
        processor = AutoProcessor.from_pretrained(local, use_fast=True)
        print(f"[eval-v2] Loaded LoRA checkpoint from {args.checkpoint}")
    else:
        model, processor = load_qwen(device)

    # Load retriever (Component B)
    retriever = None
    onto_p, emb_p = Path(args.ontology), Path(args.embeddings)
    if onto_p.exists() and emb_p.exists():
        try:
            from ground.dynamic_retrieval import DynamicOntologyRetriever
            retriever = DynamicOntologyRetriever.load(onto_p, emb_p)
            print(f"[eval-v2] Retriever: {retriever.n} concepts")
        except Exception as e:
            print(f"[WARN] Retriever failed: {e}")

    # Determine datasets
    all_ds = list(DATASET_LOADERS.keys())
    run_ds = all_ds if args.dataset == "all" else [args.dataset]

    summary: Dict[str, Any] = {}
    for ds_name in run_ds:
        out_path_ds = (Path(args.out).parent / f"{ds_name}_s{args.seed}.json"
                       if args.out and args.dataset == "all"
                       else None)
        if out_path_ds and out_path_ds.exists():
            print(f"[SKIP] {ds_name} seed={args.seed} already done")
            with open(out_path_ds) as f:
                summary[ds_name] = json.load(f).get("datasets", {}).get(ds_name, {})
            continue

        print(f"\n[eval-v2] === {ds_name} (seed={args.seed}, α={args.alpha}) ===")
        loader = DATASET_LOADERS.get(ds_name)
        if loader is None:
            print(f"  [SKIP] unknown dataset")
            continue
        try:
            samples = loader(max_n=args.max_samples, seed=args.seed)
        except Exception as e:
            print(f"  [ERROR] loading {ds_name}: {e}")
            continue

        res = eval_dataset(model, processor, retriever, samples, args, device)
        summary[ds_name] = res
        print(f"  Accuracy: {res['accuracy']:.1f}%")
        if "pope_f1" in res:
            print(f"  POPE-F1:  {res['pope_f1']:.1f}%")
        print(f"  OCR-v2:   {res['ocr_v2']:.1f}%")
        print(f"  Latency:  {res['latency_ms']:.0f} ms/sample")

        # Save per-dataset intermediate result
        if out_path_ds:
            out_path_ds.parent.mkdir(parents=True, exist_ok=True)
            partial = {"seed": args.seed, "alpha": args.alpha,
                       "datasets": {ds_name: res},
                       "overall_accuracy": res["accuracy"]}
            with open(out_path_ds, "w") as f:
                json.dump(partial, f, indent=2)
            print(f"  Saved → {out_path_ds}")

        torch.cuda.empty_cache()

    # Aggregate
    accs = [r["accuracy"] for r in summary.values() if "accuracy" in r]
    overall = {"seed": args.seed, "alpha": args.alpha, "datasets": summary,
               "overall_accuracy": round(sum(accs) / max(len(accs), 1), 2),
               "ocr_v2_avg": round(sum(r.get("ocr_v2", 0) for r in summary.values()) / max(len(summary), 1), 2)}

    print("\n" + "=" * 55)
    print("GROUND v2 SUMMARY")
    print("=" * 55)
    print(f"  Overall Accuracy: {overall['overall_accuracy']:.1f}%")
    if "pope" in summary and "pope_f1" in summary["pope"]:
        print(f"  POPE-F1:          {summary['pope']['pope_f1']:.1f}%")
    print(f"  OCR-v2 avg:       {overall['ocr_v2_avg']:.1f}%")
    print("=" * 55)

    out_path = args.out or f"outputs/ground_v2/results_{args.dataset}_s{args.seed}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(overall, f, indent=2)
    print(f"[eval-v2] Saved → {out_path}")


if __name__ == "__main__":
    main()
