#!/usr/bin/env python3
"""gen_groundv2_preds.py — Generate GROUND v2 per-example predictions and save to JSONL.

Produces outputs/table2_extended/preds_ground_v2_s{seed}.jsonl  with the same
schema as outputs/table2_full results:
  {method, seed, dataset, sample_id, prompt, answer, prediction, confidence}

confidence = max softmax prob of the first generated token.

Designed to be launched in parallel across GPUs 5-9 by
run_extended_eval_all_gpus.sh, one process per GPU, each handling a subset
of {seed × dataset} combinations.

Usage:
    CUDA_VISIBLE_DEVICES=5 python tools/gen_groundv2_preds.py \\
        --seed 13 --datasets pope aokvqa okvqa
"""
import os, sys, json, argparse, time, random, re
from pathlib import Path
from typing import List, Optional

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

sys.path.insert(0, "src")
sys.path.insert(0, ".")   # so 'tools' package is importable

import torch

# ── imports from eval_ground_v2 (same file, just don't call main()) ──────────
from tools.eval_ground_v2 import (
    DATASET_LOADERS,
    qwen_build_inputs, _last_logits, noise_pixels,
    ground_v2_predict, ground_v2_predict_pope,
    resolve_letter, relaxed_match, pope_f1,
    _get_yes_no_ids, load_qwen,
)

OUT_BASE  = Path("outputs/table2_extended")
MAX_SAMP  = 600
MAX_NEW   = 32

ALL_DATASETS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]


def get_first_token_conf(model, processor, image, prompt: str,
                         pred_text: str, device: str) -> float:
    """Return max-softmax confidence of first predicted token."""
    try:
        tokenizer = getattr(processor, "tokenizer", processor)
        tok_ids   = tokenizer.encode(pred_text.strip(),
                                     add_special_tokens=False)
        if not tok_ids:
            return 0.5
        inputs = qwen_build_inputs(model, processor, image, prompt, device)
        with torch.no_grad():
            logits, _ = _last_logits(model, inputs, use_cache=False)
            probs = torch.softmax(logits[0].float(), dim=-1)
            return float(probs[tok_ids[0]].item())
    except Exception:
        return 0.5


def append_jsonl(obj: dict, path: Path):
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def run_dataset(model, processor, retriever, seed: int,
                dataset: str, out_path: Path, device: str,
                alpha: float, noise: float,
                no_cot: bool, cot_concepts: int) -> int:
    """Run inference on one dataset, appending each prediction to out_path."""
    loader = DATASET_LOADERS.get(dataset)
    if loader is None:
        print(f"  [WARN] Unknown dataset: {dataset}"); return 0

    samples = loader(max_n=MAX_SAMP, seed=seed)
    if not samples:
        print(f"  [WARN] No samples for {dataset} seed={seed}"); return 0

    # Dataset key stored in JSONL matches table2_full convention
    # (scienceqa_img not scienceqa)
    ds_key = "scienceqa_img" if dataset == "scienceqa" else dataset

    is_pope  = "pope" in dataset
    yes_ids, no_ids = _get_yes_no_ids(processor)
    enable_cot = not no_cot

    t0 = time.time()
    n_ok = 0
    for i, s in enumerate(samples):
        torch.cuda.empty_cache()
        try:
            if is_pope:
                pred = ground_v2_predict_pope(
                    model, processor, s, retriever, device,
                    alpha=alpha, noise=noise,
                    yes_ids=yes_ids, no_ids=no_ids,
                    cot_concepts=cot_concepts, enable_cot=enable_cot,
                )
            else:
                pred = ground_v2_predict(
                    model, processor, s, retriever, device,
                    alpha=alpha, noise=noise, max_new_tokens=MAX_NEW,
                    cot_concepts=cot_concepts, enable_cot=enable_cot,
                )
        except Exception as e:
            print(f"  [WARN] sample {i} failed: {e}")
            torch.cuda.empty_cache()
            pred = ""

        pred_resolved = resolve_letter(pred, s.prompt or "")

        conf = get_first_token_conf(
            model, processor, s.image,
            s.prompt or s.question, pred_resolved, device
        )

        append_jsonl({
            "method":     "ground_v2",
            "seed":       seed,
            "dataset":    ds_key,
            "sample_id":  str(getattr(s, "sample_id", i)),
            "prompt":     s.prompt or s.question,
            "answer":     s.answer,
            "prediction": pred_resolved,
            "confidence": conf,
        }, out_path)
        n_ok += 1

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"    {ds_key} s{seed}: {i+1}/{len(samples)}  "
                  f"elapsed={elapsed:.0f}s  {elapsed/(i+1)*1000:.0f}ms/sample",
                  flush=True)

    elapsed = time.time() - t0
    print(f"  [{ds_key} seed={seed}]  n={n_ok}  time={elapsed:.0f}s", flush=True)
    return n_ok


def load_retriever(ontology_path: str, embeddings_path: str, device: str):
    """Load concept retriever used for CoT prefix generation."""
    try:
        from tools.eval_ground_v2 import build_retriever as _br
        return _br(ontology_path, embeddings_path, device)
    except (ImportError, AttributeError):
        pass
    try:
        from ground.retrieval import ConceptRetriever
        return ConceptRetriever.load(ontology_path, embeddings_path, device=device)
    except Exception as e:
        print(f"[WARN] Retriever not loaded ({e}) — CoT prefix disabled")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",       type=int, required=True,
                    help="Random seed (13 | 42 | 100)")
    ap.add_argument("--datasets",   nargs="+", default=ALL_DATASETS,
                    help="Datasets to evaluate (space-separated)")
    ap.add_argument("--alpha",      type=float, default=0.0,
                    help="Contrastive decoding strength")
    ap.add_argument("--noise",      type=float, default=0.5)
    ap.add_argument("--no-cot",     action="store_true")
    ap.add_argument("--cot-concepts", type=int, default=5)
    ap.add_argument("--ontology",   default="data/ontology/ground_ontology_v2.json")
    ap.add_argument("--embeddings", default="data/ontology/concept_embeddings_v2.pt")
    ap.add_argument("--out",        default=None)
    ap.add_argument("--lora-base",  default="outputs/ground_v2_trained")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    print(f"[gen_groundv2_preds] seed={args.seed}  GPU={gpu_id}  "
          f"datasets={args.datasets}  device={device}", flush=True)
    torch.manual_seed(args.seed); random.seed(args.seed)

    # ── load model + LoRA ─────────────────────────────────────────────────────
    lora_path = Path(args.lora_base) / f"seed_{args.seed}" / "stage_3"
    if not lora_path.exists():
        print(f"[ERROR] LoRA checkpoint not found: {lora_path}")
        sys.exit(1)

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from peft import PeftModel

    model, processor = load_qwen(device)
    print(f"Loading LoRA from {lora_path}...", flush=True)
    model = PeftModel.from_pretrained(model, str(lora_path), is_trainable=False)
    model.eval()
    print(f"GROUND v2 LoRA loaded.", flush=True)

    # ── retriever ─────────────────────────────────────────────────────────────
    retriever = load_retriever(args.ontology, args.embeddings, device)
    if retriever:
        n_c = getattr(retriever, "n_concepts", getattr(retriever, "size", "?"))
        print(f"Retriever ready ({n_c} concepts)", flush=True)

    # ── output path ───────────────────────────────────────────────────────────
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else \
               OUT_BASE / f"preds_ground_v2_s{args.seed}.jsonl"

    # Remove stale entries for this seed × dataset combination
    ds_keys = set()
    for ds in args.datasets:
        ds_keys.add("scienceqa_img" if ds == "scienceqa" else ds)

    if out_path.exists():
        kept = [line for line in open(out_path)
                if not (json.loads(line).get("dataset") in ds_keys and
                        json.loads(line).get("seed") == args.seed)]
        out_path.write_text("".join(kept))
        if kept:
            print(f"Kept {len(kept)} prior predictions outside current scope", flush=True)

    # ── run datasets ──────────────────────────────────────────────────────────
    total = 0
    for ds in args.datasets:
        print(f"\n{'='*50}", flush=True)
        n = run_dataset(
            model, processor, retriever, args.seed, ds,
            out_path, device,
            args.alpha, args.noise, args.no_cot, args.cot_concepts,
        )
        total += n

    print(f"\n[gen_groundv2_preds] DONE  "
          f"seed={args.seed}  total={total}  path={out_path}", flush=True)


if __name__ == "__main__":
    main()
