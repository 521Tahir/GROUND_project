#!/usr/bin/env python3
"""eval_t6_heldout.py — Held-out evaluation for the Table-6 train-time ablation.

Evaluates a checkpoint with the exact published Table-2 protocol: bare merged
LoRA (NO GROUND module hooks), plain model.generate(max_new_tokens=24),
resolve_letter + relaxed match scoring.

Leakage-free sampling (the built-in training-script eval reused the training
subset — near-100% scores are memorisation, not performance):
  pope      : lmms-lab/POPE test, shuffled(seed), indices [3000:3600]
              (training used sorted(shuffle[:3000]) of the same order)
  scienceqa : lmms-lab/ScienceQA-IMG *test* split (training used train split)
  muslr     : Aiden0526/MuSLR train — ONLY split; all 1093 rows were in
              training for every variant AND the published model.
              Reported as in-domain (flagged † in Table 6).

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/eval_t6_heldout.py \
      --ckpt t6 --variant full --seed 13
  CUDA_VISIBLE_DEVICES=5 python tools/eval_t6_heldout.py \
      --ckpt improved --seed 13          # published GROUND-v2-Impr. model
  CUDA_VISIBLE_DEVICES=5 python tools/eval_t6_heldout.py \
      --ckpt backbone --seed 13          # zero-shot Qwen (w/o all row)

Outputs:
  /ceph_data/tahirahmad/GROUND/ablations/t6/{tag}_s{seed}_heldout.json
  /ceph_data/tahirahmad/GROUND/ablations/t6/preds_{tag}_s{seed}_heldout.jsonl
"""
from __future__ import annotations
import argparse, glob, importlib.util, json, random, re, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))

_spec = importlib.util.spec_from_file_location("tgi", _HERE / "train_ground_improved.py")
tgi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tgi)

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-t6eval")
except ImportError:
    pass

import torch

_CEPH   = Path("/ceph_data/tahirahmad/GROUND")
_ABLDIR = _CEPH / "ablations" / "t6"
_STAGE3_ROOT = Path("outputs/ground_v2_trained")
TRAIN_BLOCK = 3000   # training used sorted(shuffle[:3000]) per dataset


def load_heldout(ds_name: str, seed: int, max_n: int) -> list:
    """Held-out pools per dataset. Training (GroundTrainDataset) used
    sorted(shuffle(seed)[:3000]) of the split noted in each comment.

      pope      : POPE test, indices AFTER the 3000 train block
      aokvqa    : TRAIN split (training used validation → fully disjoint)
      okvqa     : OK-VQA_train train, index-disjoint after train block
      gqa       : gqa val_balanced, index-disjoint after train block
      scienceqa : test split (training used train split)
      mmmu      : validation, IN-DOMAIN† (test answers are hidden '?')
      muslr     : train, IN-DOMAIN† (only split; all rows in training)
    """
    import datasets as hf
    INDEX_DISJOINT = {
        "pope":  ("lmms-lab/POPE", "test"),
        "okvqa": ("Multimodal-Fatima/OK-VQA_train", "train"),
        "gqa":   ("vikhyatk/gqa", "val_balanced"),
    }
    SPLIT_DISJOINT = {
        "aokvqa":    ("HuggingFaceM4/A-OKVQA", "train"),
        "scienceqa": ("lmms-lab/ScienceQA-IMG", "test"),
    }
    IN_DOMAIN = {
        "mmmu":  ("lmms-lab/MMMU", "validation"),
        "muslr": ("Aiden0526/MuSLR", "train"),
    }
    rng = random.Random(seed)
    if ds_name in INDEX_DISJOINT:
        hf_id, split = INDEX_DISJOINT[ds_name]
        ds = hf.load_dataset(hf_id, split=split)
        idxs = list(range(len(ds))); rng.shuffle(idxs)
        idxs = sorted(idxs[TRAIN_BLOCK:TRAIN_BLOCK + max_n])
        held = "index-disjoint"
    elif ds_name in SPLIT_DISJOINT:
        hf_id, split = SPLIT_DISJOINT[ds_name]
        ds = hf.load_dataset(hf_id, split=split)
        idxs = list(range(len(ds))); rng.shuffle(idxs)
        idxs = sorted(idxs[:max_n])
        held = "split-disjoint"
    elif ds_name in IN_DOMAIN:
        hf_id, split = IN_DOMAIN[ds_name]
        ds = hf.load_dataset(hf_id, split=split)
        idxs = list(range(len(ds))); rng.shuffle(idxs)
        idxs = sorted(idxs[:max_n])
        held = "IN-DOMAIN (no labeled held-out split exists)"
    else:
        raise ValueError(ds_name)
    print(f"  [{ds_name}] {len(idxs)} samples ({held})", flush=True)
    return list(ds.select(idxs))


def build_model(ckpt: str, variant: str, seed: int, device):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    snaps = glob.glob(f"{Path.home()}/.cache/huggingface/hub/"
                      f"models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/")
    local_id = snaps[0] if snaps else "Qwen/Qwen2.5-VL-7B-Instruct"
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local_id, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device})
    processor = AutoProcessor.from_pretrained(local_id, use_fast=True)

    if ckpt == "backbone":
        base.eval()
        return base, processor

    stage3 = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
    if stage3.exists():
        base = PeftModel.from_pretrained(base, str(stage3))
        base = base.merge_and_unload()
        print(f"  stage_3 LoRA merged", flush=True)

    if ckpt == "improved":
        lora_dir = _CEPH / "checkpoints" / f"improved_s{seed}" / "lora"
    elif ckpt == "t6":
        lora_dir = _CEPH / "checkpoints" / f"t6_{variant}_s{seed}" / "lora"
    elif ckpt == "stage3":
        lora_dir = None
    else:
        raise ValueError(ckpt)
    if lora_dir is not None:
        if not lora_dir.exists():
            raise FileNotFoundError(lora_dir)
        base = PeftModel.from_pretrained(base, str(lora_dir))
        print(f"  LoRA loaded: {lora_dir}", flush=True)
    base.eval()
    return base, processor


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    choices=["t6", "improved", "backbone", "stage3"])
    ap.add_argument("--variant", default="full",
                    help="t6 variant name (full/no_omp/no_agca/no_crd)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-eval", type=int, default=600)
    ap.add_argument("--datasets", nargs="+",
                    default=["pope", "scienceqa", "muslr"])
    ap.add_argument("--out-suffix", default="heldout")
    args = ap.parse_args()

    tag = {"t6": f"t6_{args.variant}", "improved": "improved",
           "backbone": "backbone", "stage3": "stage3"}[args.ckpt]

    device = torch.device("cuda:0")
    device_str = "cuda:0"
    print(f"\n=== heldout eval: {tag} s{args.seed} ===", flush=True)
    model, processor = build_model(args.ckpt, args.variant, args.seed, device)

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
        # Empty prediction or unnormalizable gold is never correct (the old
        # `p in g` branch scored empty predictions as hits; empty gold made
        # the boolean chain return '' → int('') crash).
        if not p or not g:
            return 0
        return int(p == g or g in p or p in g)

    _ABLDIR.mkdir(parents=True, exist_ok=True)
    preds_path = _ABLDIR / f"preds_{tag}_s{args.seed}_{args.out_suffix}.jsonl"
    results = {}
    with open(preds_path, "w") as fout:
        for ds in args.datasets:
            raw = load_heldout(ds, args.seed, args.max_eval)
            parser = tgi.GroundTrainDataset.__new__(tgi.GroundTrainDataset)
            samples = [s for r in raw
                       if (s := tgi.GroundTrainDataset._parse(parser, r, ds))]
            corrects, tp, fp, fn = [], 0, 0, 0
            t0 = time.time()
            for i, s in enumerate(samples):
                try:
                    msgs = [{"role": "user", "content": [
                        {"type": "image", "image": s["image"]},
                        {"type": "text",  "text":  s["prompt"]},
                    ]}]
                    text = processor.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True)
                    img_in, _ = process_vision_info(msgs)
                    inputs = processor(text=[text], images=img_in,
                                       padding=True,
                                       return_tensors="pt").to(device_str)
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
                    "method": tag, "seed": args.seed, "dataset": ds,
                    "sample_id": i, "prompt": s["prompt"],
                    "answer": s["answer"], "prediction": pred,
                }, ensure_ascii=False) + "\n")
                if (i + 1) % 150 == 0:
                    fout.flush()
                    print(f"    [{ds}] {i+1}/{len(samples)} "
                          f"acc={sum(corrects)/len(corrects)*100:.1f}% "
                          f"({time.time()-t0:.0f}s)", flush=True)
            acc = sum(corrects) / max(len(corrects), 1) * 100
            results[ds] = round(acc, 1)
            if ds == "pope":
                prec = tp / max(tp + fp, 1)
                rec  = tp / max(tp + fn, 1)
                results["pope_f1"] = round(
                    2 * prec * rec / max(prec + rec, 1e-9) * 100, 1)
            print(f"  {ds:12s}: {acc:.1f}% ({sum(corrects)}/{len(corrects)})",
                  flush=True)

    res_path = _ABLDIR / f"{tag}_s{args.seed}_{args.out_suffix}.json"
    with open(res_path, "w") as f:
        json.dump({"tag": tag, "seed": args.seed,
                   "protocol": args.out_suffix, "results": results},
                  f, indent=2)
    print(f"\nResults → {res_path}\n{results}", flush=True)


if __name__ == "__main__":
    main()
