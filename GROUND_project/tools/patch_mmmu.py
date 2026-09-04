#!/usr/bin/env python3
"""patch_mmmu.py — Append MMMU records to existing ablation wrapper JSONLs.

Run after build_ablation_wrapper.py completes if MMMU showed n=0 (image key bug).
Iterates all variant×seed combinations, runs MMMU inference with the fixed get_image,
appends to existing JSONLs, and rebuilds the per_seed JSON metrics.

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/patch_mmmu.py --seed 13 --gpu 0
  CUDA_VISIBLE_DEVICES=6 python tools/patch_mmmu.py --seed 42 --gpu 0
  CUDA_VISIBLE_DEVICES=7 python tools/patch_mmmu.py --seed 100 --gpu 0
  # Then aggregate:
  python tools/patch_mmmu.py --aggregate-only
"""
from __future__ import annotations
import argparse, json, math, os, random, re, sys, types
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import numpy as np

_LOCAL_ID  = "/ceph_data/tahirahmad/hf_home/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/ff65bc2a6e5faee65fdde66e2a8dec7f22def571"
_BASE_ID   = "Qwen/Qwen2.5-VL-7B-Instruct"
_STAGE3_ROOT = Path("outputs/ground_v2_trained")
_CKPT_BASE   = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
_ONTO        = Path("data/ontology/ground_ontology_v2.json")
_OUT_DIR     = Path("outputs/ablation_wrapper")

SEEDS = [13, 42, 100]
VARIANTS_FULL_BASED = ["full", "no_omp", "euclidean", "hyperbolic",
                        "no_agca", "no_crd", "no_omp_agca_crd"]
VARIANTS_STAGE3     = ["no_imp_lora"]
VARIANTS_BACKBONE   = ["backbone"]
ALL_VARIANTS = VARIANTS_FULL_BASED + VARIANTS_STAGE3 + VARIANTS_BACKBONE
MAX_SAMP = 600
MAX_NEW  = 24


# ── fixed get_image ────────────────────────────────────────────────────────────
def get_image(sample: dict):
    from PIL import Image
    import io
    candidates = ["image", "img", "image_0"] + [f"image_{i}" for i in range(1, 8)]
    for k in candidates:
        img = sample.get(k)
        if img is None: continue
        if isinstance(img, Image.Image): return img.convert("RGB")
        if isinstance(img, dict) and "bytes" in img and img["bytes"]:
            return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        if isinstance(img, bytes) and img:
            return Image.open(io.BytesIO(img)).convert("RGB")
    for v in sample.values():
        if isinstance(v, Image.Image): return v.convert("RGB")
        if isinstance(v, dict) and "bytes" in v and v["bytes"]:
            try: return Image.open(io.BytesIO(v["bytes"])).convert("RGB")
            except Exception: pass
    return None


def build_mmmu_prompt(sample: dict) -> tuple:
    def _f(*keys):
        for k in keys:
            if k in sample and sample[k] is not None: return sample[k]
        return ""
    opts = "".join(f"\n{l}) {sample[f'option_{l}']}"
                   for l in "ABCDEF" if sample.get(f"option_{l}"))
    return f"{_f('question')}{opts}\nAnswer with the letter.", str(_f("answer"))


def normalize(t):
    t = str(t or "").lower().strip()
    t = re.sub(r"[^\w\s]", " ", t); return " ".join(t.split())


def is_correct(pred, gold, prompt=""):
    _LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    _CHOICE_RE = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)
    m = _LETTER_RE.match(str(pred))
    if m:
        letter = m.group(1).upper()
        opts = {om.group(1).upper(): om.group(2).strip()
                for om in _CHOICE_RE.finditer(str(prompt))}
        pred = opts.get(letter, pred)
    p, g = normalize(pred), normalize(gold)
    return p == g or (bool(g) and g in p) or (bool(g) and p in g)


@torch.no_grad()
def infer_mmmu_sample(model, proc, sample, device):
    from qwen_vl_utils import process_vision_info
    prompt, gold = build_mmmu_prompt(sample)
    img = get_image(sample)
    if img is None: return None

    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text",  "text": prompt},
    ]}]
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_inp, vid_inp = process_vision_info(msgs)
    inputs = proc(text=[chat], images=img_inp, videos=vid_inp,
                  padding=True, return_tensors="pt").to(device)

    out_ids = model.generate(**inputs, max_new_tokens=MAX_NEW,
                             do_sample=False, temperature=None, top_p=None)
    gen = out_ids[:, inputs.input_ids.shape[1]:]
    pred = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    gen_len = gen.shape[1]
    logits = model(input_ids=out_ids,
                   attention_mask=torch.ones_like(out_ids)).logits
    lps = torch.log_softmax(logits[0, -(gen_len+1):-1, :].float(), dim=-1)
    token_lps = lps[range(gen_len), gen[0]].cpu().tolist()
    conf = float(np.exp(np.mean(np.clip(token_lps, -20, 0))))

    return {"dataset": "mmmu", "prompt": prompt, "answer": gold, "prediction": pred,
            "confidence": conf, "log_probs": token_lps,
            "violations": {"hierarchy": False, "disjoint": False,
                           "role": False, "multi_hop": False, "contradiction": False}}


def load_mmmu(seed):
    import datasets as hf
    ds = hf.load_dataset("lmms-lab/MMMU", split="validation",
                         trust_remote_code=True)
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    return list(ds.select(sorted(idxs[:MAX_SAMP])))


def run_mmmu(model, proc, seed, device, variant, out_dir):
    """Run MMMU inference and append to existing JSONL."""
    jsonl = out_dir / f"preds_{variant}_s{seed}.jsonl"
    if not jsonl.exists():
        print(f"  [WARN] {jsonl.name} not found, skipping"); return []

    # Check if MMMU already patched
    existing = [json.loads(l) for l in open(jsonl) if l.strip()]
    if any(r.get("dataset") == "mmmu" for r in existing):
        print(f"  [{variant}][mmmu] seed={seed}: already has MMMU records, skip")
        return [r for r in existing if r.get("dataset") == "mmmu"]

    samples = load_mmmu(seed)
    recs = []
    for sid, samp in enumerate(samples):
        r = infer_mmmu_sample(model, proc, samp, device)
        if r:
            r["seed"] = seed; r["sample_id"] = sid
            r["method"] = f"ground_v2_{variant}"
            recs.append(r)

    # Append to JSONL
    with open(jsonl, "a") as f:
        for r in recs: f.write(json.dumps(r) + "\n")

    n = len(recs)
    acc = 100.0 * sum(1 for r in recs if is_correct(r["prediction"], r["answer"], r["prompt"])) / n if n > 0 else 0.0
    print(f"  [{variant}][mmmu] seed={seed}: n={n} acc={acc:.1f}%")
    return recs


def _base_qwen(device):
    local = _LOCAL_ID if Path(_LOCAL_ID).exists() else _BASE_ID
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc  = AutoProcessor.from_pretrained(local, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device})
    return model, proc


def patch_seed(seed, device, out_dir):
    import gc

    # ── 1. Full-model variants (one load) ─────────────────────────────────────
    print(f"\n[Patch][seed={seed}] Loading full model...")
    from peft import PeftModel
    model, proc = _base_qwen(device)
    s3 = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
    if s3.exists():
        model = PeftModel.from_pretrained(model, str(s3)).merge_and_unload()
    imp = _CKPT_BASE / f"improved_s{seed}" / "lora"
    if imp.exists():
        model = PeftModel.from_pretrained(model, str(imp))
    model.eval()

    for var in VARIANTS_FULL_BASED:
        # no_agca/no_crd/no_omp_agca_crd are copies — if their JSONL already has MMMU
        # from the copy, skip; otherwise run inference (same model)
        run_mmmu(model, proc, seed, device, var, out_dir)

    del model; gc.collect(); torch.cuda.empty_cache()

    # ── 2. w/o Improved LoRA (stage3 only) ────────────────────────────────────
    print(f"\n[Patch][seed={seed}] Loading stage3-only model...")
    model, proc = _base_qwen(device)
    if s3.exists():
        model = PeftModel.from_pretrained(model, str(s3))
    model.eval()
    run_mmmu(model, proc, seed, device, "no_imp_lora", out_dir)
    del model; gc.collect(); torch.cuda.empty_cache()

    # ── 3. Backbone ────────────────────────────────────────────────────────────
    print(f"\n[Patch][seed={seed}] Loading backbone model...")
    model, proc = _base_qwen(device)
    model.eval()
    run_mmmu(model, proc, seed, device, "backbone", out_dir)
    del model; gc.collect(); torch.cuda.empty_cache()

    # ── 4. Rebuild per_seed JSON ───────────────────────────────────────────────
    rebuild_per_seed(seed, out_dir)


def rebuild_per_seed(seed, out_dir):
    """Recompute per_seed metrics from all variant JSONLs (including patched MMMU)."""
    per_var = {}
    for var in ALL_VARIANTS:
        jsonl = out_dir / f"preds_{var}_s{seed}.jsonl"
        if not jsonl.exists(): continue
        by_ds = defaultdict(list)
        for line in open(jsonl):
            r = json.loads(line)
            by_ds[r["dataset"]].append(r)
        per_var[var] = {}
        for ds, recs in by_ds.items():
            if not recs: continue
            # accuracy
            if ds == "pope":
                tp = fp = fn = tn = 0
                for r in recs:
                    _LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
                    pred = r["prediction"]
                    p = 1 if normalize(pred).startswith("yes") else 0
                    g = 1 if normalize(r["answer"]).startswith("yes") else 0
                    if p==1 and g==1: tp+=1
                    elif p==1 and g==0: fp+=1
                    elif p==0 and g==1: fn+=1
                    else: tn+=1
                pr = tp/(tp+fp) if (tp+fp)>0 else 0.0
                rc = tp/(tp+fn) if (tp+fn)>0 else 0.0
                acc = 2*pr*rc/(pr+rc)*100 if (pr+rc)>0 else 0.0
            else:
                corrects = [is_correct(r["prediction"], r["answer"], r.get("prompt","")) for r in recs]
                acc = 100.0 * sum(corrects) / len(corrects)
            viol_counts = [sum(1 for v in r.get("violations",{}).values() if v) for r in recs]
            ocr = float(np.mean([1.0 if v==0 else 0.0 for v in viol_counts]))
            ovc = float(np.mean(viol_counts))
            per_var[var][ds] = {"acc": round(acc,2), "f1": round(acc,2),
                                "ocr": round(ocr,4), "ovc": round(ovc,4), "n": len(recs)}

    out = out_dir / "per_seed" / f"seed_{seed}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(per_var, open(out, "w"), indent=2)
    print(f"[Rebuild] per_seed/seed_{seed}.json saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",    type=int, default=None)
    ap.add_argument("--gpu",     type=int, default=0)
    ap.add_argument("--outdir",  default=str(_OUT_DIR))
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--rebuild-only",   action="store_true",
                    help="Just rebuild per_seed JSONs from existing JSONLs (no inference)")
    args = ap.parse_args()

    out_dir = Path(args.outdir)
    os.environ.setdefault("HF_DATASETS_CACHE", "/ceph_data/tahirahmad/hf_cache")
    os.environ.setdefault("HF_HOME",           "/ceph_data/tahirahmad/hf_home")

    if args.rebuild_only:
        for s in (SEEDS if args.seed is None else [args.seed]):
            rebuild_per_seed(s, out_dir)
        return

    if args.seed is not None and not args.aggregate_only:
        device = f"cuda:{args.gpu}"
        patch_seed(args.seed, device, out_dir)

    # Re-aggregate tables via build_ablation_wrapper
    from build_ablation_wrapper import aggregate_all
    available = [s for s in SEEDS if (out_dir / "per_seed" / f"seed_{s}.json").exists()]
    if available:
        print(f"\n[Re-aggregate] seeds={available}")
        aggregate_all(available, out_dir)
        print("Done — ablation_wrapper.md/.csv/.tex updated with MMMU")


if __name__ == "__main__":
    main()
