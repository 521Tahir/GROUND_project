#!/usr/bin/env python3
"""patch_datasets.py — Fix broken records in ablation_wrapper JSONLs.

Issues fixed:
  1. GQA: gold answer was "" (bug: used top-level "answer" field; real answer is in qa[0]["answer"])
     Fix: reload GQA dataset, match by sample_id, update "answer" field in JSONL.
     No re-inference needed — predictions are correct, only gold labels were wrong.

  2. MMMU: n=0 (bug: image key is "image_1" not "image")
     Fix: run MMMU inference with fixed get_image, append records to JSONL.

  3. MuSLR: 429 rate-limit on first attempt
     Fix: retry with HF cache; if still fails, skip (small dataset, leaky anyway).

Usage (run after build_ablation_wrapper.py completes):
  CUDA_VISIBLE_DEVICES=5 python tools/patch_datasets.py --seed 13 --gpu 0
  CUDA_VISIBLE_DEVICES=6 python tools/patch_datasets.py --seed 42 --gpu 0
  CUDA_VISIBLE_DEVICES=7 python tools/patch_datasets.py --seed 100 --gpu 0
  python tools/patch_datasets.py --rebuild-only   # re-aggregate tables
"""
from __future__ import annotations
import argparse, json, math, os, random, re, sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
try:
    import setproctitle; setproctitle.setproctitle("Tahir_patch_datasets")
except ImportError: pass

import torch
import numpy as np

_LOCAL_ID  = "/ceph_data/tahirahmad/hf_home/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/ff65bc2a6e5faee65fdde66e2a8dec7f22def571"
_BASE_ID   = "Qwen/Qwen2.5-VL-7B-Instruct"
_STAGE3_ROOT = Path("outputs/ground_v2_trained")
_CKPT_BASE   = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
_ONTO        = Path("data/ontology/ground_ontology_v2.json")
_OUT_DIR     = Path("outputs/ablation_wrapper")

SEEDS = [13, 42, 100]
ALL_VARIANTS = ["full", "no_omp", "no_agca", "no_crd", "no_omp_agca_crd",
                "no_imp_lora", "euclidean", "hyperbolic", "backbone"]
MAX_SAMP = 600
MAX_NEW  = 24


# ── utils ──────────────────────────────────────────────────────────────────────
def normalize(t):
    t = str(t or "").lower().strip()
    t = re.sub(r"[^\w\s]", " ", t); return " ".join(t.split())


def is_correct(pred, gold, prompt=""):
    _LR = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    _CR = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)
    m = _LR.match(str(pred))
    if m:
        letter = m.group(1).upper()
        opts = {om.group(1).upper(): om.group(2).strip() for om in _CR.finditer(str(prompt))}
        pred = opts.get(letter, pred)
    p, g = normalize(pred), normalize(gold)
    return p == g or (bool(g) and g in p) or (bool(g) and p in g)


def get_image(sample: dict):
    from PIL import Image
    import io
    for k in ["image", "img", "image_0"] + [f"image_{i}" for i in range(1, 8)]:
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


def load_ds(name, seed):
    import datasets as hf
    loaders = {
        "gqa":   ("vikhyatk/gqa",       None, "val_balanced"),
        "mmmu":  ("lmms-lab/MMMU",       None, "validation"),
        "muslr": ("Aiden0526/MuSLR",     None, "train"),
    }
    hf_id, cfg, split = loaders[name]
    kw = {"split": split}
    if cfg: kw["name"] = cfg
    # For MuSLR: force offline mode to use cache and avoid 429 rate-limits
    prev_offline = os.environ.get("HF_DATASETS_OFFLINE")
    if name == "muslr":
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        ds = hf.load_dataset(hf_id, **kw, trust_remote_code=True)
    finally:
        if name == "muslr":
            if prev_offline is None:
                os.environ.pop("HF_DATASETS_OFFLINE", None)
            else:
                os.environ["HF_DATASETS_OFFLINE"] = prev_offline
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    return list(ds.select(sorted(idxs[:MAX_SAMP])))


# ── GQA: strip wrong records (predictions built from empty prompt) ─────────────
def strip_gqa_records(seed: int, out_dir: Path):
    """Remove all GQA records from JSONLs — they have wrong predictions (empty prompt bug)."""
    removed = {}
    for var in ALL_VARIANTS:
        jsonl = out_dir / f"preds_{var}_s{seed}.jsonl"
        if not jsonl.exists(): continue
        recs = [json.loads(l) for l in open(jsonl) if l.strip()]
        non_gqa = [r for r in recs if r.get("dataset") != "gqa"]
        n_removed = len(recs) - len(non_gqa)
        if n_removed > 0:
            with open(jsonl, "w") as f:
                for r in non_gqa: f.write(json.dumps(r) + "\n")
            removed[var] = n_removed
    print(f"[GQA-strip][seed={seed}] Removed GQA records: {removed}")


# ── MMMU: run inference with fixed get_image ───────────────────────────────────
@torch.no_grad()
def infer_sample(model, proc, sample, ds, device):
    from qwen_vl_utils import process_vision_info
    img = get_image(sample)
    if img is None: return None

    if ds == "mmmu":
        import ast
        # options field is a string "['opt1','opt2',...]" OR separate option_A/B/C/D keys
        raw_opts = sample.get("options", "")
        if raw_opts and isinstance(raw_opts, str):
            try:
                options_list = ast.literal_eval(raw_opts)
            except Exception:
                options_list = []
            opts = "".join(f"\n{chr(65+i)}) {o}" for i, o in enumerate(options_list))
        else:
            opts = "".join(f"\n{l}) {sample[f'option_{l}']}"
                           for l in "ABCDEF" if sample.get(f"option_{l}"))
        prompt = f"{sample.get('question','')}{opts}\nAnswer with the letter."
        gold = str(sample.get("answer",""))
    elif ds == "muslr":
        prompt = f"{sample.get('question','')} Answer concisely."
        gold = str(sample.get("answer",""))
    elif ds == "gqa":
        qa = sample.get("qa", [])
        if qa and isinstance(qa[0], dict):
            q = str(qa[0].get("question", "")).strip()
            gold = str(qa[0].get("answer", "")).strip()
        else:
            q = str(sample.get("question", "")).strip()
            gold = str(sample.get("answer", "")).strip()
        if not q: return None
        prompt = f"{q} Answer concisely."
    else:
        return None

    msgs = [{"role":"user","content":[
        {"type":"image","image":img},{"type":"text","text":prompt}]}]
    chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_inp, vid_inp = process_vision_info(msgs)
    inputs = proc(text=[chat], images=img_inp, videos=vid_inp,
                  padding=True, return_tensors="pt").to(device)
    out_ids = model.generate(**inputs, max_new_tokens=MAX_NEW,
                             do_sample=False, temperature=None, top_p=None)
    gen = out_ids[:, inputs.input_ids.shape[1]:]
    pred = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    gen_len = gen.shape[1]
    logits = model(input_ids=out_ids, attention_mask=torch.ones_like(out_ids)).logits
    lps = torch.log_softmax(logits[0, -(gen_len+1):-1,:].float(), dim=-1)
    token_lps = lps[range(gen_len), gen[0]].cpu().tolist()
    conf = float(np.exp(np.mean(np.clip(token_lps,-20,0))))

    return {"dataset":ds,"prompt":prompt,"answer":gold,"prediction":pred,
            "confidence":conf,"log_probs":token_lps,
            "violations":{"hierarchy":False,"disjoint":False,"role":False,
                          "multi_hop":False,"contradiction":False}}


def patch_inference_ds(model, proc, seed: int, device: str, ds_name: str, out_dir: Path):
    """Run inference for ds_name on all variants that are missing it."""
    print(f"\n[{ds_name}-patch][seed={seed}] Running inference...")
    try:
        samples = load_ds(ds_name, seed)
    except Exception as e:
        print(f"  [WARN] {ds_name} load failed: {e}"); return

    for var in ALL_VARIANTS:
        jsonl = out_dir / f"preds_{var}_s{seed}.jsonl"
        if not jsonl.exists():
            print(f"  [{var}] JSONL not found, skip"); continue

        existing = [json.loads(l) for l in open(jsonl) if l.strip()]
        if any(r.get("dataset") == ds_name for r in existing):
            n_ex = sum(1 for r in existing if r.get("dataset") == ds_name)
            print(f"  [{var}][{ds_name}] already has {n_ex} records, skip"); continue

        recs = []
        for sid, samp in enumerate(samples):
            r = infer_sample(model, proc, samp, ds_name, device)
            if r:
                r["seed"] = seed; r["sample_id"] = sid
                r["method"] = f"ground_v2_{var}"
                recs.append(r)

        with open(jsonl, "a") as f:
            for r in recs: f.write(json.dumps(r) + "\n")

        n = len(recs)
        acc = 100.0 * sum(1 for r in recs
                          if is_correct(r["prediction"], r["answer"], r.get("prompt",""))) / n if n else 0.0
        print(f"  [{var}][{ds_name}] seed={seed}: n={n} acc={acc:.1f}%")


def _base_qwen(device):
    local = _LOCAL_ID if Path(_LOCAL_ID).exists() else _BASE_ID
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc  = AutoProcessor.from_pretrained(local, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device})
    return model, proc


# ── per_seed JSON rebuild ──────────────────────────────────────────────────────
def rebuild_per_seed(seed: int, out_dir: Path):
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
            if ds == "pope":
                tp=fp=fn=tn=0
                for r in recs:
                    p = 1 if normalize(r["prediction"]).startswith("yes") else 0
                    g = 1 if normalize(r["answer"]).startswith("yes") else 0
                    if p==1 and g==1: tp+=1
                    elif p==1 and g==0: fp+=1
                    elif p==0 and g==1: fn+=1
                    else: tn+=1
                pr = tp/(tp+fp) if (tp+fp)>0 else 0.0
                rc = tp/(tp+fn) if (tp+fn)>0 else 0.0
                acc = 2*pr*rc/(pr+rc)*100 if (pr+rc)>0 else 0.0
            else:
                corrects = [is_correct(r["prediction"],r["answer"],r.get("prompt","")) for r in recs]
                acc = 100.0 * sum(corrects) / len(corrects)
            vcounts = [sum(1 for v in r.get("violations",{}).values() if v) for r in recs]
            per_var[var][ds] = {"acc":round(acc,2),"f1":round(acc,2),
                                "ocr":round(float(np.mean([1.0 if v==0 else 0.0 for v in vcounts])),4),
                                "ovc":round(float(np.mean(vcounts)),4),"n":len(recs)}

    out = out_dir / "per_seed" / f"seed_{seed}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(per_var, open(out,"w"), indent=2)

    # Print summary
    print(f"\n[Rebuild] seed_{seed}.json:")
    for var in ALL_VARIANTS:
        if var not in per_var: continue
        ds_accs = [per_var[var].get(ds,{}).get("acc",float("nan"))
                   for ds in ["pope","aokvqa","okvqa","gqa","scienceqa","mmmu","muslr"]]
        valid = [a for a in ds_accs if not math.isnan(a) and a > 0]
        print(f"  {var:<20} n_ds={len(per_var[var])} avg={np.mean(valid):.1f}% " +
              " ".join(f"{a:.0f}" if not math.isnan(a) else "—" for a in ds_accs))


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",          type=int,  default=None)
    ap.add_argument("--gpu",           type=int,  default=0)
    ap.add_argument("--outdir",        default=str(_OUT_DIR))
    ap.add_argument("--rebuild-only",  action="store_true")
    ap.add_argument("--skip-mmmu",     action="store_true")
    ap.add_argument("--skip-muslr",    action="store_true")
    ap.add_argument("--skip-gqa",      action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.outdir)
    os.environ.setdefault("HF_DATASETS_CACHE", "/ceph_data/tahirahmad/hf_cache")
    os.environ.setdefault("HF_HOME",           "/ceph_data/tahirahmad/hf_home")

    seeds_to_patch = [args.seed] if args.seed else SEEDS

    if args.rebuild_only:
        for s in seeds_to_patch:
            rebuild_per_seed(s, out_dir)
        _reaggregate(out_dir)
        return

    for seed in seeds_to_patch:
        import gc
        device = f"cuda:{args.gpu}"
        from peft import PeftModel
        s3  = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
        imp = _CKPT_BASE / f"improved_s{seed}" / "lora"

        # Step 1: Strip broken GQA records (predictions from empty-prompt bug)
        if not args.skip_gqa:
            strip_gqa_records(seed, out_dir)

        # Step 2: Full-model variants (stage3 + improved LoRA) — GQA + MMMU + MuSLR
        print(f"\n[seed={seed}] Loading full model...")
        model, proc = _base_qwen(device)
        if s3.exists():
            model = PeftModel.from_pretrained(model, str(s3)).merge_and_unload()
        if imp.exists():
            model = PeftModel.from_pretrained(model, str(imp))
        model.eval()
        if not args.skip_gqa:
            patch_inference_ds(model, proc, seed, device, "gqa",  out_dir)
        if not args.skip_mmmu:
            patch_inference_ds(model, proc, seed, device, "mmmu", out_dir)
        if not args.skip_muslr:
            patch_inference_ds(model, proc, seed, device, "muslr", out_dir)
        del model; gc.collect(); torch.cuda.empty_cache()

        # Step 3: stage3-only (no_imp_lora)
        print(f"\n[seed={seed}] Loading stage3 model...")
        model, proc = _base_qwen(device)
        if s3.exists():
            model = PeftModel.from_pretrained(model, str(s3))
        model.eval()
        if not args.skip_gqa:
            patch_inference_ds(model, proc, seed, device, "gqa",  out_dir)
        if not args.skip_mmmu:
            patch_inference_ds(model, proc, seed, device, "mmmu", out_dir)
        if not args.skip_muslr:
            patch_inference_ds(model, proc, seed, device, "muslr", out_dir)
        del model; gc.collect(); torch.cuda.empty_cache()

        # Step 4: backbone
        print(f"\n[seed={seed}] Loading backbone...")
        model, proc = _base_qwen(device)
        model.eval()
        if not args.skip_gqa:
            patch_inference_ds(model, proc, seed, device, "gqa",  out_dir)
        if not args.skip_mmmu:
            patch_inference_ds(model, proc, seed, device, "mmmu", out_dir)
        if not args.skip_muslr:
            patch_inference_ds(model, proc, seed, device, "muslr", out_dir)
        del model; gc.collect(); torch.cuda.empty_cache()

        rebuild_per_seed(seed, out_dir)

    _reaggregate(out_dir)


def _reaggregate(out_dir):
    sys.path.insert(0, str(Path(__file__).parent))
    from build_ablation_wrapper import aggregate_all
    available = [s for s in SEEDS if (out_dir / "per_seed" / f"seed_{s}.json").exists()]
    if available:
        print(f"\n[Re-aggregate] seeds={available}")
        aggregate_all(available, out_dir)
        print("Done — ablation_wrapper.md/.csv/.tex updated")


if __name__ == "__main__":
    main()
