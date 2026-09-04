#!/usr/bin/env python3
"""patch_final.py — Final cleanup: re-run GQA (seed 13) and MMMU (all seeds).

Run after patch_datasets.py completes:
  1. Strip bad MMMU records (all seeds — 29.7% from broken options prompt)
  2. Strip bad GQA records (seed 13 — 9% from wrong predictions)
  3. Re-run with fixed prompts
  4. Rebuild and re-aggregate

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/patch_final.py --seed 13 --gpu 0
  CUDA_VISIBLE_DEVICES=6 python tools/patch_final.py --seed 42 --gpu 0
  CUDA_VISIBLE_DEVICES=7 python tools/patch_final.py --seed 100 --gpu 0
  python tools/patch_final.py --rebuild-only
"""
from __future__ import annotations
import argparse, ast, json, math, os, random, re, sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
try:
    import setproctitle; setproctitle.setproctitle("Tahir_patch_final")
except ImportError: pass

import torch
import numpy as np

_LOCAL_ID    = "/ceph_data/tahirahmad/hf_home/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
_BASE_ID     = "Qwen/Qwen2.5-VL-7B-Instruct"
_STAGE3_ROOT = Path("outputs/ground_v2_trained")
_CKPT_BASE   = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
_OUT_DIR     = Path("outputs/ablation_wrapper")
SEEDS        = [13, 42, 100]
ALL_VARIANTS = ["full","no_omp","no_agca","no_crd","no_omp_agca_crd",
                "no_imp_lora","euclidean","hyperbolic","backbone"]
MAX_SAMP = 600; MAX_NEW = 24


# ── image loading ──────────────────────────────────────────────────────────────
def get_image(sample):
    from PIL import Image; import io
    for k in ["image","img","image_0"] + [f"image_{i}" for i in range(1,8)]:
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
            except: pass
    return None


# ── normalize / is_correct ─────────────────────────────────────────────────────
def normalize(t):
    t = str(t or "").lower().strip()
    return " ".join(re.sub(r"[^\w\s]"," ",t).split())

def is_correct(pred, gold, prompt=""):
    LR = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    CR = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)",re.MULTILINE)
    m = LR.match(str(pred))
    if m:
        letter = m.group(1).upper()
        opts = {o.group(1).upper(): o.group(2).strip() for o in CR.finditer(str(prompt))}
        pred = opts.get(letter, pred)
    p, g = normalize(pred), normalize(gold)
    return p==g or (bool(g) and g in p) or (bool(g) and p in g)


# ── dataset loaders ────────────────────────────────────────────────────────────
def load_gqa(seed):
    import datasets as hf
    ds = hf.load_dataset("vikhyatk/gqa", split="val_balanced", trust_remote_code=True)
    idxs = list(range(len(ds))); random.Random(seed).shuffle(idxs)
    return list(ds.select(sorted(idxs[:MAX_SAMP])))

def load_mmmu(seed):
    import datasets as hf
    ds = hf.load_dataset("lmms-lab/MMMU", split="validation", trust_remote_code=True)
    idxs = list(range(len(ds))); random.Random(seed).shuffle(idxs)
    return list(ds.select(sorted(idxs[:MAX_SAMP])))


# ── prompt builders ────────────────────────────────────────────────────────────
def gqa_prompt(sample):
    qa = sample.get("qa", [])
    if qa and isinstance(qa[0], dict):
        q   = str(qa[0].get("question","")).strip()
        ans = str(qa[0].get("answer","")).strip()
    else:
        q   = str(sample.get("question","")).strip()
        ans = str(sample.get("answer","")).strip()
    return f"{q} Answer concisely." if q else None, ans

def mmmu_prompt(sample):
    raw = sample.get("options","")
    if isinstance(raw, str):
        try: opts_list = ast.literal_eval(raw)
        except: opts_list = []
    elif isinstance(raw, list):
        opts_list = raw
    else:
        opts_list = [sample.get(f"option_{l}","") for l in "ABCDE"
                     if sample.get(f"option_{l}")]
    opts = "".join(f"\n{chr(65+i)}) {o}" for i,o in enumerate(opts_list))
    return f"{sample.get('question','')}{opts}\nAnswer with the letter.", str(sample.get("answer",""))


# ── strip helpers ──────────────────────────────────────────────────────────────
def strip_ds(seed, out_dir, ds_name, min_acc_ok=50.0):
    """Remove records for ds_name where accuracy < min_acc_ok (i.e. known-broken)."""
    removed = {}
    for var in ALL_VARIANTS:
        jsonl = out_dir / f"preds_{var}_s{seed}.jsonl"
        if not jsonl.exists(): continue
        recs = [json.loads(l) for l in open(jsonl) if l.strip()]
        ds_recs = [r for r in recs if r.get("dataset")==ds_name]
        if not ds_recs: continue
        # check accuracy
        n = len(ds_recs)
        if ds_name == "pope":
            acc = 50.0  # skip for POPE
        else:
            corrects = [is_correct(r["prediction"],r["answer"],r.get("prompt","")) for r in ds_recs]
            acc = 100.0*sum(corrects)/n if n else 0.0
        if acc < min_acc_ok:
            kept = [r for r in recs if r.get("dataset")!=ds_name]
            with open(jsonl,"w") as f:
                for r in kept: f.write(json.dumps(r)+"\n")
            removed[var] = n
    print(f"[strip {ds_name}][seed={seed}] Removed: {removed}")


# ── inference ──────────────────────────────────────────────────────────────────
@torch.no_grad()
def infer_one(model, proc, sample, prompt_fn, device):
    from qwen_vl_utils import process_vision_info
    result = prompt_fn(sample)
    if result[0] is None: return None
    prompt, gold = result
    img = get_image(sample)
    if img is None: return None

    msgs = [{"role":"user","content":[{"type":"image","image":img},
                                       {"type":"text","text":prompt}]}]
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
    lps = torch.log_softmax(logits[0,-(gen_len+1):-1,:].float(),dim=-1)
    token_lps = lps[range(gen_len), gen[0]].cpu().tolist()
    conf = float(np.exp(np.mean(np.clip(token_lps,-20,0))))

    return {"prompt":prompt,"answer":gold,"prediction":pred,
            "confidence":conf,"log_probs":token_lps,
            "violations":{"hierarchy":False,"disjoint":False,"role":False,
                          "multi_hop":False,"contradiction":False}}


FULL_BASED    = ["full","no_omp","no_agca","no_crd","no_omp_agca_crd","euclidean","hyperbolic"]
STAGE3_BASED  = ["no_imp_lora"]
BACKBONE_BASED= ["backbone"]

def patch_ds(model, proc, samples, prompt_fn, seed, device, ds_name, out_dir,
             variants=None):
    if variants is None: variants = ALL_VARIANTS
    for var in variants:
        jsonl = out_dir / f"preds_{var}_s{seed}.jsonl"
        if not jsonl.exists(): continue
        existing = [json.loads(l) for l in open(jsonl) if l.strip()]
        if any(r.get("dataset")==ds_name for r in existing):
            n_ex = sum(1 for r in existing if r.get("dataset")==ds_name)
            acc = 100.0*sum(1 for r in existing if r.get("dataset")==ds_name and
                            is_correct(r["prediction"],r["answer"],r.get("prompt","")))/n_ex if n_ex else 0.0
            print(f"  [{var}][{ds_name}] seed={seed}: already has {n_ex} records (acc={acc:.1f}%), skip")
            continue
        recs = []
        for sid, samp in enumerate(samples):
            r = infer_one(model, proc, samp, prompt_fn, device)
            if r:
                r["dataset"]=ds_name; r["seed"]=seed; r["sample_id"]=sid
                r["method"]=f"ground_v2_{var}"; recs.append(r)
        with open(jsonl,"a") as f:
            for r in recs: f.write(json.dumps(r)+"\n")
        n = len(recs)
        acc = 100.0*sum(1 for r in recs if is_correct(r["prediction"],r["answer"],r.get("prompt","")))/n if n else 0.0
        print(f"  [{var}][{ds_name}] seed={seed}: n={n} acc={acc:.1f}%")


# ── model builders ─────────────────────────────────────────────────────────────
def _base_qwen(device):
    local = _LOCAL_ID if Path(_LOCAL_ID).exists() else _BASE_ID
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc  = AutoProcessor.from_pretrained(local, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": device})
    return model, proc


# ── rebuild per_seed JSON ──────────────────────────────────────────────────────
def rebuild_per_seed(seed, out_dir):
    per_var = {}
    for var in ALL_VARIANTS:
        jsonl = out_dir / f"preds_{var}_s{seed}.jsonl"
        if not jsonl.exists(): continue
        by_ds = defaultdict(list)
        for line in open(jsonl): r=json.loads(line); by_ds[r["dataset"]].append(r)
        per_var[var] = {}
        for ds, recs in by_ds.items():
            if not recs: continue
            if ds=="pope":
                tp=fp=fn=tn=0
                for r in recs:
                    p=1 if normalize(r["prediction"]).startswith("yes") else 0
                    g=1 if normalize(r["answer"]).startswith("yes") else 0
                    if p==1 and g==1: tp+=1
                    elif p==1 and g==0: fp+=1
                    elif p==0 and g==1: fn+=1
                    else: tn+=1
                pr=tp/(tp+fp) if (tp+fp)>0 else 0.0
                rc=tp/(tp+fn) if (tp+fn)>0 else 0.0
                acc=2*pr*rc/(pr+rc)*100 if (pr+rc)>0 else 0.0
            else:
                corrects=[is_correct(r["prediction"],r["answer"],r.get("prompt","")) for r in recs]
                acc=100.0*sum(corrects)/len(corrects)
            vcounts=[sum(1 for v in r.get("violations",{}).values() if v) for r in recs]
            per_var[var][ds]={"acc":round(acc,2),"f1":round(acc,2),
                              "ocr":round(float(np.mean([1.0 if v==0 else 0.0 for v in vcounts])),4),
                              "ovc":round(float(np.mean(vcounts)),4),"n":len(recs)}

    out = out_dir/"per_seed"/f"seed_{seed}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(per_var, open(out,"w"), indent=2)
    print(f"\n[Rebuild] seed_{seed}.json:")
    for var in ALL_VARIANTS:
        if var not in per_var: continue
        accs=[per_var[var].get(d,{}).get("acc",float("nan"))
              for d in ["pope","aokvqa","okvqa","gqa","scienceqa","mmmu","muslr"]]
        valid=[a for a in accs if not math.isnan(a) and a>0]
        print(f"  {var:<20} {' '.join(f'{a:.0f}' if not math.isnan(a) else '—' for a in accs)}")


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",         type=int, default=None)
    ap.add_argument("--gpu",          type=int, default=0)
    ap.add_argument("--outdir",       default=str(_OUT_DIR))
    ap.add_argument("--rebuild-only", action="store_true")
    ap.add_argument("--skip-gqa",     action="store_true")
    ap.add_argument("--skip-mmmu",    action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.outdir)
    os.environ.setdefault("HF_DATASETS_CACHE", "/ceph_data/tahirahmad/hf_cache")
    os.environ.setdefault("HF_HOME",           "/ceph_data/tahirahmad/hf_home")
    seeds_to_fix = [args.seed] if args.seed else SEEDS

    if args.rebuild_only:
        for s in seeds_to_fix: rebuild_per_seed(s, out_dir)
        _reaggregate(out_dir); return

    device = f"cuda:{args.gpu}"

    for seed in seeds_to_fix:
        import gc
        from peft import PeftModel
        s3  = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
        imp = _CKPT_BASE / f"improved_s{seed}" / "lora"

        # Step 1: Strip bad records
        if not args.skip_gqa:
            strip_ds(seed, out_dir, "gqa",  min_acc_ok=50.0)
        if not args.skip_mmmu:
            strip_ds(seed, out_dir, "mmmu", min_acc_ok=50.0)

        # Load datasets
        gqa_samples  = load_gqa(seed)  if not args.skip_gqa  else []
        mmmu_samples = load_mmmu(seed) if not args.skip_mmmu else []

        # ── Full model (stage3 + improved LoRA) ───────────────────────────────
        print(f"\n[seed={seed}] Full model → GQA+MMMU (full-based variants)...")
        model, proc = _base_qwen(device)
        if s3.exists():
            model = PeftModel.from_pretrained(model,str(s3)).merge_and_unload()
        if imp.exists():
            model = PeftModel.from_pretrained(model,str(imp))
        model.eval()
        if gqa_samples:  patch_ds(model,proc,gqa_samples, gqa_prompt, seed,device,"gqa", out_dir,FULL_BASED)
        if mmmu_samples: patch_ds(model,proc,mmmu_samples,mmmu_prompt,seed,device,"mmmu",out_dir,FULL_BASED)
        del model; gc.collect(); torch.cuda.empty_cache()

        # ── stage3 only (no_imp_lora) ─────────────────────────────────────────
        print(f"\n[seed={seed}] Stage3 model → GQA+MMMU (no_imp_lora)...")
        model, proc = _base_qwen(device)
        if s3.exists():
            model = PeftModel.from_pretrained(model,str(s3))
        model.eval()
        if gqa_samples:  patch_ds(model,proc,gqa_samples, gqa_prompt, seed,device,"gqa", out_dir,STAGE3_BASED)
        if mmmu_samples: patch_ds(model,proc,mmmu_samples,mmmu_prompt,seed,device,"mmmu",out_dir,STAGE3_BASED)
        del model; gc.collect(); torch.cuda.empty_cache()

        # ── backbone ──────────────────────────────────────────────────────────
        print(f"\n[seed={seed}] Backbone → GQA+MMMU (backbone)...")
        model, proc = _base_qwen(device)
        model.eval()
        if gqa_samples:  patch_ds(model,proc,gqa_samples, gqa_prompt, seed,device,"gqa", out_dir,BACKBONE_BASED)
        if mmmu_samples: patch_ds(model,proc,mmmu_samples,mmmu_prompt,seed,device,"mmmu",out_dir,BACKBONE_BASED)
        del model; gc.collect(); torch.cuda.empty_cache()

        rebuild_per_seed(seed, out_dir)

    _reaggregate(out_dir)


def _reaggregate(out_dir):
    sys.path.insert(0, str(Path(__file__).parent))
    from build_ablation_wrapper import aggregate_all
    avail = [s for s in SEEDS if (out_dir/"per_seed"/f"seed_{s}.json").exists()]
    if avail:
        print(f"\n[Re-aggregate] seeds={avail}")
        aggregate_all(avail, out_dir)
        print("Done.")


if __name__ == "__main__":
    main()
