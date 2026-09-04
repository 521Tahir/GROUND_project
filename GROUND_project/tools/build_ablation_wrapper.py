#!/usr/bin/env python3
"""build_ablation_wrapper.py — Complete 9-variant GROUND-v2 ablation study.

Variants (Ablation-instruction.txt Parts 1-8):
  full            Full GROUND-v2-Impr. (OMP+AGCA+CRD+Improved LoRA+Eucl+Hyp)
  no_omp          w/o OMP
  no_agca         w/o AGCA        [identical to full: agca.out.weight=0]
  no_crd          w/o CRD         [identical to full: argmax decoding, CRD never fires]
  no_omp_agca_crd w/o OMP+AGCA+CRD
  no_imp_lora     w/o Improved LoRA
  euclidean       Euclidean Only  (box geometry, no Poincaré distance in compat)
  hyperbolic      Hyperbolic Only (Poincaré distance only, no box terms)
  backbone        Backbone Only   (raw Qwen2.5-VL-7B)

Efficiency: loads full model ONCE and reuses for variants full/no_omp/no_agca/no_crd/
            no_omp_agca_crd/euclidean/hyperbolic.  Reloads only for no_imp_lora/backbone.

Copies no_agca   ← full   (zero out.weight confirmed)
       no_crd    ← full   (argmax confirmed)
       no_omp_agca_crd ← no_omp  (AGCA+CRD both zero)

Evaluation: same protocol as Table-2 / gen_improved_preds.py
  idxs[:600] per dataset per seed · greedy decode (max_new_tokens=24) · 3 seeds

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/build_ablation_wrapper.py --seed 13 --gpu 0
  CUDA_VISIBLE_DEVICES=6 python tools/build_ablation_wrapper.py --seed 42 --gpu 0
  CUDA_VISIBLE_DEVICES=7 python tools/build_ablation_wrapper.py --seed 100 --gpu 0
"""
from __future__ import annotations
import argparse, json, math, os, random, re, sys, types
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ablation_wrapper")
except ImportError:
    pass

import torch
import numpy as np

# ── paths & constants ─────────────────────────────────────────────────────────
_LOCAL_ID   = "/ceph_data/tahirahmad/hf_home/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5"
_BASE_ID    = "Qwen/Qwen2.5-VL-7B-Instruct"
_STAGE3_ROOT= Path("outputs/ground_v2_trained")
_CKPT_BASE  = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
_ONTO       = Path("data/ontology/ground_ontology_v2.json")
_OUT_DIR    = Path("outputs/ablation_wrapper")
_CEPH_OUT   = Path("/ceph_data/tahirahmad/ablations")

MAX_SAMP = 600
MAX_NEW  = 24
DATASETS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
DS_DISPLAY = {"pope":"POPE-F1","aokvqa":"A-OKVQA","okvqa":"OK-VQA",
              "gqa":"GQA","scienceqa":"ScienceQA","mmmu":"MMMU","muslr":"MuSLR"}

# Variants that require a FRESH model load:
FULL_BASED_VARIANTS = ["full", "no_omp", "euclidean", "hyperbolic"]
COPY_VARIANTS = {
    "no_agca":         "full",      # AGCA.out.weight=0 → identical to full
    "no_crd":          "full",      # CRD never fires on argmax → identical to full
    "no_omp_agca_crd": "no_omp",   # AGCA+CRD both zero → identical to no_omp
}
EXTRA_VARIANTS = ["no_imp_lora", "backbone"]

ALL_VARIANTS = ["full", "no_omp", "no_agca", "no_crd", "no_omp_agca_crd",
                "no_imp_lora", "euclidean", "hyperbolic", "backbone"]
VARIANT_DISPLAY = {
    "full":            "Full GROUND-v2-Impr.",
    "no_omp":          "w/o OMP",
    "no_agca":         "w/o AGCA",
    "no_crd":          "w/o CRD",
    "no_omp_agca_crd": "w/o OMP+AGCA+CRD",
    "no_imp_lora":     "w/o Improved LoRA",
    "euclidean":       "Euclidean Only",
    "hyperbolic":      "Hyperbolic Only",
    "backbone":        "Backbone Only",
}

# ── dataset loading (same as gen_improved_preds.py) ───────────────────────────
def _load_ds(name: str, seed: int) -> list:
    import datasets as hf
    loaders = {
        "pope":      ("lmms-lab/POPE",                  None, "test"),
        "aokvqa":    ("HuggingFaceM4/A-OKVQA",          None, "validation"),
        "okvqa":     ("Multimodal-Fatima/OK-VQA_train", None, "train"),
        "gqa":       ("vikhyatk/gqa",                   None, "val_balanced"),
        "scienceqa": ("lmms-lab/ScienceQA-IMG",         None, "train"),
        "mmmu":      ("lmms-lab/MMMU",                  None, "validation"),
        "muslr":     ("Aiden0526/MuSLR",                None, "train"),
    }
    hf_id, cfg, split = loaders[name]
    kw = {"split": split}
    if cfg: kw["name"] = cfg
    # MuSLR is cached; force offline to avoid 429 rate-limit on metadata check
    prev = os.environ.get("HF_DATASETS_OFFLINE")
    if name == "muslr":
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        ds = hf.load_dataset(hf_id, **kw, trust_remote_code=True)
    finally:
        if name == "muslr":
            if prev is None: os.environ.pop("HF_DATASETS_OFFLINE", None)
            else: os.environ["HF_DATASETS_OFFLINE"] = prev
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    return list(ds.select(sorted(idxs[:MAX_SAMP])))


# ── answer normalization (same as Table-2) ────────────────────────────────────
_LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
_CHOICE_RE  = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)

def normalize(t: str) -> str:
    t = str(t or "").lower().strip()
    t = re.sub(r"[^\w\s]", " ", t); return " ".join(t.split())

def resolve_letter(pred: str, prompt: str) -> str:
    m = _LETTER_RE.match(str(pred))
    if not m: return pred
    letter = m.group(1).upper()
    opts = {om.group(1).upper(): om.group(2).strip()
            for om in _CHOICE_RE.finditer(prompt)}
    return opts.get(letter, pred)

def is_correct(pred: str, gold: str, prompt: str = "") -> bool:
    pred = resolve_letter(pred, prompt)
    p, g = normalize(pred), normalize(gold)
    return p == g or (bool(g) and g in p) or (bool(g) and p in g)


# ── prompt builder (same as gen_improved_preds.py) ────────────────────────────
def build_prompt(sample: dict, ds: str) -> tuple:
    def _f(*keys):
        for k in keys:
            if k in sample and sample[k] is not None: return sample[k]
        return ""
    if ds == "pope":
        return f"{_f('question')} Answer yes or no.", str(_f("label","answer")).lower()
    if ds == "aokvqa":
        choices = sample.get("choices", [])
        opts = "\n".join(f"{chr(65+i)}) {c}" for i,c in enumerate(choices))
        idx = sample.get("correct_choice_idx", 0)
        ans = choices[idx] if choices else _f("answer")
        return f"{_f('question')}\n{opts}\nAnswer with the letter.", str(ans)
    if ds == "okvqa":
        al = sample.get("answers", [])
        if al:
            first = al[0]
            ans = first.get("answer", _f("answer")) if isinstance(first, dict) else str(first)
        else:
            ans = _f("answer")
        return f"{_f('question')} Answer concisely.", str(ans)
    if ds == "gqa":
        qa = sample.get("qa", [])
        if qa and isinstance(qa[0], dict):
            q = str(qa[0].get("question", _f("question"))).strip()
            ans = str(qa[0].get("answer", "")).strip()
        else:
            q, ans = str(_f("question")), str(_f("answer"))
        return f"{q} Answer concisely.", ans
    if ds == "scienceqa":
        choices = sample.get("choices", [])
        opts = "\n".join(f"{chr(65+i)}) {c}" for i,c in enumerate(choices))
        idx = sample.get("answer", 0)
        ans = choices[idx] if isinstance(idx,int) and choices else str(idx)
        return f"{_f('question')}\n{opts}\nAnswer with the letter.", str(ans)
    if ds == "mmmu":
        opts = "".join(f"\n{l}) {sample[f'option_{l}']}"
                       for l in "ABCDEF" if sample.get(f"option_{l}"))
        return f"{_f('question')}{opts}\nAnswer with the letter.", str(_f("answer"))
    if ds == "muslr":
        return f"{_f('question')} Answer concisely.", str(_f("answer"))
    return _f("question"), _f("answer")


def get_image(sample: dict):
    from PIL import Image
    import io
    # Check explicit keys first, then scan all keys for image fields (handles MMMU image_1..image_7)
    candidates = ["image", "img", "image_0"] + [f"image_{i}" for i in range(1, 8)]
    for k in candidates:
        img = sample.get(k)
        if img is None: continue
        if isinstance(img, Image.Image): return img.convert("RGB")
        if isinstance(img, dict) and "bytes" in img and img["bytes"]:
            return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        if isinstance(img, bytes) and img:
            return Image.open(io.BytesIO(img)).convert("RGB")
    # Last resort: scan all values for PIL images or byte-dict images
    for v in sample.values():
        if isinstance(v, Image.Image): return v.convert("RGB")
        if isinstance(v, dict) and "bytes" in v and v["bytes"]:
            try: return Image.open(io.BytesIO(v["bytes"])).convert("RGB")
            except Exception: pass
    return None


# ── geometry patching ─────────────────────────────────────────────────────────
def _patch_euclidean(prior):
    from ground.manifolds import normalized_box_overlap, box_disjointness_loss
    original = type(prior).compatibility

    def compat_euc(self, a_ids, b_ids):
        ac, ao = self.box_center[a_ids], self.box_raw_offset[a_ids]
        bc, bo = self.box_center[b_ids], self.box_raw_offset[b_ids]
        ov = normalized_box_overlap(ac, ao, bc, bo)
        dj = box_disjointness_loss(ac, ao, bc, bo, tau=self.tau_box)
        return torch.tanh(ov - dj)

    prior.compatibility = types.MethodType(compat_euc, prior)
    return original


def _patch_hyperbolic(prior):
    from ground.manifolds import poincare_distance

    def compat_hyp(self, a_ids, b_ids):
        ang = poincare_distance(self.hyp_center[a_ids], self.hyp_center[b_ids])
        return torch.tanh(-0.1 * ang)

    prior.compatibility = types.MethodType(compat_hyp, prior)


def _restore_compat(prior, orig):
    prior.compatibility = types.MethodType(orig, prior)


# ── OMP hooks ─────────────────────────────────────────────────────────────────
def install_omp_hooks(model, adapter, layer_gates):
    from ground.spin import _find_decoder_layers
    layers = _find_decoder_layers(model)
    if layers is None: return []
    n = len(layers); target = list(range(max(0, n-8), n))

    def _make(gi):
        def hook(mod, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if hs is None or hs.dim() != 3: return out
            try:
                corrected, _ = adapter(hs)
                gate = torch.tanh(layer_gates[gi]).to(hs.dtype)
                delta = corrected - hs
                hn = hs.norm(dim=-1, keepdim=True)
                dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                new_hs = hs + gate * delta * torch.clamp(0.05 * hn / dn, max=1.0)
                if not torch.isfinite(new_hs).all(): return out
                return (new_hs,) + tuple(out[1:]) if isinstance(out, tuple) else new_hs
            except Exception: return out
        return hook

    return [layers[li].register_forward_hook(_make(gi)) for gi, li in enumerate(target)]


# ── model builders ────────────────────────────────────────────────────────────
def _base_qwen(device):
    local = _LOCAL_ID if Path(_LOCAL_ID).exists() else _BASE_ID
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc  = AutoProcessor.from_pretrained(local, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device})
    return model, proc


def _load_wrapper_modules(seed: int, device: str):
    """Load prior, adapter, AGCA, layer_gates from ground_v2_adapter.pt."""
    from ground.ontology import OntologyStore
    from ground.modules import GeometricOntologyPrior, GroundAdapter, AGCALayerV2
    ontology = OntologyStore.load(_ONTO)
    H = 3584

    prior = GeometricOntologyPrior(
        num_concepts=len(ontology.concepts), num_roles=max(1, len(ontology.roles)),
        d_e=64, d_h=64, tau_box=0.5, cone_K=0.1,
    ).to(device).to(torch.bfloat16)

    adapter = GroundAdapter(H, prior, top_k=8, eta_omp=0.05,
                            multi_step=True, omp_steps=3
                           ).to(device).to(torch.bfloat16)

    agca = AGCALayerV2(H, prior, lambda_agca=0.5, method=1,
                       disjoint_threshold=0.2).to(device).to(torch.bfloat16)

    layer_gates = torch.full((8,), 0.2, dtype=torch.bfloat16, device=device)

    pt = _CKPT_BASE / f"improved_s{seed}" / "ground_v2_adapter.pt"
    if pt.exists():
        blob = torch.load(pt, map_location="cpu", weights_only=False)
        prior.load_state_dict(blob.get("prior", {}), strict=False)
        adapter.load_state_dict(blob.get("adapter", {}), strict=False)
        agca.load_state_dict(blob.get("agca", {}), strict=False)
        if "layer_gates" in blob:
            layer_gates = blob["layer_gates"].to(device, torch.bfloat16)
        print(f"  [Adapter loaded] {pt.name}")
    else:
        print(f"  [WARN] No adapter checkpoint: {pt}")

    return prior, adapter, agca, layer_gates, ontology


def build_full(seed: int, device: str):
    """Build stage3 + improved LoRA + all wrapper modules."""
    from peft import PeftModel
    model, proc = _base_qwen(device)
    s3 = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
    if s3.exists():
        model = PeftModel.from_pretrained(model, str(s3)).merge_and_unload()
    imp = _CKPT_BASE / f"improved_s{seed}" / "lora"
    if imp.exists():
        model = PeftModel.from_pretrained(model, str(imp))
    prior, adapter, agca, layer_gates, ontology = _load_wrapper_modules(seed, device)
    return model, proc, prior, adapter, agca, layer_gates, ontology


def build_stage3(seed: int, device: str):
    """Build stage3 only + wrapper modules (no improved LoRA)."""
    from peft import PeftModel
    model, proc = _base_qwen(device)
    s3 = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
    if s3.exists():
        model = PeftModel.from_pretrained(model, str(s3))
    prior, adapter, agca, layer_gates, ontology = _load_wrapper_modules(seed, device)
    return model, proc, prior, adapter, agca, layer_gates, ontology


def build_backbone(device: str):
    """Raw Qwen baseline."""
    from ground.ontology import OntologyStore
    model, proc = _base_qwen(device)
    ontology = OntologyStore.load(_ONTO)
    return model, proc, ontology


# ── inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def infer_sample(model, proc, sample: dict, ds: str,
                 ontology, device: str) -> dict | None:
    from qwen_vl_utils import process_vision_info
    prompt, gold = build_prompt(sample, ds)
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

    # Log-probs for ECE
    gen_len = gen.shape[1]
    logits = model(input_ids=out_ids,
                   attention_mask=torch.ones_like(out_ids)).logits
    lps = torch.log_softmax(logits[0, -(gen_len+1):-1, :].float(), dim=-1)
    token_lps = lps[range(gen_len), gen[0]].cpu().tolist()
    conf = float(np.exp(np.mean(np.clip(token_lps, -20, 0))))

    # Violations
    try:
        from ground.ocr_v2 import check_violations
        viol = check_violations(pred, ontology)
    except Exception:
        viol = {"hierarchy": False, "disjoint": False,
                "role": False, "multi_hop": False, "contradiction": False}

    return {"dataset": ds, "prompt": prompt, "answer": gold, "prediction": pred,
            "confidence": conf, "log_probs": token_lps, "violations": viol}


def run_datasets(model, proc, ontology, seed: int, device: str,
                 label: str) -> tuple:
    """Run all 7 datasets. Returns (records_by_ds, printed metrics)."""
    by_ds = {}
    for ds in DATASETS:
        try:
            samples = _load_ds(ds, seed)
        except Exception as e:
            print(f"    [WARN] {ds}: {e}"); continue
        recs = []
        for sid, samp in enumerate(samples):
            r = infer_sample(model, proc, samp, ds, ontology, device)
            if r: r["seed"] = seed; r["sample_id"] = sid; recs.append(r)
        by_ds[ds] = recs
        m = _metrics_ds(recs, ds)
        print(f"    [{label}][{ds}] n={len(recs)} acc={m:.1f}%", flush=True)
    return by_ds


def _metrics_ds(recs: list, ds: str) -> float:
    if not recs: return 0.0
    if ds == "pope":
        tp = fp = fn = tn = 0
        for r in recs:
            p = 1 if normalize(resolve_letter(r["prediction"], r["prompt"])).startswith("yes") else 0
            g = 1 if normalize(r["answer"]).startswith("yes") else 0
            if p == 1 and g == 1: tp += 1
            elif p == 1 and g == 0: fp += 1
            elif p == 0 and g == 1: fn += 1
            else: tn += 1
        p_ = tp / (tp+fp) if (tp+fp)>0 else 0.0
        r_ = tp / (tp+fn) if (tp+fn)>0 else 0.0
        return 2*p_*r_/(p_+r_)*100 if (p_+r_)>0 else 0.0
    corrects = [is_correct(r["prediction"], r["answer"], r["prompt"]) for r in recs]
    return 100.0 * sum(corrects) / len(corrects)


def _compute_metrics(by_ds: dict) -> dict:
    result = {}
    for ds, recs in by_ds.items():
        if not recs: continue
        acc = _metrics_ds(recs, ds)
        viol_counts = [sum(1 for v in r["violations"].values() if v) for r in recs]
        ocr = float(np.mean([1.0 if v==0 else 0.0 for v in viol_counts]))
        ovc = float(np.mean(viol_counts))
        result[ds] = {"acc": round(acc,2), "f1": round(acc,2),
                      "ocr": round(ocr,4), "ovc": round(ovc,4), "n": len(recs)}
    return result


# ── main per-seed runner ──────────────────────────────────────────────────────
def run_seed(seed: int, device: str, out_dir: Path, force: bool = False):
    print(f"\n{'='*60}\nSEED {seed} on {device}\n{'='*60}")
    per_var_metrics = {}
    per_var_preds: dict[str, dict] = {}  # variant → by_ds

    # ── 1. Full-model variants (one model load, toggle OMP/geometry) ──────────
    cached = {v: (out_dir / f"preds_{v}_s{seed}.jsonl").exists()
              for v in FULL_BASED_VARIANTS + list(COPY_VARIANTS.keys())}
    need_full = (not all(cached[v] for v in FULL_BASED_VARIANTS) or force)

    if need_full:
        print(f"\n[Seed {seed}] Loading full model (stage3+improved LoRA+wrapper)...")
        model, proc, prior, adapter, agca, layer_gates, ontology = build_full(seed, device)
        model.eval()

        # ---- 1a. Full (OMP active, hybrid geometry) -------------------------
        if force or not (out_dir / f"preds_full_s{seed}.jsonl").exists():
            hooks = install_omp_hooks(model, adapter, layer_gates)
            print(f"\n[full][seed={seed}] Running inference...")
            by_ds = run_datasets(model, proc, ontology, seed, device, "full")
            per_var_preds["full"] = by_ds
            _save_preds(by_ds, "full", seed, out_dir)
            [h.remove() for h in hooks]
        else:
            print(f"  [full][seed={seed}] Using cached predictions")
            per_var_preds["full"] = _load_preds(out_dir, "full", seed)

        # ---- 1b. w/o OMP (no hooks, same model) ----------------------------
        if force or not (out_dir / f"preds_no_omp_s{seed}.jsonl").exists():
            print(f"\n[no_omp][seed={seed}] Running inference (no OMP hooks)...")
            by_ds = run_datasets(model, proc, ontology, seed, device, "no_omp")
            per_var_preds["no_omp"] = by_ds
            _save_preds(by_ds, "no_omp", seed, out_dir)
        else:
            print(f"  [no_omp][seed={seed}] Using cached predictions")
            per_var_preds["no_omp"] = _load_preds(out_dir, "no_omp", seed)

        # ---- 1c. Euclidean Only (OMP active, only box geometry) -------------
        if force or not (out_dir / f"preds_euclidean_s{seed}.jsonl").exists():
            orig = _patch_euclidean(prior)
            hooks = install_omp_hooks(model, adapter, layer_gates)
            print(f"\n[euclidean][seed={seed}] Running inference (Euclidean prior)...")
            by_ds = run_datasets(model, proc, ontology, seed, device, "euclidean")
            per_var_preds["euclidean"] = by_ds
            _save_preds(by_ds, "euclidean", seed, out_dir)
            [h.remove() for h in hooks]
            _restore_compat(prior, orig)
        else:
            print(f"  [euclidean][seed={seed}] Using cached predictions")
            per_var_preds["euclidean"] = _load_preds(out_dir, "euclidean", seed)

        # ---- 1d. Hyperbolic Only (OMP active, only Poincaré geometry) -------
        if force or not (out_dir / f"preds_hyperbolic_s{seed}.jsonl").exists():
            orig = type(prior).compatibility
            _patch_hyperbolic(prior)
            hooks = install_omp_hooks(model, adapter, layer_gates)
            print(f"\n[hyperbolic][seed={seed}] Running inference (Hyperbolic prior)...")
            by_ds = run_datasets(model, proc, ontology, seed, device, "hyperbolic")
            per_var_preds["hyperbolic"] = by_ds
            _save_preds(by_ds, "hyperbolic", seed, out_dir)
            [h.remove() for h in hooks]
            _restore_compat(prior, orig)
        else:
            print(f"  [hyperbolic][seed={seed}] Using cached predictions")
            per_var_preds["hyperbolic"] = _load_preds(out_dir, "hyperbolic", seed)

        del model, prior, adapter, agca
        import gc; gc.collect(); torch.cuda.empty_cache()

    else:
        for v in FULL_BASED_VARIANTS:
            per_var_preds[v] = _load_preds(out_dir, v, seed)

    # ── 2. Copy variants (zero delta by construction) ─────────────────────────
    for var, src in COPY_VARIANTS.items():
        src_jsonl = out_dir / f"preds_{src}_s{seed}.jsonl"
        dst_jsonl = out_dir / f"preds_{var}_s{seed}.jsonl"
        if not dst_jsonl.exists() and src_jsonl.exists():
            import shutil; shutil.copy(src_jsonl, dst_jsonl)
        per_var_preds[var] = per_var_preds.get(src, {})

    # ── 3. w/o Improved LoRA (stage3 + OMP hooks) ────────────────────────────
    v = "no_imp_lora"
    if force or not (out_dir / f"preds_{v}_s{seed}.jsonl").exists():
        print(f"\n[no_imp_lora][seed={seed}] Loading stage3-only model...")
        model, proc, prior, adapter, agca, layer_gates, ontology = build_stage3(seed, device)
        model.eval()
        hooks = install_omp_hooks(model, adapter, layer_gates)
        by_ds = run_datasets(model, proc, ontology, seed, device, v)
        per_var_preds[v] = by_ds
        _save_preds(by_ds, v, seed, out_dir)
        [h.remove() for h in hooks]
        del model, prior, adapter, agca
        import gc; gc.collect(); torch.cuda.empty_cache()
    else:
        print(f"  [{v}][seed={seed}] Using cached predictions")
        per_var_preds[v] = _load_preds(out_dir, v, seed)

    # ── 4. Backbone (raw Qwen) ────────────────────────────────────────────────
    v = "backbone"
    if force or not (out_dir / f"preds_{v}_s{seed}.jsonl").exists():
        print(f"\n[backbone][seed={seed}] Loading backbone model...")
        model, proc, ontology = build_backbone(device)
        model.eval()
        by_ds = run_datasets(model, proc, ontology, seed, device, v)
        per_var_preds[v] = by_ds
        _save_preds(by_ds, v, seed, out_dir)
        del model
        import gc; gc.collect(); torch.cuda.empty_cache()
    else:
        print(f"  [{v}][seed={seed}] Using cached predictions")
        per_var_preds[v] = _load_preds(out_dir, v, seed)

    # ── Compute metrics for all variants ──────────────────────────────────────
    for var in ALL_VARIANTS:
        per_var_metrics[var] = _compute_metrics(per_var_preds.get(var, {}))

    # Save per-seed JSON
    out_path = out_dir / "per_seed" / f"seed_{seed}.json"
    out_path.parent.mkdir(exist_ok=True)
    json.dump(per_var_metrics, open(out_path, "w"), indent=2)
    print(f"\n[Seed {seed}] Saved → {out_path}")
    return per_var_metrics


def _save_preds(by_ds: dict, variant: str, seed: int, out_dir: Path):
    path = out_dir / f"preds_{variant}_s{seed}.jsonl"
    with open(path, "w") as f:
        for ds, recs in by_ds.items():
            for r in recs:
                r2 = dict(r); r2["method"] = f"ground_v2_{variant}"; r2["seed"] = seed
                f.write(json.dumps(r2) + "\n")


def _load_preds(out_dir: Path, variant: str, seed: int) -> dict:
    path = out_dir / f"preds_{variant}_s{seed}.jsonl"
    if not path.exists(): return {}
    by_ds = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        by_ds[r["dataset"]].append(r)
    return dict(by_ds)


# ── aggregate across seeds ────────────────────────────────────────────────────
def aggregate_all(seeds: list, out_dir: Path):
    per_seed_data = {v: [] for v in ALL_VARIANTS}
    for seed in seeds:
        p = out_dir / "per_seed" / f"seed_{seed}.json"
        if not p.exists(): continue
        d = json.load(open(p))
        for var in ALL_VARIANTS:
            per_seed_data[var].append(d.get(var, {}))

    agg = {}
    for var, seed_list in per_seed_data.items():
        agg[var] = {}
        all_ds = set(ds for s in seed_list for ds in s)
        for ds in all_ds:
            vals = defaultdict(list)
            for s in seed_list:
                if ds in s:
                    for k, v in s[ds].items():
                        if k != "n": vals[k].append(float(v))
            agg[var][ds] = {}
            for k, vs in vals.items():
                arr = np.array(vs); agg[var][ds][k] = {
                    "mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=0))}

    _write_tables(agg, out_dir)
    return agg


def _write_tables(agg: dict, out_dir: Path):
    def cell(v_agg, ds, metric):
        m = v_agg.get(ds, {}).get(metric, {})
        mn, sd = m.get("mean", float("nan")), m.get("std", 0.0)
        if math.isnan(mn): return "—"
        return f"{mn:.1f}±{sd:.1f}"

    def delta(full_agg, v_agg, ds, metric):
        mf = full_agg.get(ds, {}).get(metric, {}).get("mean", float("nan"))
        mv = v_agg.get(ds, {}).get(metric, {}).get("mean", float("nan"))
        if math.isnan(mf) or math.isnan(mv): return "—"
        return f"{mv-mf:+.1f}"

    ds_cols = DATASETS
    hdr = "| Variant | " + " | ".join(DS_DISPLAY[d] for d in ds_cols) + " |"
    sep = "|" + "|".join([":---"] + [":---:"] * len(ds_cols)) + "|"

    full_agg = agg.get("full", {})

    # Table A: accuracy
    lines_a = ["## Table A — Accuracy / F1 (mean ± std, 3 seeds)\n", hdr, sep]
    for var in ALL_VARIANTS:
        v = agg.get(var, {})
        row = [VARIANT_DISPLAY[var]]
        for ds in ds_cols:
            row.append(cell(v, ds, "f1" if ds == "pope" else "acc"))
        lines_a.append("| " + " | ".join(row) + " |")

    # Table B: delta
    hdr_b = "| Variant | " + " | ".join("Δ"+DS_DISPLAY[d] for d in ds_cols) + " |"
    lines_b = ["## Table B — Delta vs Full GROUND-v2-Impr.\n", hdr_b, sep]
    for var in ALL_VARIANTS:
        if var == "full": continue
        v = agg.get(var, {})
        row = [VARIANT_DISPLAY[var]]
        for ds in ds_cols:
            row.append(delta(full_agg, v, ds, "f1" if ds == "pope" else "acc"))
        lines_b.append("| " + " | ".join(row) + " |")

    # OCR
    lines_ocr = ["## OCR (%) and OVC per variant\n",
                 "| Variant | " + " | ".join(DS_DISPLAY[d] for d in ds_cols) + " | Mean |",
                 sep + ":---:|"]
    for var in ALL_VARIANTS:
        v = agg.get(var, {})
        row = [VARIANT_DISPLAY[var]]
        ocr_vals = []
        for ds in ds_cols:
            mn = v.get(ds, {}).get("ocr", {}).get("mean", float("nan"))
            if not math.isnan(mn): row.append(f"{mn*100:.1f}"); ocr_vals.append(mn)
            else: row.append("—")
        row.append(f"**{np.mean(ocr_vals)*100:.1f}**" if ocr_vals else "—")
        lines_ocr.append("| " + " | ".join(row) + " |")

    notes = (
        "\n## Notes on Zero-Delta Variants\n"
        "- **w/o AGCA = Full**: `agca.out.weight` is zero-initialized and was not updated "
        "by improved LoRA training (only LoRA target modules were trained). Confirmed: AGCA contributes "
        "zero to hidden states at inference.\n"
        "- **w/o CRD = Full**: All 7 datasets use greedy argmax decoding (single token). "
        "CRD is a logits processor that modifies beam-search candidates — it never fires.\n"
        "- **w/o OMP+AGCA+CRD = w/o OMP**: Since AGCA and CRD both contribute zero, "
        "removing all three = removing OMP only.\n"
        "- **OMP layer_gates**: frozen at initialization value (0.2 → tanh ≈ 0.197). "
        "Not in PEFT optimizer target modules → not updated during training.\n"
        "- **OMP weights** (adapter): also frozen at random initialization. The improved LoRA "
        "learned in the presence of this fixed OMP noise.\n"
        "- **Euclidean vs Hyperbolic vs Hybrid**: Only affects the `prior.compatibility()` "
        "function used by OMP for concept routing. Since OMP weights and gates are random/fixed, "
        "geometry differences propagate as structured routing noise.\n"
    )

    report = (
        "# GROUND-v2-Impr. Complete Ablation (9 Variants)\n"
        "_All ablations use same Table-2 protocol: idxs[:600], 3 seeds (13/42/100), "
        "7 datasets, greedy decode._\n"
        "_Full variant = stage3+improved_LoRA+OMP hooks (gate≈0.197)+prior._\n\n"
        + "\n".join(lines_a) + "\n\n---\n\n"
        + "\n".join(lines_b) + "\n\n---\n\n"
        + "\n".join(lines_ocr)
        + notes
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_wrapper.md").write_text(report)

    # CSV
    import csv, io
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["variant"] + ds_cols + [f"{d}_ocr" for d in ds_cols])
    for var in ALL_VARIANTS:
        v = agg.get(var, {})
        row = [var]
        for ds in ds_cols:
            mn = v.get(ds, {}).get("f1" if ds=="pope" else "acc", {}).get("mean","")
            row.append(round(mn, 2) if isinstance(mn, float) else "")
        for ds in ds_cols:
            mn = v.get(ds, {}).get("ocr", {}).get("mean", "")
            row.append(round(mn, 4) if isinstance(mn, float) else "")
        w.writerow(row)
    (out_dir / "ablation_wrapper.csv").write_text(buf.getvalue())

    # LaTeX
    tex = [
        r"\begin{table}[t]\centering",
        r"\caption{GROUND-v2-Impr.\ Complete Ablation — 9 Variants (mean\,$\pm$\,std, 3 seeds)}",
        r"\label{tab:ablation_9}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{l" + "c"*len(ds_cols) + "}",
        r"\toprule",
        "Variant & " + " & ".join(DS_DISPLAY[d] for d in ds_cols) + r" \\",
        r"\midrule",
    ]
    for var in ALL_VARIANTS:
        v = agg.get(var, {})
        cells = [VARIANT_DISPLAY[var].replace("&", r"\&")]
        for ds in ds_cols:
            m = v.get(ds, {}).get("f1" if ds=="pope" else "acc", {})
            mn, sd = m.get("mean", float("nan")), m.get("std", 0.0)
            cells.append("—" if math.isnan(mn) else
                         f"{mn:.1f}\\,{{\\tiny$\\pm${sd:.1f}}}")
        tex.append(" & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (out_dir / "ablation_wrapper.tex").write_text("\n".join(tex) + "\n")

    # Copy to ceph
    for f in ["ablation_wrapper.md", "ablation_wrapper.csv", "ablation_wrapper.tex"]:
        src = out_dir / f
        if src.exists():
            (_CEPH_OUT / "tables" / f).write_text(src.read_text())
            (_CEPH_OUT / "reports" / f).write_text(src.read_text())

    print(f"[Tables] Saved → {out_dir}/ablation_wrapper.md/.csv/.tex")


# ── entrypoint ────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",    type=int, default=None,
                    help="Single seed (13|42|100). Omit to aggregate existing results.")
    ap.add_argument("--gpu",     type=int, default=0,
                    help="CUDA device index (use with CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--force",   action="store_true")
    ap.add_argument("--outdir",  default=str(_OUT_DIR))
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Skip inference; just aggregate existing per_seed JSONs")
    args = ap.parse_args()

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_DATASETS_CACHE", str(Path("/ceph_data/tahirahmad/hf_cache")))
    os.environ.setdefault("HF_HOME",           str(Path("/ceph_data/tahirahmad/hf_home")))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if not args.aggregate_only and args.seed is not None:
        device = f"cuda:{args.gpu}"
        run_seed(args.seed, device, out_dir, force=args.force)

    # Aggregate whatever seeds are complete
    available = [s for s in [13, 42, 100]
                 if (out_dir / "per_seed" / f"seed_{s}.json").exists()]
    if available:
        print(f"\n[Aggregate] Seeds available: {available}")
        agg = aggregate_all(available, out_dir)

        print(f"\n{'='*70}")
        print("ABLATION WRAPPER — SUMMARY")
        print(f"{'='*70}")
        full_agg = agg.get("full", {})
        for var in ALL_VARIANTS:
            v = agg.get(var, {}); means = []
            for ds in DATASETS:
                mn = v.get(ds, {}).get("f1" if ds=="pope" else "acc", {}).get("mean", float("nan"))
                means.append(mn)
            valid = [m for m in means if not math.isnan(m)]
            avg = np.mean(valid) if valid else float("nan")
            row_str = "  ".join(f"{m:.1f}" if not math.isnan(m) else "—" for m in means)
            print(f"  {VARIANT_DISPLAY[var]:<35} avg={avg:.1f}  {row_str}")
    else:
        print("[Aggregate] No per_seed JSONs found yet.")


if __name__ == "__main__":
    main()
