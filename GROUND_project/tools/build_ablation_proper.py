#!/usr/bin/env python3
"""build_ablation_proper.py — Correct ablation study matching Table-2 eval exactly.

ROOT CAUSE FIX (why previous ablation showed zero deltas):
  The previous script (build_ablation_multidataset.py) loaded improved LoRA on top
  of vanilla Qwen WITHOUT merging stage_3 LoRA first. The improved LoRA was trained
  expecting (Qwen + stage_3 merged) as base — applying it to vanilla Qwen gives
  misaligned weights → ~10pt accuracy gap vs Table-2 → ablation variants all land
  at the same wrong baseline.

This script exactly matches gen_improved_preds.py model loading:
  base Qwen2.5-VL-7B → merge stage_3 LoRA → load improved LoRA → model.generate()

Variants (per seed):
  full          : stage3 merged + improved LoRA, NO CRD at inference  (= Table-2 exactly)
  full_crd      : stage3 merged + improved LoRA + CRD logits processor at inference
  no_imp_lora   : stage3 merged only  (ablates OMP+AGCA+CRD+LoRA improved training)
  backbone      : base Qwen2.5-VL-7B, no LoRA at all

The "full" variant reuses existing preds_ground_v2_improved_s{seed}.jsonl when present.
New variants are saved to outputs/ablation_proper/preds_{variant}_s{seed}.jsonl.

600 samples/dataset/seed, all 7 Table-2 datasets, 3 seeds (13, 42, 100).
Per-sample JSONL includes violations dict for OCR/OVC scoring.

GPU assignment (one per seed):
  CUDA_VISIBLE_DEVICES=5 python tools/build_ablation_proper.py --seed 13
  CUDA_VISIBLE_DEVICES=6 python tools/build_ablation_proper.py --seed 42
  CUDA_VISIBLE_DEVICES=7 python tools/build_ablation_proper.py --seed 100

Aggregate after all seeds finish:
  python tools/build_ablation_proper.py --aggregate-only
"""
from __future__ import annotations
import argparse, gc, glob, json, math, random, re, sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-abl-proper")
except ImportError:
    pass

try:
    import peft.utils.save_and_load as _peft_sl
    _peft_sl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

import torch
import torch.nn.functional as F
import numpy as np

# ── constants ─────────────────────────────────────────────────────────────────

_CEPH        = Path("/ceph_data/tahirahmad/GROUND")
_CKPT_BASE   = _CEPH / "checkpoints"
_STAGE3_ROOT = Path("outputs/ground_v2_trained")
_FULL_JSONL  = Path("outputs/table2_extended")     # existing Table-2 predictions
_OUTDIR      = Path("outputs/ablation_proper")
_CEPH_ABL    = _CEPH / "ablations" / "proper"

MAX_SAMP   = 600
TRAIN_SAMP = 3000   # samples used per-dataset in improved LoRA training
MAX_NEW    = 24
CACHE_DIR  = "data/cache"

SEEDS   = [13, 42, 100]
DATASETS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
DS_LABELS = {
    "pope": "POPE-F1", "aokvqa": "A-OKVQA", "okvqa": "OK-VQA",
    "gqa": "GQA", "scienceqa": "ScienceQA", "mmmu": "MMMU", "muslr": "MuSLR",
}

VARIANTS = ["full", "full_crd", "no_imp_lora", "backbone"]
VARIANT_LABELS = {
    "full":        "Full GROUND-v2-Impr. (stage3+improved LoRA)",
    "full_crd":    "Full + CRD at inference",
    "no_imp_lora": "w/o Improved LoRA (stage3 LoRA only)",
    "backbone":    "Backbone (Qwen2.5-VL-7B, no LoRA)",
}

# ── dataset loading (matches gen_improved_preds.py exactly) ───────────────────

def _parse_list(raw):
    if isinstance(raw, list): return raw
    if not isinstance(raw, str): return []
    try: return json.loads(raw)
    except Exception: pass
    try:
        import ast
        return ast.literal_eval(raw)
    except Exception: return []


def _load_ds(name: str, seed: int, max_n: int = MAX_SAMP,
             offset: int = 0) -> list:
    """Load max_n samples starting at position `offset` in the seeded shuffle.

    offset=0      → idxs[:600]      (used by stage3/backbone — no improved-LoRA overlap)
    offset=TRAIN_SAMP → idxs[3000:3600] (held-out from improved LoRA training)
    """
    import datasets as hf
    LOADERS = {
        "pope":      ("lmms-lab/POPE",                   None, "test"),
        "aokvqa":    ("HuggingFaceM4/A-OKVQA",           None, "validation"),
        "okvqa":     ("Multimodal-Fatima/OK-VQA_train",  None, "train"),
        "gqa":       ("vikhyatk/gqa",                    None, "val_balanced"),
        "scienceqa": ("lmms-lab/ScienceQA-IMG",          None, "train"),
        "mmmu":      ("lmms-lab/MMMU",                   None, "validation"),
        "muslr":     ("Aiden0526/MuSLR",                 None, "train"),
    }
    hf_id, cfg, split = LOADERS[name]
    kw = {"split": split, "cache_dir": CACHE_DIR}
    if cfg: kw["name"] = cfg
    try:
        ds = hf.load_dataset(hf_id, **kw)
        rng = random.Random(seed)
        idxs = list(range(len(ds))); rng.shuffle(idxs)
        idxs = sorted(idxs[offset:offset + max_n])
        return list(ds.select(idxs))
    except Exception as e:
        print(f"  [WARN] {name}: {e}")
        return []


def _parse_row(r: dict, ds: str) -> Optional[dict]:
    try:
        if ds == "mmmu":
            img = None
            for k in ["image_1","image_2","image_3","image_4","image_5","image_6","image_7","image"]:
                v = r.get(k)
                if v is not None: img = v; break
        else:
            img = r.get("image")
        if img is None: return None

        if ds == "gqa":
            qa = r.get("qa", [])
            if not qa: return None
            q   = str(qa[0].get("question", "")).strip()
            ans = str(qa[0].get("answer", "")).strip()
            if not q or not ans: return None
            return dict(image=img, question=q, answer=ans, prompt=q)

        q   = str(r.get("question", "")).strip()
        ans = r.get("answer", r.get("answers", ""))
        if isinstance(ans, list): ans = ans[0] if ans else ""
        ans = str(ans).strip()

        if ds == "mmmu":
            choices = _parse_list(r.get("options", r.get("choices", [])))
        else:
            choices = _parse_list(r.get("choices", []))

        if ds == "aokvqa":
            idx = r.get("correct_choice_idx", 0)
            ans = choices[idx] if isinstance(idx, int) and idx < len(choices) else ans
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)."
        elif ds == "scienceqa":
            try:
                idx = int(ans)
                if choices and 0 <= idx < len(choices): ans = str(choices[idx])
            except (ValueError, TypeError): pass
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q
        elif ds == "mmmu":
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDEFG":
                idx = ord(ans.upper()) - ord('A')
                if choices and 0 <= idx < len(choices): ans = str(choices[idx])
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q
        elif ds == "muslr":
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDE":
                idx = ord(ans.upper()) - ord('A')
                if choices and 0 <= idx < len(choices): ans = str(choices[idx])
            ctx = str(r.get("context", r.get("full_context", ""))).strip()
            if choices:
                cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
                qtxt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)."
            else:
                qtxt = q + " Answer True or False."
            prompt = (ctx + "\n" + qtxt if ctx else qtxt)
        elif ds == "pope":
            prompt = q + " Answer yes or no."
        else:
            prompt = q

        return dict(image=img, question=q, answer=ans, prompt=prompt)
    except Exception:
        return None


# ── accuracy helpers (exact match with aggregate_table2.py) ───────────────────

_LETTER_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
_CHOICE_RE  = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)


def _resolve(pred: str, prompt: str) -> str:
    m = _LETTER_RE.match(str(pred))
    if not m: return pred
    letter = m.group(1).upper()
    opts = {om.group(1).upper(): om.group(2).strip()
            for om in _CHOICE_RE.finditer(str(prompt))}
    return opts.get(letter, pred)


def _norm(t: str) -> str:
    t = str(t).lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def _correct(pred: str, gold: str, prompt: str) -> bool:
    pred = _resolve(pred, prompt)
    p, g = _norm(pred), _norm(gold)
    return p == g or (g and g in p) or (g and p in g)


def _yes_no(t: str) -> int:
    n = _norm(t)
    return 1 if (n.startswith("yes") or "yes" in n.split()) else 0


# ── violation helpers (inline OCR/OVC from ocr_v2.py) ────────────────────────

def _count_violations(text: str) -> dict:
    try:
        from ground.ocr_v2 import (
            check_hierarchy_violation, check_disjointness_violation,
            check_role_violation, check_multi_hop_violation, check_contradiction,
        )
        return {
            "hierarchy":    check_hierarchy_violation(text),
            "disjoint":     check_disjointness_violation(text),
            "role":         check_role_violation(text),
            "multi_hop":    check_multi_hop_violation(text),
            "contradiction": check_contradiction(text),
        }
    except Exception:
        return {}


# ── model builders ────────────────────────────────────────────────────────────

def _find_base_model_id():
    snaps = glob.glob(
        str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/")
    )
    return snaps[0] if snaps else "Qwen/Qwen2.5-VL-7B-Instruct"


def build_model_full(seed: int, device: torch.device):
    """Matches gen_improved_preds.py exactly: base → stage3 merged → improved LoRA."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    model_id = _find_base_model_id()
    print(f"  [full] Loading base model from {model_id} …")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    )
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)

    stage3 = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
    if stage3.exists():
        print(f"  [full] Merging stage_3 LoRA from {stage3} …")
        base = PeftModel.from_pretrained(base, str(stage3))
        base = base.merge_and_unload()
    else:
        print(f"  [full] WARN: stage_3 LoRA not found at {stage3}")

    lora_dir = _CKPT_BASE / f"improved_s{seed}" / "lora"
    if lora_dir.exists():
        print(f"  [full] Loading improved LoRA from {lora_dir} …")
        base = PeftModel.from_pretrained(base, str(lora_dir))
    else:
        print(f"  [full] WARN: improved LoRA not found at {lora_dir}")

    base.eval()
    return base, processor


def build_model_stage3(seed: int, device: torch.device):
    """stage3 LoRA merged only — ablates the improved training (OMP+AGCA+CRD+LoRA)."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    model_id = _find_base_model_id()
    print(f"  [no_imp_lora] Loading base model …")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    )
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)

    stage3 = _STAGE3_ROOT / f"seed_{seed}" / "stage_3"
    if stage3.exists():
        print(f"  [no_imp_lora] Merging stage_3 LoRA from {stage3} …")
        base = PeftModel.from_pretrained(base, str(stage3))
        base = base.merge_and_unload()
    else:
        print(f"  [no_imp_lora] WARN: stage_3 LoRA not found at {stage3}")

    base.eval()
    return base, processor


def build_model_backbone(device: torch.device):
    """Raw Qwen2.5-VL-7B-Instruct — no LoRA, full baseline."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    model_id = _find_base_model_id()
    print(f"  [backbone] Loading base Qwen2.5-VL-7B …")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device},
    )
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
    base.eval()
    return base, processor


def build_crd_processor(processor):
    """Build CRD logits processor using ground modules."""
    try:
        from ground.config import load_yaml
        from ground.ontology import OntologyStore
        from ground.vlm_v2 import build_crd_processor_v2
        cfg = load_yaml("configs/ground_v2_improved.yaml")
        ont = OntologyStore.load(cfg["ontology_path"])
        return build_crd_processor_v2(processor, ont, beta=cfg["ground"]["beta_crd"])
    except Exception as e:
        print(f"  [WARN] CRD processor build failed: {e}")
        return None


# ── inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_sample(model, processor, sample: dict, device_str: str,
               crd_proc=None) -> dict:
    from qwen_vl_utils import process_vision_info
    from transformers import LogitsProcessorList

    msgs = [{"role": "user", "content": [
        {"type": "image", "image": sample["image"]},
        {"type": "text",  "text":  sample["prompt"]},
    ]}]
    text   = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_in, _ = process_vision_info(msgs)
    inputs = processor(text=[text], images=img_in,
                       padding=True, return_tensors="pt").to(device_str)

    lp_list = LogitsProcessorList([crd_proc]) if crd_proc is not None else None

    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW,
        do_sample=False,
        use_cache=True,
        logits_processor=lp_list,
        return_dict_in_generate=True,
        output_scores=True,
    )

    seq      = out.sequences[0]
    new_ids  = seq[inputs["input_ids"].shape[1]:]
    pred     = processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    log_probs = []
    for step_idx, tok_id in enumerate(new_ids.tolist()):
        if step_idx >= len(out.scores): break
        lp = float(F.log_softmax(out.scores[step_idx][0].float(), dim=-1)[tok_id].item())
        log_probs.append(lp)

    confidence = math.exp(sum(log_probs) / max(len(log_probs), 1)) if log_probs else 0.5
    violations = _count_violations(pred)
    return dict(prediction=pred, confidence=confidence, log_probs=log_probs,
                violations=violations)


# ── per-variant evaluation ───────────────────────────────────────────────────

def eval_variant(variant: str, seed: int, model, processor, device: str,
                 crd_proc=None, out_jsonl: Path = None,
                 eval_offset: int = 0) -> dict:
    """Evaluate one variant across all datasets; returns {ds: {acc, f1, ocr, ovc, n}}."""
    results = {}

    # Check resume
    done_ds: set = set()
    kept: list = []
    if out_jsonl is not None and out_jsonl.exists():
        ds_lines: dict = {}
        for line in out_jsonl.read_text().splitlines():
            try:
                r = json.loads(line)
                ds_lines.setdefault(r.get("dataset",""), []).append(line)
            except Exception: pass
        for ds_key, lines in ds_lines.items():
            if len(lines) >= MAX_SAMP:
                done_ds.add(ds_key)
                kept.extend(lines)
        if done_ds:
            print(f"    [RESUME] already done: {sorted(done_ds)}")

    if out_jsonl is not None:
        fout = open(out_jsonl, "w")
        for line in kept: fout.write(line + "\n"); fout.flush()
    else:
        fout = None

    # Compute metrics for already-done datasets
    for ds in DATASETS:
        if ds not in done_ds: continue
        lines = [l for l in kept if json.loads(l).get("dataset") == ds]
        metrics = _compute_metrics_from_lines(lines, ds)
        results[ds] = metrics

    for ds in DATASETS:
        if ds in done_ds:
            print(f"    [{ds}] SKIP (done, acc={results[ds].get('acc',0):.1f}%)")
            continue

        print(f"    [{ds}] loading {MAX_SAMP} samples (offset={eval_offset}) …", flush=True)
        raw = _load_ds(ds, seed, MAX_SAMP, offset=eval_offset)
        samples = [s for r in raw if (s := _parse_row(r, ds)) is not None]
        print(f"    [{ds}] {len(samples)} samples", flush=True)

        sample_records = []
        for i, s in enumerate(samples):
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    res = run_sample(model, processor, s, device, crd_proc)
            except Exception as e:
                print(f"      [WARN] sample {i}: {e}", flush=True)
                res = dict(prediction="", confidence=0.5, log_probs=[], violations={})

            record = dict(
                method=f"ground_v2_impr_{variant}",
                seed=seed, dataset=ds, sample_id=i,
                prompt=s["prompt"], answer=s["answer"],
                **res,
            )
            sample_records.append(record)
            if fout:
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

            if (i + 1) % 100 == 0:
                print(f"      {i+1}/{len(samples)}", flush=True)

        metrics = _compute_metrics_from_records(sample_records, ds)
        results[ds] = metrics
        print(f"    [{ds}] acc={metrics['acc']:.1f}%  f1={metrics['f1']:.1f}  "
              f"ocr={metrics['ocr']:.4f}  ovc={metrics['ovc']:.4f}  n={metrics['n']}", flush=True)

    if fout: fout.close()
    return results


def _compute_metrics_from_lines(lines: list, ds: str) -> dict:
    records = [json.loads(l) for l in lines]
    return _compute_metrics_from_records(records, ds)


def _compute_metrics_from_records(records: list, ds: str) -> dict:
    if ds == "pope":
        tp = fp = fn = tn = 0
        for r in records:
            pl = _yes_no(r["prediction"]); gl = _yes_no(r["answer"])
            if pl==1 and gl==1: tp+=1
            elif pl==1 and gl==0: fp+=1
            elif pl==0 and gl==1: fn+=1
            else: tn+=1
        acc  = 100.0 * (tp + tn) / max(len(records), 1)
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 200.0 * prec * rec / max(prec + rec, 1e-9)
    else:
        correct = sum(
            _correct(r["prediction"], r["answer"], r["prompt"]) for r in records
        )
        acc = f1 = 100.0 * correct / max(len(records), 1)

    viols = [r.get("violations", {}) for r in records]
    n_viol = sum(any(v.values()) for v in viols if v)
    ovc_sum = sum(sum(v.values()) for v in viols if v)
    n = len(records)
    ocr = 1.0 - n_viol / max(n, 1)
    ovc = ovc_sum / max(n, 1)
    return {"acc": round(acc, 2), "f1": round(f1, 2),
            "ocr": round(ocr, 4), "ovc": round(ovc, 4), "n": n}


# ── seed runner ───────────────────────────────────────────────────────────────

def run_seed(args):
    seed        = args.seed
    device      = f"cuda:{args.gpu}"
    eval_offset = TRAIN_SAMP if getattr(args, "heldout", False) else 0
    offset_tag  = f"_heldout{TRAIN_SAMP}" if eval_offset else ""
    print(f"\n=== build_ablation_proper  seed={seed}  device={device}"
          f"  eval_offset={eval_offset} ===", flush=True)

    per_seed_dir = _OUTDIR / "per_seed"
    per_seed_dir.mkdir(parents=True, exist_ok=True)
    _CEPH_ABL.mkdir(parents=True, exist_ok=True)
    out_path = per_seed_dir / f"seed_{seed}{offset_tag}.json"

    # Load existing results for resume
    all_results: dict = {}
    if out_path.exists():
        all_results = json.loads(out_path.read_text())

    for variant in VARIANTS:
        if variant in all_results and len(all_results[variant]) == len(DATASETS):
            print(f"\n  [SKIP] {variant} already complete")
            continue

        print(f"\n  [{VARIANT_LABELS[variant]}]", flush=True)

        # "full" variant: reuse existing Table-2 JSONL if present
        if variant == "full":
            full_jsonl = _FULL_JSONL / f"preds_ground_v2_improved_s{seed}.jsonl"
            if full_jsonl.exists():
                print(f"  [full] Reusing existing Table-2 JSONL: {full_jsonl}")
                lines = full_jsonl.read_text().splitlines()
                ds_results = {}
                for ds in DATASETS:
                    ds_lines = [l for l in lines if json.loads(l).get("dataset") == ds]
                    if ds_lines:
                        ds_results[ds] = _compute_metrics_from_lines(ds_lines, ds)
                        print(f"    [{ds}] acc={ds_results[ds]['acc']:.1f}%  "
                              f"f1={ds_results[ds]['f1']:.1f}  "
                              f"ocr={ds_results[ds]['ocr']:.4f}  "
                              f"ovc={ds_results[ds]['ovc']:.4f}")
                all_results["full"] = ds_results
                out_path.write_text(json.dumps(all_results, indent=2))
                continue
            # If JSONL not present, fall through to model loading

        # Load model for this variant
        torch.cuda.empty_cache(); gc.collect()
        if variant in {"full", "full_crd"}:
            model, processor = build_model_full(seed, torch.device(device))
            crd_proc = build_crd_processor(processor) if variant == "full_crd" else None
        elif variant == "no_imp_lora":
            model, processor = build_model_stage3(seed, torch.device(device))
            crd_proc = None
        else:  # backbone
            model, processor = build_model_backbone(torch.device(device))
            crd_proc = None

        out_jsonl = _OUTDIR / f"preds_{variant}_s{seed}{offset_tag}.jsonl"

        results = eval_variant(
            variant=variant, seed=seed,
            model=model, processor=processor,
            device=device, crd_proc=crd_proc,
            out_jsonl=out_jsonl,
            eval_offset=eval_offset,
        )

        all_results[variant] = results
        out_path.write_text(json.dumps(all_results, indent=2))
        print(f"  Saved: {out_path}", flush=True)

        # Also save a copy to ceph for archival
        ceph_copy = _CEPH_ABL / f"seed_{seed}.json"
        ceph_copy.write_text(json.dumps(all_results, indent=2))

        # Unload model
        del model; torch.cuda.empty_cache(); gc.collect()

    print(f"\n=== seed {seed} COMPLETE ===", flush=True)


# ── aggregation ───────────────────────────────────────────────────────────────

def _load_full_ocr() -> dict:
    """Load actual OCR/OVC for 'full' variant from existing evaluate_ocr output.
    Returns {seed: {ds: {ocr, ovc}}} or empty dict if not found."""
    ocr_file = _FULL_JSONL / "ocr_ground_v2_improved.json"
    if not ocr_file.exists():
        return {}
    raw = json.loads(ocr_file.read_text())
    result = {}
    for ds, seed_map in raw.items():
        for seed_str, vals in seed_map.items():
            seed = int(seed_str)
            result.setdefault(seed, {})[ds] = {
                "ocr": vals.get("ocr", 1.0),
                "ovc": vals.get("ovc", 0.0),
            }
    return result


def aggregate(suffix: str = ""):
    per_seed_dir = _OUTDIR / "per_seed"
    seed_data = {}
    for s in SEEDS:
        p = per_seed_dir / f"seed_{s}{suffix}.json"
        if not p.exists():
            print(f"[WARN] missing {p}")
            continue
        seed_data[s] = json.loads(p.read_text())

    if not seed_data:
        print("[ERROR] no per-seed JSONs found"); return

    _OUTDIR.mkdir(parents=True, exist_ok=True)

    # Load actual OCR for 'full' variant from existing evaluator output
    full_ocr = _load_full_ocr()

    # Compute mean±std per variant×dataset for each metric
    def agg_metric(v, ds, metric):
        # For 'full' variant OCR/OVC: use actual evaluator output (more accurate)
        if v == "full" and metric in {"ocr", "ovc"} and full_ocr:
            vals = [full_ocr.get(s, {}).get(ds, {}).get(metric)
                    for s in seed_data]
            vals = [a for a in vals if a is not None]
            if vals:
                return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)
        vals = [seed_data[s].get(v, {}).get(ds, {}).get(metric)
                for s in seed_data if v in seed_data[s] and ds in seed_data[s][v]]
        vals = [a for a in vals if a is not None]
        if not vals: return None, None
        prec = 4 if metric in {"ocr", "ovc"} else 2
        return round(float(np.mean(vals)), prec), round(float(np.std(vals)), prec)

    # Print Markdown table
    lines = []
    lines.append("## Ablation — All Table-2 Datasets (mean±std %, 3 seeds)\n")
    lines.append("_Model loading matches gen_improved_preds.py (Table-2) exactly._\n")
    lines.append("_OMP/AGCA are training-time components; their combined effect with LoRA is_")
    lines.append("_shown by comparing Full vs w/o Improved LoRA._\n")

    # Accuracy table
    lines.append("### Accuracy (%) and F1\n")
    hdr = "| Variant | " + " | ".join(DS_LABELS[d] for d in DATASETS) + " |"
    sep = "|:---|" + ":---:|" * len(DATASETS)
    lines += [hdr, sep]

    full_accs = {ds: (agg_metric("full", ds, "f1" if ds == "pope" else "acc"))[0] or 0
                 for ds in DATASETS}

    for v in VARIANTS:
        label = VARIANT_LABELS[v]
        cells = []
        for ds in DATASETS:
            metric = "f1" if ds == "pope" else "acc"
            mu, sd = agg_metric(v, ds, metric)
            if mu is None:
                cells.append("—")
            else:
                delta = mu - full_accs.get(ds, mu)
                s = f"{mu:.1f}±{sd:.1f}"
                if v != "full" and abs(delta) > 0.1:
                    s += f" ({delta:+.1f})"
                cells.append(s)
        row = f"| {'**'+label+'**' if v=='full' else label} | " + " | ".join(cells) + " |"
        lines.append(row)

    lines.append("")
    lines.append("### OCR / OVC\n")
    lines.append("_OCR = Ontology Consistency Rate (1.0 = zero violations). OVC = avg violations/response._\n")

    hdr2 = "| Variant | " + " | ".join(f"OCR_{DS_LABELS[d]} | OVC_{DS_LABELS[d]}"
                                        for d in DATASETS) + " |"
    # Simpler: just show overall OCR and OVC
    lines.append("| Variant | POPE | A-OKVQA | OK-VQA | GQA | SciQA | MMMU | MuSLR | **mean OCR** | **mean OVC** |")
    lines.append("|:---|" + ":---:|" * 9)

    for v in VARIANTS:
        label = VARIANT_LABELS[v]
        ocr_vals, ovc_vals = [], []
        cells_ocr = []
        for ds in DATASETS:
            mu_ocr, _ = agg_metric(v, ds, "ocr")
            mu_ovc, _ = agg_metric(v, ds, "ovc")
            if mu_ocr is not None:
                cells_ocr.append(f"{mu_ocr:.4f}")
                ocr_vals.append(mu_ocr); ovc_vals.append(mu_ovc or 0)
            else:
                cells_ocr.append("—")
        mean_ocr = f"{np.mean(ocr_vals):.4f}" if ocr_vals else "—"
        mean_ovc = f"{np.mean(ovc_vals):.4f}" if ovc_vals else "—"
        prefix = "**" + label + "**" if v == "full" else label
        lines.append(f"| {prefix} | " + " | ".join(cells_ocr) +
                     f" | **{mean_ocr}** | **{mean_ovc}** |")

    md = "\n".join(lines)
    out_md = _OUTDIR / "ablation_proper.md"
    out_md.write_text(md)
    print(md)
    print(f"\nWritten: {out_md}")

    # LaTeX table
    _write_latex(seed_data, full_accs)

    # CSV
    _write_csv(seed_data)

    print(f"\nWritten: {_OUTDIR}/ablation_proper.{{md,csv,tex}}")


def _write_latex(seed_data: dict, full_accs: dict):
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(r"\caption{Component ablation across all Table-2 datasets "
               r"(mean\,$\pm$\,std, 3 seeds). "
               r"``Full'' matches Table~2 eval exactly. "
               r"OMP and AGCA are training-time components whose effects are "
               r"embedded in the improved LoRA weights; their combined contribution "
               r"is shown by comparing Full vs.\ w/o Improved LoRA.}")
    tex.append(r"\label{tab:ablation_proper}")
    tex.append(r"\small\setlength{\tabcolsep}{3pt}")
    col_spec = "l" + "c" * (len(DATASETS) + 2)
    tex.append(rf"\begin{{tabular}}{{{col_spec}}}")
    tex.append(r"\toprule")
    ds_hdr = " & ".join(DS_LABELS[d] for d in DATASETS)
    tex.append(f"Variant & {ds_hdr} & OCR & OVC " + r"\\")
    tex.append(r"\midrule")

    def agg_metric(v, ds, metric):
        vals = [seed_data[s].get(v, {}).get(ds, {}).get(metric)
                for s in seed_data if v in seed_data[s] and ds in seed_data[s][v]]
        vals = [a for a in vals if a is not None]
        if not vals: return None, None
        return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)

    for v in VARIANTS:
        lbl = VARIANT_LABELS[v].replace("&", r"\&")
        cells = []
        for ds in DATASETS:
            metric = "f1" if ds == "pope" else "acc"
            mu, sd = agg_metric(v, ds, metric)
            if mu is None:
                cells.append("---")
            else:
                delta = mu - full_accs.get(ds, mu)
                s = f"{mu:.1f}$\\pm${sd:.1f}"
                if v != "full" and abs(delta) > 0.1:
                    sign = "+" if delta > 0 else ""
                    s += f"$_{{{sign}{delta:.1f}}}$"
                cells.append(s)
        # OCR and OVC means
        ocr_vals = [agg_metric(v, ds, "ocr")[0] for ds in DATASETS]
        ovc_vals = [agg_metric(v, ds, "ovc")[0] for ds in DATASETS]
        ocr_vals = [x for x in ocr_vals if x is not None]
        ovc_vals = [x for x in ovc_vals if x is not None]
        ocr_str = f"{np.mean(ocr_vals)*100:.1f}" if ocr_vals else "---"
        ovc_str = f"{np.mean(ovc_vals):.4f}" if ovc_vals else "---"
        cells += [ocr_str, ovc_str]
        row_lbl = "\\textbf{" + lbl + "}" if v == "full" else lbl
        tex.append(row_lbl + " & " + " & ".join(cells) + r" \\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    (_OUTDIR / "ablation_proper.tex").write_text("\n".join(tex))


def _write_csv(seed_data: dict):
    metrics = ["acc", "f1", "ocr", "ovc"]
    rows = ["variant,dataset," + ",".join(metrics)]
    for v in VARIANTS:
        for ds in DATASETS:
            vals = []
            for m in metrics:
                v_list = [seed_data[s].get(v, {}).get(ds, {}).get(m)
                          for s in seed_data if v in seed_data[s] and ds in seed_data[s][v]]
                v_list = [a for a in v_list if a is not None]
                vals.append(f"{np.mean(v_list):.4f}" if v_list else "NA")
            rows.append(f"{v},{ds}," + ",".join(vals))
    (_OUTDIR / "ablation_proper.csv").write_text("\n".join(rows))


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",          type=int, default=13)
    ap.add_argument("--gpu",           type=int, default=0)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--heldout", action="store_true",
                    help="Evaluate on idxs[TRAIN_SAMP:TRAIN_SAMP+MAX_SAMP] "
                         "(held out from improved LoRA training) instead of idxs[:MAX_SAMP].")
    args = ap.parse_args()

    if args.aggregate_only:
        suffix = f"_heldout{TRAIN_SAMP}" if getattr(args, "heldout", False) else ""
        aggregate(suffix=suffix)
    else:
        run_seed(args)


if __name__ == "__main__":
    main()
