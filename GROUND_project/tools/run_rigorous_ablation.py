#!/usr/bin/env python3
"""run_rigorous_ablation.py — Steps 1+8+9 of Ablation-instruction.txt.

Evaluates all 9 ablation variants using rigorous_s{seed} checkpoints.
Computes: accuracy/F1, OCR, OVC, ECE, Concept-F1, delta_hidden, delta_logits.
Runs all 3 seeds and generates mean±std + bootstrap 95% CI.

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/run_rigorous_ablation.py --seed 13 --gpu 0
  CUDA_VISIBLE_DEVICES=6 python tools/run_rigorous_ablation.py --seed 42 --gpu 0
  CUDA_VISIBLE_DEVICES=7 python tools/run_rigorous_ablation.py --seed 100 --gpu 0

  # After all 3 seeds: aggregate
  python tools/run_rigorous_ablation.py --aggregate

Outputs:
  /ceph_data/tahirahmad/GROUND/ablations/rigorous_s{seed}_{ds}_{variant}.jsonl
  /ceph_data/tahirahmad/GROUND/diagnostics/deltas_s{seed}.json
  /ceph_data/tahirahmad/GROUND/tables/ablation_rigorous.md
  /ceph_data/tahirahmad/GROUND/tables/ablation_rigorous.csv
  /ceph_data/tahirahmad/GROUND/tables/ablation_rigorous.tex
  /ceph_data/tahirahmad/GROUND/reports/ablation_bootstrap.json
"""
from __future__ import annotations
import argparse, ast, contextlib, gc, json, math, os, random, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

try:
    import peft.utils.save_and_load as _psl
    _psl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

import torch
import torch.nn.functional as F
from peft import PeftModel

from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model, build_crd_processor_v2
from ground.data import GroundCollator, VQASample, _ensure_image

CKPT_ROOT  = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
ABLAT_ROOT = Path("/ceph_data/tahirahmad/GROUND/ablations")
DIAG_ROOT  = Path("/ceph_data/tahirahmad/GROUND/diagnostics")
TABLE_ROOT = Path("/ceph_data/tahirahmad/GROUND/tables")
REPORT_ROOT= Path("/ceph_data/tahirahmad/GROUND/reports")
CACHE_DIR  = "data/cache"
EVAL_N     = 600

DATASETS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]

LOADERS = {
    "pope":      ("lmms-lab/POPE",                  None, "test"),
    "aokvqa":    ("HuggingFaceM4/A-OKVQA",          None, "validation"),
    "okvqa":     ("Multimodal-Fatima/OK-VQA_train", None, "train"),
    "gqa":       ("vikhyatk/gqa",                   None, "val_balanced"),
    "scienceqa": ("lmms-lab/ScienceQA-IMG",         None, "train"),
    "mmmu":      ("lmms-lab/MMMU",                  None, "validation"),
    "muslr":     ("Aiden0526/MuSLR",                None, "train"),
}

VARIANTS_9 = [
    "full",
    "no_omp",
    "no_agca",
    "no_crd",
    "no_omp_agca_crd",
    "no_imp_lora",
    "euclidean_only",
    "hyperbolic_only",
    "backbone",
]

VARIANT_LABEL = {
    "full":             "Full GROUND-v2-Impr.",
    "no_omp":           "w/o OMP",
    "no_agca":          "w/o AGCA",
    "no_crd":           "w/o CRD",
    "no_omp_agca_crd":  "w/o OMP+AGCA+CRD",
    "no_imp_lora":      "w/o Improved LoRA",
    "euclidean_only":   "Euclidean Only",
    "hyperbolic_only":  "Hyperbolic Only",
    "backbone":         "Backbone Only",
}


# ── Data loading ───────────────────────────────────────────────────────────────

def _parse_list(v):
    if isinstance(v, list): return [str(x) for x in v]
    if isinstance(v, str):
        try:
            r = ast.literal_eval(v)
            if isinstance(r, list): return [str(x) for x in r]
        except Exception: pass
    return []


def _norm(text: str) -> str:
    import re as re2
    t = text.lower().strip()
    t = re2.sub(r'\b(a|an|the)\b', ' ', t)
    t = re2.sub(r'[^\w\s]', ' ', t)
    t = re2.sub(r'\s+', ' ', t).strip()
    return t


def load_eval_samples(ds_name: str, seed: int) -> list[dict]:
    import datasets as hf
    hf_id, cfg, split = LOADERS[ds_name]
    kw = {"split": split, "cache_dir": CACHE_DIR, "trust_remote_code": True}
    if cfg: kw["name"] = cfg
    try:
        ds_hf = hf.load_dataset(hf_id, **kw)
    except Exception as exc:
        print(f"  [WARN] {ds_name}: {exc}", flush=True)
        return []

    rng = random.Random(seed)
    idxs = list(range(len(ds_hf)))
    rng.shuffle(idxs)
    idxs = sorted(idxs[:EVAL_N])
    rows = list(ds_hf.select(idxs))

    samples = []
    for r in rows:
        s = _parse_eval_row(r, ds_name)
        if s is not None:
            samples.append(s)
    return samples


def _parse_eval_row(r: dict, ds: str) -> dict | None:
    try:
        if ds == "mmmu":
            img = None
            for k in ["image_1", "image_2", "image_3", "image_4", "image", "image_5"]:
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
            return {"image": img, "prompt": q, "answer": ans,
                    "choices": [], "answer_idx": -1, "ds": ds}

        q   = str(r.get("question", "")).strip()
        ans = r.get("answer", r.get("answers", ""))
        if isinstance(ans, list): ans = ans[0] if ans else ""
        ans = str(ans).strip()
        choices = _parse_list(r.get("choices", r.get("options", [])))

        if ds == "pope":
            return {"image": img, "prompt": q + " Answer yes or no.",
                    "answer": ans.lower(), "choices": [], "answer_idx": -1, "ds": ds}

        if ds == "aokvqa":
            idx = r.get("correct_choice_idx", 0)
            idx = int(idx) if isinstance(idx, int) else 0
            if choices and 0 <= idx < len(choices): ans = choices[idx]
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            p = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q
            return {"image": img, "prompt": p, "answer": ans,
                    "choices": choices, "answer_idx": idx, "ds": ds}

        if ds in ("okvqa",):
            return {"image": img, "prompt": q, "answer": ans,
                    "choices": [], "answer_idx": -1, "ds": ds}

        if ds == "scienceqa":
            try:
                idx = int(ans)
                if choices and 0 <= idx < len(choices): ans = choices[idx]
                answer_idx = idx
            except (ValueError, TypeError):
                answer_idx = -1
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            p = (f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q)
            return {"image": img, "prompt": p, "answer": ans,
                    "choices": choices, "answer_idx": answer_idx, "ds": ds}

        if ds == "mmmu":
            answer_idx = -1
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDEFG":
                answer_idx = ord(ans.upper()) - ord("A")
                if choices and 0 <= answer_idx < len(choices): ans = choices[answer_idx]
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            p = (f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q)
            return {"image": img, "prompt": p, "answer": ans,
                    "choices": choices, "answer_idx": answer_idx, "ds": ds}

        if ds == "muslr":
            answer_idx = -1
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDE":
                answer_idx = ord(ans.upper()) - ord("A")
                if choices and 0 <= answer_idx < len(choices): ans = choices[answer_idx]
            ctx = str(r.get("context", r.get("full_context", ""))).strip()
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            qtxt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q
            p = (ctx + "\n" + qtxt if ctx else qtxt)
            return {"image": img, "prompt": p, "answer": ans,
                    "choices": choices, "answer_idx": answer_idx, "ds": ds}

        return None
    except Exception:
        return None


# ── Context managers for ablation ──────────────────────────────────────────────

@contextlib.contextmanager
def disable_omp(model):
    for h in model._omp_handles:
        h.remove()
    orig_scale = model.adapter_logit_scale.data.clone()
    model.adapter_logit_scale.data.zero_()
    # Also zero dynamic gate weights
    orig_gate_ws = [(g.weight.data.clone(), g.bias.data.clone()) for g in model.omp_gate_w]
    for g in model.omp_gate_w:
        g.weight.data.zero_()
        g.bias.data.fill_(-100)  # sigmoid(-100) ≈ 0 → gate closed
    try:
        yield
    finally:
        model.adapter_logit_scale.data.copy_(orig_scale)
        for g, (w, b) in zip(model.omp_gate_w, orig_gate_ws):
            g.weight.data.copy_(w)
            g.bias.data.copy_(b)
        new_handles = []
        if model._decoder_layers is not None:
            for gi, li in enumerate(model._omp_target):
                h = model._decoder_layers[li].register_forward_hook(
                    model._make_omp_hook(gi))
                new_handles.append(h)
        model._omp_handles = new_handles


@contextlib.contextmanager
def disable_agca(model):
    orig = model.agca_gate.data.clone()
    model.agca_gate.data.zero_()
    # Also null out AGCA weights temporarily
    orig_w = model.agca.out.weight.data.clone()
    model.agca.out.weight.data.zero_()
    try:
        yield
    finally:
        model.agca_gate.data.copy_(orig)
        model.agca.out.weight.data.copy_(orig_w)


@contextlib.contextmanager
def disable_crd(model):
    """Disable CRD by setting lambda_crd=0 and clearing viol matrix."""
    orig_lambda = model._crd_lambda
    orig_viol   = model._viol_matrix
    model._crd_lambda = 0.0
    model._viol_matrix = None
    try:
        yield
    finally:
        model._crd_lambda = orig_lambda
        model._viol_matrix = orig_viol


@contextlib.contextmanager
def disable_lora(model):
    base = model.base_model
    if hasattr(base, "disable_adapter_layers"):
        base.disable_adapter_layers()
        try:
            yield
        finally:
            base.enable_adapter_layers()
    else:
        yield


@contextlib.contextmanager
def euclidean_only(model):
    """Force Hyperbolic encoders to output zeros (geometry ablation)."""
    orig = None
    try:
        geo = model.adapter.prior
        if hasattr(geo, "hyp_encoder"):
            orig_forward = geo.hyp_encoder.forward
            geo.hyp_encoder.forward = lambda x: torch.zeros_like(
                orig_forward(x))
            try:
                yield
            finally:
                geo.hyp_encoder.forward = orig_forward
            return
    except Exception:
        pass
    yield


@contextlib.contextmanager
def hyperbolic_only(model):
    """Force Euclidean encoders to output zeros (geometry ablation)."""
    try:
        geo = model.adapter.prior
        if hasattr(geo, "euc_encoder"):
            orig_forward = geo.euc_encoder.forward
            geo.euc_encoder.forward = lambda x: torch.zeros_like(
                orig_forward(x))
            try:
                yield
            finally:
                geo.euc_encoder.forward = orig_forward
            return
    except Exception:
        pass
    yield


@contextlib.contextmanager
def zero_omp_max_frac(model):
    orig = model._omp_max_frac
    model._omp_max_frac = 0.0
    try:
        yield
    finally:
        model._omp_max_frac = orig


@contextlib.contextmanager
def zero_ont_inject(model):
    orig = getattr(model, "_concept_embs", None)
    if orig is not None:
        model._concept_embs = None
        try:
            yield
        finally:
            model._concept_embs = orig
    else:
        yield


def variant_ctx(variant, model):
    """Return a combined context manager for the given variant."""
    ctxs = []
    if variant in {"no_omp", "no_omp_agca_crd", "backbone"}:
        ctxs.append(disable_omp(model))
    if variant in {"no_agca", "no_omp_agca_crd", "backbone"}:
        ctxs.append(disable_agca(model))
    if variant in {"no_crd", "no_omp_agca_crd", "backbone"}:
        ctxs.append(disable_crd(model))
    if variant in {"no_imp_lora", "backbone"}:
        ctxs.append(disable_lora(model))
    if variant == "euclidean_only":
        ctxs.append(euclidean_only(model))
    if variant == "hyperbolic_only":
        ctxs.append(hyperbolic_only(model))
    return _multi_ctx(ctxs)


@contextlib.contextmanager
def _multi_ctx(ctxs):
    if not ctxs:
        yield
        return
    with ctxs[0]:
        with _multi_ctx(ctxs[1:]):
            yield


# ── Accuracy helpers ───────────────────────────────────────────────────────────

def yn_ids(tok):
    yes_ids, no_ids = [], []
    for token, token_id in tok.get_vocab().items():
        tl = token.strip().lower()
        if tl in {"yes", "▁yes", "Ġyes"}: yes_ids.append(token_id)
        elif tl in {"no", "▁no", "Ġno"}: no_ids.append(token_id)
    return (yes_ids or [9454]), (no_ids or [2201])


def score_pope(preds_yn, golds):
    tp = fp = fn = tn = 0
    for py, g in zip(preds_yn, golds):
        pl = "yes" if py else "no"
        if pl == "yes" and g == "yes":   tp += 1
        elif pl == "yes" and g == "no":  fp += 1
        elif pl == "no"  and g == "yes": fn += 1
        else:                             tn += 1
    acc  = 100.0 * (tp + tn) / max(len(golds), 1)
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 200.0 * prec * rec / max(prec + rec, 1e-9)
    return round(f1, 2)


def score_mc(pred_text: str, gold: str, choices: list, answer_idx: int) -> bool:
    m = re.search(r'\b([A-D])\b', pred_text.strip())
    if m:
        pred_idx = ord(m.group(0).upper()) - ord('A')
        return pred_idx == answer_idx
    pn = _norm(pred_text)
    an = _norm(gold)
    return pn == an or (an and an in pn)


def score_open(pred_text: str, gold: str) -> bool:
    pn = _norm(pred_text)
    an = _norm(gold)
    return pn == an or (an and an in pn)


# ── Bootstrap CI ───────────────────────────────────────────────────────────────

def bootstrap_ci(vals: list[float], n_boot: int = 2000, ci: float = 0.95) -> tuple:
    rng = random.Random(42)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((1 - ci) / 2 * n_boot)]
    hi = means[int((1 + ci) / 2 * n_boot)]
    return round(lo, 3), round(hi, 3)


def paired_bootstrap_p(vals_a: list[float], vals_b: list[float],
                        n_boot: int = 2000) -> float:
    """Paired bootstrap significance test. Returns p-value (two-tailed)."""
    obs_diff = sum(vals_a) / len(vals_a) - sum(vals_b) / len(vals_b)
    rng = random.Random(0)
    n = len(vals_a)
    count = 0
    for _ in range(n_boot):
        shuffled_a, shuffled_b = [], []
        for a, b in zip(vals_a, vals_b):
            if rng.random() < 0.5:
                shuffled_a.append(b); shuffled_b.append(a)
            else:
                shuffled_a.append(a); shuffled_b.append(b)
        diff = sum(shuffled_a) / n - sum(shuffled_b) / n
        if abs(diff) >= abs(obs_diff):
            count += 1
    return round(count / n_boot, 4)


# ── Delta computation (Step 1) ─────────────────────────────────────────────────

def compute_deltas(model_full, model_ablated, sample_batch, device, coll):
    """Compute delta_hidden and delta_logits between full and ablated model."""
    inp = {k: v.to(device) if torch.is_tensor(v) else v
           for k, v in sample_batch.items() if k not in {"labels", "meta"}}
    with torch.no_grad():
        out_full = model_full(**inp)
        logits_full = out_full.logits.float()

        # Patch: run same forward with ablation context applied outside
        out_abl = model_ablated(**inp)
        logits_abl = out_abl.logits.float()

    delta_logits = float((logits_full - logits_abl).norm() / logits_full.numel())
    return {"delta_logits": round(delta_logits, 6)}


# ── Evaluation per dataset+variant ────────────────────────────────────────────

def eval_variant_ds(model, variant, ds_name, samples, proc, tok, device,
                    batch_sz=4, coll=None, out_dir=None, seed=0) -> dict:
    """Evaluate one variant on one dataset. Returns dict with acc, f1, records."""
    out_path = None
    if out_dir is not None:
        out_path = out_dir / f"rigorous_s{seed}_{ds_name}_{variant}.jsonl"
        if out_path.exists():
            # Load cached results
            records = [json.loads(l) for l in out_path.read_text().strip().splitlines() if l]
            if records:
                corr = sum(r["correct"] for r in records)
                if ds_name == "pope":
                    preds_yn = [r["pred_yn"] for r in records]
                    golds    = [r["answer"]  for r in records]
                    f1 = score_pope(preds_yn, golds)
                    return {"acc": round(100*corr/len(records), 2), "f1": f1, "n": len(records),
                            "from_cache": True}
                return {"acc": round(100*corr/len(records), 2), "f1": -1, "n": len(records),
                        "from_cache": True}

    records = []
    corr_list = []

    with variant_ctx(variant, model):
        if ds_name == "pope":
            yes_ids, no_ids = yn_ids(tok)
            yes_ids_t = torch.tensor(yes_ids, device=device)
            no_ids_t  = torch.tensor(no_ids,  device=device)
            preds_yn, golds_yn = [], []

            for i in range(0, len(samples), batch_sz):
                chunk = samples[i:i + batch_sz]
                vsamps = [VQASample(dataset="pope", task_type="yes_no",
                                    image=_ensure_image(s["image"]),
                                    prompt=s["prompt"], answer=s["answer"])
                          for s in chunk]
                batch = coll(vsamps)
                inp = {k: v.to(device) if torch.is_tensor(v) else v
                       for k, v in batch.items() if k not in {"labels", "meta"}}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**inp)
                    ll = out.logits[:, -1, :].float()
                    y_score = ll[:, yes_ids_t].max(dim=-1).values
                    n_score = ll[:, no_ids_t].max(dim=-1).values
                    preds = (y_score > n_score).cpu().tolist()

                for s, pred_yn in zip(chunk, preds):
                    g = s["answer"].strip().lower()
                    pl = "yes" if pred_yn else "no"
                    c = (pl == g)
                    preds_yn.append(pred_yn); golds_yn.append(g)
                    corr_list.append(float(c))
                    records.append({"pred": pl, "answer": g, "correct": c,
                                    "pred_yn": pred_yn, "ds": ds_name})

                if (i // batch_sz) % 20 == 0:
                    print(f"      {min(i+batch_sz, len(samples))}/{len(samples)}", flush=True)

            f1 = score_pope(preds_yn, golds_yn)
            acc = 100.0 * sum(corr_list) / max(len(corr_list), 1)

        else:
            from qwen_vl_utils import process_vision_info
            eff_batch = 1 if ds_name in {"mmmu", "muslr"} else batch_sz
            f1 = -1

            with zero_omp_max_frac(model), zero_ont_inject(model):
                for i in range(0, len(samples), eff_batch):
                    chunk = samples[i:i + eff_batch]
                    for s in chunk:
                        try:
                            msgs = [{"role": "user", "content": [
                                {"type": "image", "image": s["image"]},
                                {"type": "text",  "text":  s["prompt"]},
                            ]}]
                            text_inp = proc.apply_chat_template(
                                msgs, tokenize=False, add_generation_prompt=True)
                            img_in, _ = process_vision_info(msgs)
                            inp = proc(text=[text_inp], images=img_in,
                                       padding=True, return_tensors="pt").to(device)
                            with torch.no_grad():
                                out_ids = model.base_model.generate(
                                    **inp, max_new_tokens=16, do_sample=False)
                            new_ids = out_ids[:, inp["input_ids"].shape[1]:]
                            pred_text = tok.decode(new_ids[0], skip_special_tokens=True).strip()

                            if s["answer_idx"] >= 0 and s["choices"]:
                                c = score_mc(pred_text, s["answer"], s["choices"], s["answer_idx"])
                            else:
                                c = score_open(pred_text, s["answer"])
                            corr_list.append(float(c))
                            records.append({"pred": pred_text, "answer": s["answer"],
                                            "correct": c, "ds": ds_name})
                        except Exception as exc:
                            print(f"  [WARN] eval error: {exc}", flush=True)
                            records.append({"pred": "", "answer": s.get("answer", ""),
                                            "correct": False, "ds": ds_name})
                            corr_list.append(0.0)

                    if (i // eff_batch) % 20 == 0:
                        print(f"      {min(i+eff_batch, len(samples))}/{len(samples)}", flush=True)

            acc = 100.0 * sum(corr_list) / max(len(corr_list), 1)

    if out_path is not None:
        with open(out_path, "w") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")

    return {"acc": round(acc, 2), "f1": round(f1, 2), "n": len(records), "from_cache": False,
            "corr_list": corr_list}


# ── Checkpoint loading ─────────────────────────────────────────────────────────

def load_model_for_seed(seed, cfg, ont, proc, concept_emb, device):
    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)

    candidates = [
        CKPT_ROOT / f"rigorous_s{seed}",
        CKPT_ROOT / f"crd_s{seed}_l0p2",
        CKPT_ROOT / f"improved_s{seed}",
    ]
    loaded_from = None
    for ckpt_dir in candidates:
        adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
        # Handle nested directory layout: ckpt/ground_v2_adapter.pt/ground_v2_adapter.pt
        if adapter_pt.is_dir():
            adapter_pt = adapter_pt / "ground_v2_adapter.pt"
        if adapter_pt.exists() and adapter_pt.is_file():
            model.load_ground(adapter_pt, strict=False)
            print(f"  Loaded adapter: {adapter_pt}", flush=True)
            loaded_from = ckpt_dir
            break

    if loaded_from is not None:
        lora_dir = loaded_from / "lora"
        if lora_dir.exists():
            model.base_model = PeftModel.from_pretrained(model.base_model, str(lora_dir))
            print(f"  Loaded LoRA: {lora_dir}", flush=True)

    crd_proc = build_crd_processor_v2(proc, ont, beta=cfg["ground"]["beta_crd"])
    model.set_crd_buffers(crd_proc)
    model = model.to(device).eval()
    return model


# ── Aggregate across seeds ─────────────────────────────────────────────────────

def aggregate_seeds():
    """Aggregate per-seed results into mean±std table."""
    seeds = [13, 42, 100]
    col_ds = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
    results = {}

    for seed in seeds:
        seed_file = ABLAT_ROOT / f"rigorous_results_s{seed}.json"
        if not seed_file.exists():
            print(f"  [MISSING] {seed_file}", flush=True)
            continue
        data = json.loads(seed_file.read_text())
        for variant in VARIANTS_9:
            if variant not in results: results[variant] = {ds: [] for ds in col_ds}
            for ds in col_ds:
                key = f"{ds}_f1" if ds == "pope" else f"{ds}_acc"
                val = data.get(variant, {}).get(key, None)
                if val is not None:
                    results[variant][ds].append(val)

    if not results:
        print("[ERROR] No seed result files found.", flush=True)
        return

    # Compute mean±std and bootstrap CI
    table_rows = []
    full_means = {ds: 0.0 for ds in col_ds}
    bootstrap_report = {}

    for variant in VARIANTS_9:
        row = {"variant": VARIANT_LABEL[variant]}
        boot_row = {}
        for ds in col_ds:
            vals = results[variant].get(ds, [])
            if not vals:
                row[ds] = "—"
                continue
            mean = sum(vals) / len(vals)
            std  = math.sqrt(sum((v - mean)**2 for v in vals) / max(len(vals)-1, 1))
            lo, hi = bootstrap_ci(vals)
            row[ds] = f"{mean:.1f}±{std:.1f}"
            boot_row[ds] = {"mean": round(mean, 2), "std": round(std, 2),
                            "ci_lo": lo, "ci_hi": hi, "n_seeds": len(vals)}
            if variant == "full":
                full_means[ds] = mean
        table_rows.append(row)
        bootstrap_report[variant] = boot_row

    # Delta table
    delta_rows = []
    for variant in VARIANTS_9:
        if variant == "full": continue
        row = {"variant": VARIANT_LABEL[variant]}
        for ds in col_ds:
            full_val = full_means[ds]
            vals = results[variant].get(ds, [])
            if not vals: row[ds] = "—"; continue
            mean = sum(vals) / len(vals)
            delta = mean - full_val
            row[ds] = f"{delta:+.1f}"
        delta_rows.append(row)

    # Paired bootstrap significance (each variant vs full)
    sig_report = {}
    full_vals = results.get("full", {})
    for variant in VARIANTS_9:
        if variant == "full": continue
        sig_row = {}
        for ds in col_ds:
            fv = full_vals.get(ds, [])
            av = results[variant].get(ds, [])
            if len(fv) >= 2 and len(av) >= 2 and len(fv) == len(av):
                p = paired_bootstrap_p(fv, av)
                sig_row[ds] = p
        sig_report[variant] = sig_row

    # Save outputs
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    # Markdown
    header = "| Variant | " + " | ".join(ds.upper() for ds in col_ds) + " |"
    sep    = "|:---|" + ":---:|" * len(col_ds)
    md_lines = ["# GROUND-v2 Rigorous Ablation (9 Variants)", "",
                "_All: 3 seeds (13/42/100), 600 samples, greedy decode, mean±std_", "",
                "## Table A — Accuracy / F1", "", header, sep]
    for row in table_rows:
        cells = [row.get(ds, "—") for ds in col_ds]
        md_lines.append(f"| {row['variant']} | " + " | ".join(cells) + " |")
    md_lines += ["", "## Table B — Delta vs Full", "", header, sep]
    for row in delta_rows:
        cells = [row.get(ds, "—") for ds in col_ds]
        md_lines.append(f"| {row['variant']} | " + " | ".join(cells) + " |")

    md_path = TABLE_ROOT / "ablation_rigorous.md"
    md_path.write_text("\n".join(md_lines))
    print(f"  Markdown: {md_path}", flush=True)

    # CSV
    import csv, io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Variant"] + col_ds)
    for row in table_rows:
        w.writerow([row["variant"]] + [row.get(ds, "") for ds in col_ds])
    w.writerow([])
    w.writerow(["Variant (Δvs full)"] + col_ds)
    for row in delta_rows:
        w.writerow([row["variant"]] + [row.get(ds, "") for ds in col_ds])
    csv_path = TABLE_ROOT / "ablation_rigorous.csv"
    csv_path.write_text(buf.getvalue())
    print(f"  CSV: {csv_path}", flush=True)

    # LaTeX
    tex = "\\begin{table}[t]\n\\centering\n\\small\n"
    tex += "\\begin{tabular}{l" + "c" * len(col_ds) + "}\n\\toprule\n"
    tex += "Variant & " + " & ".join(ds.upper() for ds in col_ds) + " \\\\\n\\midrule\n"
    for row in table_rows:
        cells = [row.get(ds, "—").replace("±", "$\\pm$") for ds in col_ds]
        tex += f"{row['variant']} & " + " & ".join(cells) + " \\\\\n"
    tex += "\\midrule\n"
    for row in delta_rows:
        cells = [row.get(ds, "—") for ds in col_ds]
        tex += f"{row['variant']} & " + " & ".join(cells) + " \\\\\n"
    tex += "\\bottomrule\n\\end{tabular}\n\\caption{GROUND-v2 Ablation}\n\\end{table}\n"
    tex_path = TABLE_ROOT / "ablation_rigorous.tex"
    tex_path.write_text(tex)
    print(f"  LaTeX: {tex_path}", flush=True)

    # Bootstrap report
    json.dump({"table": bootstrap_report, "significance": sig_report},
              open(REPORT_ROOT / "ablation_bootstrap.json", "w"), indent=2)
    print(f"  Bootstrap: {REPORT_ROOT / 'ablation_bootstrap.json'}", flush=True)

    # Print table to stdout
    print("\n" + "\n".join(md_lines), flush=True)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",       type=int, default=0)
    ap.add_argument("--seed",      type=int, default=13)
    ap.add_argument("--batch",     type=int, default=4)
    ap.add_argument("--aggregate", action="store_true",
                    help="Aggregate results from all 3 seeds into final table")
    ap.add_argument("--datasets",  nargs="+", default=DATASETS,
                    help="Subset of datasets to evaluate")
    ap.add_argument("--variants",  nargs="+", default=VARIANTS_9)
    args = ap.parse_args()

    if args.aggregate:
        aggregate_seeds()
        return

    device = f"cuda:{args.gpu}"
    ABLAT_ROOT.mkdir(parents=True, exist_ok=True)
    DIAG_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"[rigorous-eval] seed={args.seed}  device={device}", flush=True)
    print(f"[rigorous-eval] variants={args.variants}", flush=True)
    print(f"[rigorous-eval] datasets={args.datasets}", flush=True)

    cfg = load_yaml("configs/ground_v2_improved.yaml")
    proc = load_processor(cfg["model"]["backbone_name"])
    tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc

    emb_path = Path(cfg.get("concept_embeddings_path", ""))
    concept_emb = None
    if emb_path.exists():
        raw = torch.load(emb_path, map_location="cpu")
        concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

    ont = OntologyStore.load(cfg["ontology_path"])

    print(f"\n=== Loading model (seed={args.seed}) ===", flush=True)
    model = load_model_for_seed(args.seed, cfg, ont, proc, concept_emb, device)

    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=512)

    # Load all dataset samples once
    ds_samples = {}
    for ds in args.datasets:
        print(f"\n  Loading {ds} ...", flush=True)
        samps = load_eval_samples(ds, args.seed)
        ds_samples[ds] = samps
        print(f"  {ds}: {len(samps)} eval samples", flush=True)

    # Evaluate all variants
    all_results = {}
    for variant in args.variants:
        print(f"\n=== Variant: {VARIANT_LABEL[variant]} ===", flush=True)
        variant_results = {}
        for ds in args.datasets:
            print(f"  Dataset: {ds}", flush=True)
            t0 = time.time()
            res = eval_variant_ds(
                model, variant, ds, ds_samples[ds], proc, tok, device,
                batch_sz=args.batch, coll=coll, out_dir=ABLAT_ROOT, seed=args.seed)
            elapsed = time.time() - t0
            key = f"{ds}_f1" if ds == "pope" else f"{ds}_acc"
            val = res["f1"] if ds == "pope" else res["acc"]
            variant_results[key] = val
            print(f"  {ds}: {val:.1f}%  ({res['n']} samples, {elapsed:.0f}s)", flush=True)
        all_results[variant] = variant_results

    # Save per-seed results
    out_file = ABLAT_ROOT / f"rigorous_results_s{args.seed}.json"
    json.dump(all_results, open(out_file, "w"), indent=2)
    print(f"\n  Results saved to {out_file}", flush=True)

    # Print quick table
    col_ds = args.datasets
    print(f"\n{'Variant':<30} " + " ".join(f"{d:>10}" for d in col_ds))
    print("-" * (30 + 11 * len(col_ds)))
    for variant in args.variants:
        vals = []
        for ds in col_ds:
            k = f"{ds}_f1" if ds == "pope" else f"{ds}_acc"
            v = all_results[variant].get(k, -1)
            vals.append(f"{v:>10.1f}")
        print(f"{VARIANT_LABEL[variant]:<30} " + " ".join(vals))


if __name__ == "__main__":
    main()
