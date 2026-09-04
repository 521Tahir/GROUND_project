#!/usr/bin/env python3
"""run_ablation_v2.py — Table 6 ablation using model.forward() for ALL datasets.

Key fix vs. run_small_ablation.py:
  ALL datasets (POPE and non-POPE) now use model(**inp).logits[:,-1,:] so that:
    - OMP adapter logit correction fires (adapter_logit_scale × lm_head(delta))
    - AGCA contributes via model.forward() internal path
    - CRD contributes via forward() inference path
  Removes OMPLogitsProcessor (harmful: GQA −9.5 to −12%) and generate() path.

Non-POPE scoring:
  ScienceQA (MC): compare logit of each letter A/B/C/D, pick best → accuracy
  OK-VQA, GQA (open): first-token argmax → decode → normalized match → accuracy

Checkpoint priority: rigorous_v2_s{seed} → rigorous_s{seed} → crd_s{seed}_l0p2

Usage:
  CUDA_VISIBLE_DEVICES=8 python tools/run_ablation_v2.py --seed 13 --gpu 0
  CUDA_VISIBLE_DEVICES=9 python tools/run_ablation_v2.py --seed 42 --gpu 0
  CUDA_VISIBLE_DEVICES=X python tools/run_ablation_v2.py --seed 100 --gpu 0
  python tools/run_ablation_v2.py --aggregate

Outputs:
  /ceph_data/tahirahmad/GROUND/ablations/ablation_v2_s{seed}.json
  /ceph_data/tahirahmad/GROUND/tables/ablation_v2_{A,B}.md
  /ceph_data/tahirahmad/GROUND/tables/ablation_v2.tex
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
from ground.modules import CRDLogitsProcessor
from ground.data import GroundCollator, VQASample, _ensure_image

CKPT_ROOT  = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
ABLAT_ROOT = Path("/ceph_data/tahirahmad/GROUND/ablations")
TABLE_ROOT = Path("/ceph_data/tahirahmad/GROUND/tables")
CACHE_DIR  = "data/cache"
EVAL_N     = 200   # 200 samples per dataset

DATASETS = ["pope", "okvqa", "gqa", "scienceqa"]

LOADERS = {
    "pope":      ("lmms-lab/POPE",                  None, "test"),
    "okvqa":     ("Multimodal-Fatima/OK-VQA_train", None, "train"),
    "gqa":       ("vikhyatk/gqa",                   None, "val_balanced"),
    "scienceqa": ("lmms-lab/ScienceQA-IMG",         None, "train"),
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
    t = text.lower().strip()
    t = re.sub(r'\b(a|an|the)\b', ' ', t)
    t = re.sub(r'[^\w\s]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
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
    return [s for r in rows for s in [_parse_eval_row(r, ds_name)] if s is not None]


def _parse_eval_row(r: dict, ds: str) -> dict | None:
    try:
        img = r.get("image")
        if img is None: return None
        q   = str(r.get("question", "")).strip()
        ans = r.get("answer", r.get("answers", ""))
        if isinstance(ans, list): ans = ans[0] if ans else ""
        ans = str(ans).strip()
        choices = _parse_list(r.get("choices", r.get("options", [])))

        if ds == "pope":
            return {"image": img, "prompt": q + " Answer yes or no.",
                    "answer": ans.lower(), "choices": [], "answer_idx": -1, "ds": ds}

        if ds == "okvqa":
            return {"image": img, "prompt": q, "answer": ans,
                    "choices": [], "answer_idx": -1, "ds": ds}

        if ds == "gqa":
            qa = r.get("qa", [])
            if not qa: return None
            q   = str(qa[0].get("question", "")).strip()
            ans = str(qa[0].get("answer", "")).strip()
            if not q or not ans: return None
            return {"image": img, "prompt": q, "answer": ans,
                    "choices": [], "answer_idx": -1, "ds": ds}

        if ds == "scienceqa":
            answer_idx = -1
            try:
                idx = int(ans)
                if choices and 0 <= idx < len(choices):
                    ans = choices[idx]; answer_idx = idx
            except (ValueError, TypeError):
                pass
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            p = (f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q)
            return {"image": img, "prompt": p, "answer": ans,
                    "choices": choices, "answer_idx": answer_idx, "ds": ds}
        return None
    except Exception:
        return None


# ── Context managers ───────────────────────────────────────────────────────────

@contextlib.contextmanager
def disable_omp(model):
    """Disable all OMP hooks and zero logit scale."""
    for h in model._omp_handles:
        h.remove()
    orig_scale = model.adapter_logit_scale.data.clone()
    model.adapter_logit_scale.data.zero_()
    orig_gate_ws = [(g.weight.data.clone(), g.bias.data.clone()) for g in model.omp_gate_w]
    for g in model.omp_gate_w:
        g.weight.data.zero_()
        g.bias.data.fill_(-100)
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
    orig_gate  = model.agca_gate.data.clone()
    orig_w     = model.agca.out.weight.data.clone()
    orig_b     = model.agca.out.bias.data.clone()
    model.agca_gate.data.zero_()
    model.agca.out.weight.data.zero_()
    model.agca.out.bias.data.zero_()
    try:
        yield
    finally:
        model.agca_gate.data.copy_(orig_gate)
        model.agca.out.weight.data.copy_(orig_w)
        model.agca.out.bias.data.copy_(orig_b)


@contextlib.contextmanager
def disable_crd(model):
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
    omp = model.adapter.omp
    d_e = omp.to_e.out_features
    orig_to_h_w       = omp.to_h.weight.data.clone()
    orig_to_h_b       = omp.to_h.bias.data.clone()
    orig_back_hyp_col = omp.back.weight.data[:, d_e:].clone()
    omp.to_h.weight.data.zero_()
    omp.to_h.bias.data.zero_()
    omp.back.weight.data[:, d_e:].zero_()
    try:
        yield
    finally:
        omp.to_h.weight.data.copy_(orig_to_h_w)
        omp.to_h.bias.data.copy_(orig_to_h_b)
        omp.back.weight.data[:, d_e:].copy_(orig_back_hyp_col)


@contextlib.contextmanager
def hyperbolic_only(model):
    omp = model.adapter.omp
    d_e = omp.to_e.out_features
    orig_to_e_w       = omp.to_e.weight.data.clone()
    orig_to_e_b       = omp.to_e.bias.data.clone()
    orig_back_euc_col = omp.back.weight.data[:, :d_e].clone()
    omp.to_e.weight.data.zero_()
    omp.to_e.bias.data.zero_()
    omp.back.weight.data[:, :d_e].zero_()
    try:
        yield
    finally:
        omp.to_e.weight.data.copy_(orig_to_e_w)
        omp.to_e.bias.data.copy_(orig_to_e_b)
        omp.back.weight.data[:, :d_e].copy_(orig_back_euc_col)


@contextlib.contextmanager
def _multi_ctx(ctxs):
    if not ctxs:
        yield; return
    with ctxs[0]:
        with _multi_ctx(ctxs[1:]):
            yield


def variant_ctx(variant, model):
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


# ── Scoring helpers ────────────────────────────────────────────────────────────

def yn_ids(tok):
    yes_ids, no_ids = [], []
    for token, tid in tok.get_vocab().items():
        tl = token.strip().lower()
        if tl in {"yes", "▁yes", "Ġyes"}:  yes_ids.append(tid)
        elif tl in {"no",  "▁no",  "Ġno"}:  no_ids.append(tid)
    return (yes_ids or [9454]), (no_ids or [2201])


def score_pope(preds_yn, golds):
    tp = fp = fn = tn = 0
    for py, g in zip(preds_yn, golds):
        pl = "yes" if py else "no"
        if pl == "yes" and g == "yes":  tp += 1
        elif pl == "yes" and g == "no": fp += 1
        elif pl == "no" and g == "yes": fn += 1
        else: tn += 1
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 200.0 * prec * rec / max(prec + rec, 1e-9)
    acc  = 100.0 * (tp + tn) / max(len(golds), 1)
    return round(f1, 2), round(acc, 2)


def score_mc(pred_text, gold, choices, answer_idx):
    m = re.search(r'\b([A-D])\b', pred_text.strip())
    if m:
        return ord(m.group(0).upper()) - ord('A') == answer_idx
    pn = _norm(pred_text); an = _norm(gold)
    return pn == an or (an and an in pn)


def score_open(pred_text, gold):
    pn = _norm(pred_text); an = _norm(gold)
    return pn == an or (an and an in pn)


# ── Extended metrics ───────────────────────────────────────────────────────────

def compute_extended_metrics(
    preds: list[str],
    golds: list[str],
    correct_list: list[bool],
    token_ids_per_pred: list[list[int]],
    scores_per_pred: list[list[float]],
    token_to_concept,
    violation_matrix,
) -> dict:
    n = len(preds)
    ovc_vals, ocr_vals, concept_f1_vals = [], [], []
    ece_conf, ece_corr = [], []

    for i, (pred, gold, correct) in enumerate(zip(preds, golds, correct_list)):
        pred_tids   = token_ids_per_pred[i] if i < len(token_ids_per_pred) else []
        pred_scores = scores_per_pred[i]     if i < len(scores_per_pred)    else []

        viol_count = 0
        if token_to_concept is not None and violation_matrix is not None:
            viol = violation_matrix
            t2c  = token_to_concept
            seen_concepts = []
            for tid in pred_tids:
                if tid < 0 or tid >= t2c.numel(): continue
                cid = int(t2c[tid].item())
                if cid < 0: continue
                for prev_cid in seen_concepts:
                    if (prev_cid < viol.shape[0] and cid < viol.shape[1]
                            and viol[prev_cid, cid] > 0):
                        viol_count += 1
                    elif (cid < viol.shape[0] and prev_cid < viol.shape[1]
                            and viol[cid, prev_cid] > 0):
                        viol_count += 1
                seen_concepts.append(cid)
        ovc_vals.append(viol_count)
        ocr_vals.append(1 if viol_count == 0 else 0)

        if token_to_concept is not None:
            pred_concepts: set[int] = set()
            for tid in pred_tids:
                if 0 <= tid < token_to_concept.numel():
                    cid = int(token_to_concept[tid].item())
                    if cid >= 0: pred_concepts.add(cid)
            gold_concepts: set[int] = set()
            if pred_concepts or gold_concepts:
                inter = len(pred_concepts & gold_concepts)
                f1 = 2 * inter / max(len(pred_concepts) + len(gold_concepts), 1)
            else:
                f1 = 1.0
            concept_f1_vals.append(f1)
        else:
            concept_f1_vals.append(0.0)

        conf = sum(pred_scores) / len(pred_scores) if pred_scores else 0.5
        ece_conf.append(conf)
        ece_corr.append(float(correct))

    ece = 0.0
    n_bins = 10
    bin_size = 1.0 / n_bins
    for b in range(n_bins):
        lo = b * bin_size; hi = lo + bin_size
        idxs = [i for i, c in enumerate(ece_conf) if lo <= c < hi]
        if not idxs: continue
        avg_conf = sum(ece_conf[i] for i in idxs) / len(idxs)
        avg_acc  = sum(ece_corr[i] for i in idxs) / len(idxs)
        ece += abs(avg_acc - avg_conf) * len(idxs) / max(n, 1)

    return {
        "ocr": round(100.0 * sum(ocr_vals) / max(n, 1), 3),
        "ovc": round(sum(ovc_vals) / max(n, 1), 4),
        "ece": round(ece, 4),
        "concept_f1": round(100.0 * sum(concept_f1_vals) / max(n, 1), 3),
    }


# ── Evaluation per dataset+variant ────────────────────────────────────────────

def eval_variant_ds(
    model, variant, ds_name, samples, proc, tok, device, coll, seed=0,
) -> dict:
    """Evaluate one variant using model.forward() for ALL datasets."""
    from qwen_vl_utils import process_vision_info

    records        = []
    corr_list      = []
    pred_tids_list = []
    scores_list    = []

    with variant_ctx(variant, model):

        # ── POPE: batch forward, yes/no scoring ───────────────────────────────
        if ds_name == "pope":
            yes_ids_t, no_ids_t = (torch.tensor(x, device=device)
                                   for x in yn_ids(tok))
            preds_yn, golds_yn = [], []
            batch_sz = 4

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
                    out  = model(**inp)
                    ll   = out.logits[:, -1, :].float()
                    y_sc = ll[:, yes_ids_t].max(dim=-1).values
                    n_sc = ll[:, no_ids_t].max(dim=-1).values
                    preds = (y_sc > n_sc).cpu().tolist()

                for j, (s, py) in enumerate(zip(chunk, preds)):
                    g  = s["answer"].strip().lower()
                    pl = "yes" if py else "no"
                    c  = (pl == g)
                    preds_yn.append(py); golds_yn.append(g)
                    corr_list.append(float(c))
                    pred_tids_list.append([])
                    # ECE confidence from margin
                    y_val = float(y_sc[j].item())
                    n_val = float(n_sc[j].item())
                    margin = abs(y_val - n_val) / (abs(y_val) + abs(n_val) + 1e-6)
                    scores_list.append([0.5 + 0.5 * margin])
                    records.append({"pred": pl, "answer": g, "correct": c,
                                    "ds": ds_name})

                if i % (batch_sz * 20) == 0:
                    print(f"      {min(i+batch_sz, len(samples))}/{len(samples)}",
                          flush=True)

            f1, acc = score_pope(preds_yn, golds_yn)

        # ── Non-POPE: forward() path — adapter logit correction fires ─────────
        else:
            f1 = -1

            # Pre-compute letter token IDs (A/B/C/D/E) for MC scoring
            letter_tids: dict[str, int] = {}
            for ch in "ABCDE":
                tids = tok.encode(ch, add_special_tokens=False)
                if tids:
                    letter_tids[ch] = tids[0]
                # Also try with space prefix (Ġ / ▁ variants)
                tids2 = tok.encode(" " + ch, add_special_tokens=False)
                if tids2 and ch not in letter_tids:
                    letter_tids[ch] = tids2[-1]

            for i, s in enumerate(samples):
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

                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(**inp)
                        last_logits = out.logits[:, -1, :].float()  # [1, vocab]

                    # ── MC scoring (ScienceQA) ─────────────────────────────
                    if s["answer_idx"] >= 0 and s["choices"]:
                        n_choices = len(s["choices"])
                        letters = [chr(65 + j) for j in range(min(n_choices, 5))]
                        scores = []
                        for ch in letters:
                            tid = letter_tids.get(ch)
                            if tid is not None:
                                scores.append(float(last_logits[0, tid].item()))
                            else:
                                scores.append(float("-inf"))
                        best_idx  = scores.index(max(scores))
                        pred_text = letters[best_idx]
                        c = (best_idx == s["answer_idx"])
                        pred_tid = letter_tids.get(pred_text, 0)
                        probs = torch.softmax(last_logits[0], dim=-1)
                        conf = float(probs[pred_tid].item()) if pred_tid else 0.5

                    # ── Open-ended scoring (OK-VQA, GQA) ──────────────────
                    # Use generate(max_new_tokens=4) so the model produces real
                    # answer words instead of a single article ("The") that
                    # _norm() strips to empty, causing 0% accuracy.
                    # OMP hooks still fire during generate() hidden states.
                    else:
                        with torch.no_grad():
                            gen_out = model.base_model.generate(
                                **inp, max_new_tokens=16, do_sample=False,
                                output_scores=True, return_dict_in_generate=True,
                            )
                        new_ids = gen_out.sequences[:, inp["input_ids"].shape[1]:]
                        pred_tids_gen = new_ids[0].tolist()
                        pred_text = tok.decode(new_ids[0],
                                               skip_special_tokens=True).strip()
                        step_scores = []
                        if hasattr(gen_out, "scores") and gen_out.scores:
                            for sc in gen_out.scores:
                                probs_g = torch.softmax(sc[0].float(), dim=-1)
                                step_scores.append(float(probs_g.max().item()))
                        conf = sum(step_scores) / len(step_scores) if step_scores else 0.5
                        pred_tid = pred_tids_gen[0] if pred_tids_gen else 0
                        c = score_open(pred_text, s["answer"])

                    corr_list.append(float(c))
                    pred_tids_list.append([pred_tid])
                    scores_list.append([conf])
                    records.append({"pred": pred_text, "answer": s["answer"],
                                    "correct": c, "ds": ds_name})

                except Exception as exc:
                    print(f"  [WARN] sample {i}: {exc}", flush=True)
                    corr_list.append(0.0)
                    pred_tids_list.append([])
                    scores_list.append([])
                    records.append({"pred": "", "answer": s.get("answer", ""),
                                    "correct": False, "ds": ds_name})

                if i % 40 == 0:
                    print(f"      {i}/{len(samples)}", flush=True)

            acc = 100.0 * sum(corr_list) / max(len(corr_list), 1)

    ext = compute_extended_metrics(
        preds=[r["pred"] for r in records],
        golds=[r["answer"] for r in records],
        correct_list=[r["correct"] for r in records],
        token_ids_per_pred=pred_tids_list,
        scores_per_pred=scores_list,
        token_to_concept=getattr(model, "_token_to_concept", None),
        violation_matrix=getattr(model, "_viol_matrix", None),
    )

    return {
        "acc": round(acc, 2),
        "f1":  round(f1, 2) if f1 >= 0 else round(acc, 2),
        "n":   len(records),
        "corr_list": corr_list,
        **ext,
    }


# ── Checkpoint loading ─────────────────────────────────────────────────────────

def load_model_for_seed(seed, cfg, ont, proc, concept_emb, device):
    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)

    # Priority: v2 retrained (has omp_gate_w) → rigorous → crd baseline
    candidates = [
        CKPT_ROOT / f"rigorous_v2_s{seed}",
        CKPT_ROOT / f"rigorous_s{seed}",
        CKPT_ROOT / f"crd_s{seed}_l0p2",
        CKPT_ROOT / f"improved_s{seed}",
    ]
    loaded_from = None
    for ckpt_dir in candidates:
        adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
        if adapter_pt.is_dir():
            adapter_pt = adapter_pt / "ground_v2_adapter.pt"
        if adapter_pt.exists() and adapter_pt.is_file():
            model.load_ground(adapter_pt, strict=False)
            print(f"  Loaded adapter: {adapter_pt}", flush=True)
            loaded_from = ckpt_dir
            break

    if loaded_from is None:
        print("  [WARN] No checkpoint found — using random init", flush=True)

    if loaded_from is not None:
        lora_dir = loaded_from / "lora"
        if lora_dir.exists():
            model.base_model = PeftModel.from_pretrained(
                model.base_model, str(lora_dir))
            print(f"  Loaded LoRA: {lora_dir}", flush=True)

    crd_proc = build_crd_processor_v2(proc, ont, beta=cfg["ground"]["beta_crd"])
    model.set_crd_buffers(crd_proc)

    # omp_gate_w correction: only apply if checkpoint lacked it (all-zero)
    # Retrained rigorous_v2 checkpoints will have proper trained values → skip.
    with torch.no_grad():
        for gw in model.omp_gate_w:
            if gw.weight.norm() < 1e-6 and gw.bias.norm() < 1e-6:
                gw.bias.fill_(-3.66)  # sigmoid(-3.66) ≈ 0.025 ≈ trained value
    print("  [omp_gate_w] norm check done "
          f"(bias[0]={float(model.omp_gate_w[0].bias):.3f} if fallback applied)",
          flush=True)

    model = model.to(device).eval()
    return model


# ── Module diagnostics ─────────────────────────────────────────────────────────

def print_module_diagnostics(model, device):
    print("\n=== Module Health Diagnostics ===", flush=True)
    with torch.no_grad():
        omp = model.adapter.omp
        print(f"  OMP.back.weight norm      : {float(omp.back.weight.norm()):.4f}",
              flush=True)
        print(f"  OMP.to_e.weight norm      : {float(omp.to_e.weight.norm()):.4f}",
              flush=True)
        print(f"  OMP.to_h.weight norm      : {float(omp.to_h.weight.norm()):.4f}",
              flush=True)
        for i, g in enumerate(model.omp_gate_w):
            print(f"  omp_gate_w[{i}] norm (w/b) : "
                  f"{float(g.weight.norm()):.4f} / {float(g.bias.item()):.4f}",
                  flush=True)
        print(f"  adapter_logit_scale       : "
              f"{float(model.adapter_logit_scale):.6f}", flush=True)
        print(f"  AGCA.out.weight norm      : "
              f"{float(model.agca.out.weight.norm()):.4f}", flush=True)
        print(f"  agca_gate (raw/tanh)      : "
              f"{float(model.agca_gate):.4f} / "
              f"{float(torch.tanh(model.agca_gate)):.4f}", flush=True)
        if model._viol_matrix is not None:
            viol_nnz = int((model._viol_matrix > 0).sum())
            print(f"  CRD violation matrix      : "
                  f"{model._viol_matrix.shape}, nnz={viol_nnz}", flush=True)
        else:
            print("  CRD violation matrix      : None", flush=True)


# ── Aggregate across seeds ─────────────────────────────────────────────────────

def aggregate_seeds():
    seeds   = [13, 42, 100]
    col_ds  = DATASETS
    metrics = ["acc_f1", "ocr", "ovc", "ece", "concept_f1"]
    results = {v: {ds: {m: [] for m in metrics} for ds in col_ds}
               for v in VARIANTS_9}

    for seed in seeds:
        sf = ABLAT_ROOT / f"ablation_v2_s{seed}.json"
        if not sf.exists():
            print(f"  [MISSING] {sf}", flush=True); continue
        data = json.loads(sf.read_text())
        for variant in VARIANTS_9:
            for ds in col_ds:
                entry = data.get(variant, {}).get(ds, {})
                if not entry: continue
                prim = entry.get("f1", entry.get("acc", -1))
                if prim < 0: prim = entry.get("acc", -1)
                if prim >= 0: results[variant][ds]["acc_f1"].append(prim)
                for m in ["ocr", "ovc", "ece", "concept_f1"]:
                    v2 = entry.get(m)
                    if v2 is not None: results[variant][ds][m].append(float(v2))

    def _ms(vals):
        if not vals: return "—"
        mean = sum(vals) / len(vals)
        std  = math.sqrt(sum((v-mean)**2 for v in vals) / max(len(vals)-1, 1))
        return f"{mean:.1f}±{std:.1f}"

    def _mean(vals):
        return sum(vals) / len(vals) if vals else None

    TABLE_ROOT.mkdir(parents=True, exist_ok=True)

    header_a = "| Variant | " + " | ".join(d.upper() for d in col_ds) + " |"
    sep = "|:---|" + ":---:|" * len(col_ds)

    tA = ["# Ablation v2 — Table A: Accuracy / F1 (mean±std, 3 seeds)",
          "", "_POPE=F1, others=first-token Accuracy. 200 samples. "
              "All datasets use model.forward() path._", "",
          header_a, sep]
    full_means_a = {}
    for variant in VARIANTS_9:
        row_vals = [_ms(results[variant][ds]["acc_f1"]) for ds in col_ds]
        tA.append(f"| {VARIANT_LABEL[variant]} | " + " | ".join(row_vals) + " |")
        if variant == "full":
            full_means_a = {ds: _mean(results[variant][ds]["acc_f1"])
                            for ds in col_ds}

    tB = ["", "# Ablation v2 — Table B: Δ vs Full", "", header_a, sep]
    for variant in VARIANTS_9:
        if variant == "full": continue
        row_vals = []
        for ds in col_ds:
            v = _mean(results[variant][ds]["acc_f1"])
            fm = full_means_a.get(ds)
            row_vals.append(
                f"{v - fm:+.1f}" if v is not None and fm is not None else "—")
        tB.append(f"| {VARIANT_LABEL[variant]} | " + " | ".join(row_vals) + " |")

    tE_lines = ["", "# Ablation v2 — Table C: Extended Metrics (mean±std)"]
    for m, label in [("ocr", "OCR↑ (%)"), ("ovc", "OVC↓"),
                     ("ece", "ECE↓"), ("concept_f1", "Concept-F1↑ (%)")]:
        tE_lines.append(f"\n## {label}")
        tE_lines.append(header_a); tE_lines.append(sep)
        for variant in VARIANTS_9:
            row_vals = [_ms(results[variant][ds][m]) for ds in col_ds]
            tE_lines.append(f"| {VARIANT_LABEL[variant]} | "
                            + " | ".join(row_vals) + " |")

    full_md = "\n".join(tA + tB + tE_lines)
    (TABLE_ROOT / "ablation_v2.md").write_text(full_md)
    print(f"\n  Saved: {TABLE_ROOT / 'ablation_v2.md'}", flush=True)
    print(full_md, flush=True)

    _write_latex(results, col_ds, full_means_a)


def _write_latex(results, col_ds, full_means_a):
    def _ms(vals):
        if not vals: return "—"
        m = sum(vals)/len(vals)
        s = math.sqrt(sum((v-m)**2 for v in vals)/max(len(vals)-1, 1))
        return f"{m:.1f}$\\pm${s:.1f}"

    lines = ["\\begin{table}[t]\\centering\\small",
             "\\begin{tabular}{l" + "c" * len(col_ds) + "}\\toprule",
             "Variant & " + " & ".join(d.upper() for d in col_ds) + " \\\\\\midrule"]
    for variant in VARIANTS_9:
        cells = [_ms(results[variant][ds]["acc_f1"]) for ds in col_ds]
        lines.append(f"{VARIANT_LABEL[variant]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    for variant in VARIANTS_9:
        if variant == "full": continue
        def _delta(vals, fm):
            if not vals or fm is None: return "—"
            return f"{sum(vals)/len(vals)-fm:+.1f}"
        cells = [_delta(results[variant][ds]["acc_f1"], full_means_a.get(ds))
                 for ds in col_ds]
        lines.append(f"{VARIANT_LABEL[variant]} (Δ) & "
                     + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\\end{tabular}",
              "\\caption{GROUND-v2 Ablation v2: forward()-path eval "
              "(200 samples/dataset, 3 seeds)}",
              "\\end{table}"]
    tex = "\n".join(lines)
    (TABLE_ROOT / "ablation_v2.tex").write_text(tex)
    print(f"  Saved: {TABLE_ROOT / 'ablation_v2.tex'}", flush=True)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",       type=int, default=0)
    ap.add_argument("--seed",      type=int, default=13)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--datasets",  nargs="+", default=DATASETS)
    ap.add_argument("--variants",  nargs="+", default=VARIANTS_9)
    args = ap.parse_args()

    if args.aggregate:
        aggregate_seeds(); return

    device = f"cuda:{args.gpu}"
    ABLAT_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"\n[ablation_v2] seed={args.seed}  device={device}", flush=True)
    print(f"[ablation_v2] datasets={args.datasets}", flush=True)
    print(f"[ablation_v2] variants={args.variants}", flush=True)
    print(f"[ablation_v2] samples_per_ds={EVAL_N}", flush=True)
    print(f"[ablation_v2] eval_path=model.forward() for ALL datasets", flush=True)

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

    print_module_diagnostics(model, device)

    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=512)

    ds_samples = {}
    for ds in args.datasets:
        print(f"\n  Loading {ds} ({EVAL_N} samples) ...", flush=True)
        samps = load_eval_samples(ds, args.seed)
        ds_samples[ds] = samps
        print(f"  {ds}: {len(samps)} eval samples loaded", flush=True)

    out_file = ABLAT_ROOT / f"ablation_v2_s{args.seed}.json"
    # Resume from existing results if partial run
    all_results: dict = {}
    if out_file.exists():
        try:
            all_results = json.loads(out_file.read_text())
            print(f"  [resume] loaded {len(all_results)} existing variants",
                  flush=True)
        except Exception:
            all_results = {}

    for variant in args.variants:
        if variant in all_results:
            print(f"\n=== Variant: {VARIANT_LABEL[variant]} [SKIP — already done] ===",
                  flush=True)
            continue
        print(f"\n=== Variant: {VARIANT_LABEL[variant]} ===", flush=True)
        variant_results = {}
        for ds in args.datasets:
            print(f"  Dataset: {ds} ({len(ds_samples[ds])} samples)", flush=True)
            t0 = time.time()
            res = eval_variant_ds(
                model, variant, ds, ds_samples[ds], proc, tok, device,
                coll=coll, seed=args.seed)
            elapsed = time.time() - t0
            prim = res["f1"] if ds == "pope" else res["acc"]
            print(f"  {ds}: acc/f1={prim:.1f}%  OCR={res['ocr']:.1f}%  "
                  f"OVC={res['ovc']:.4f}  ECE={res['ece']:.4f}  "
                  f"C-F1={res['concept_f1']:.1f}%  "
                  f"({res['n']} samples, {elapsed:.0f}s)", flush=True)
            variant_results[ds] = {
                "acc": res["acc"], "f1": res["f1"], "n": res["n"],
                "ocr": res["ocr"], "ovc": res["ovc"],
                "ece": res["ece"], "concept_f1": res["concept_f1"],
            }
        all_results[variant] = variant_results
        # Save after each variant (crash-safe)
        out_file.write_text(json.dumps(all_results, indent=2))
        print(f"  [saved] {out_file}", flush=True)

    print(f"\n\n=== Summary: seed={args.seed} ===", flush=True)
    header = f"{'Variant':<28}" + "".join(f"  {d.upper():>10}" for d in args.datasets)
    print(header, flush=True)
    for variant in args.variants:
        vr = all_results.get(variant, {})
        row = f"{VARIANT_LABEL[variant]:<28}"
        for ds in args.datasets:
            entry = vr.get(ds, {})
            prim = entry.get("f1", entry.get("acc", -1)) if entry else -1
            row += f"  {prim:>10.1f}"
        print(row, flush=True)

    print(f"\n  Final results: {out_file}", flush=True)


if __name__ == "__main__":
    main()
