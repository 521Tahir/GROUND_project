#!/usr/bin/env python3
"""build_ablation_multidataset.py

Ablation of GROUND-v2 components (OMP, AGCA, CRD, LoRA) across all 7
Table-2 datasets.  Loads the model ONCE per seed and runs all 6 variants
x 7 datasets in sequence, then writes a per-seed JSON.

Checkpoints used: improved_s{seed}  (same as Table 2).

Architecture note
-----------------
  POPE F1  — measured via logit comparison (GROUND-v2 forward); captures
             OMP logit delta + AGCA + LoRA.
  Other ds — measured via model.base_model.generate(); captures LoRA + CRD.
             AGCA and OMP logit delta live only in GROUND-v2 forward(),
             so they do not affect autoregressive generation accuracy.

This is the honest split: each component is tested on the path it actually
influences.

Usage (one GPU per seed):
  CUDA_VISIBLE_DEVICES=5 python tools/build_ablation_multidataset.py --seed 13
  CUDA_VISIBLE_DEVICES=6 python tools/build_ablation_multidataset.py --seed 42
  CUDA_VISIBLE_DEVICES=7 python tools/build_ablation_multidataset.py --seed 100

Aggregate after all three seeds finish:
  python tools/build_ablation_multidataset.py --aggregate-only
"""
from __future__ import annotations
import argparse, ast, contextlib, json, math, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-abl-md")
except ImportError:
    pass

try:
    import peft.utils.save_and_load as _psl
    _psl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

import torch
import torch.nn.functional as F
import numpy as np
from peft import PeftModel
from transformers import LogitsProcessorList

from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model, build_crd_processor_v2
from ground.data import GroundCollator, VQASample, _ensure_image
from ground.modules import CRDLogitsProcessor

CKPT_ROOT = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
OUTDIR    = Path("outputs/ablation_multidataset")
CACHE_DIR = "data/cache"

VARIANTS = ["full", "no_omp", "no_agca", "no_crd", "no_lora", "backbone"]
VARIANT_LABELS = {
    "full":     "Full GROUND-v2-Impr. (OMP+AGCA+CRD+LoRA)",
    "no_omp":   "w/o OMP (no hidden grounding)",
    "no_agca":  "w/o AGCA (vanilla cross-modal attn.)",
    "no_crd":   "w/o CRD (no decode constraint)",
    "no_lora":  "w/o LoRA (adapter disabled)",
    "backbone": "Backbone only (Qwen2.5-VL-7B)",
}

DATASETS = ["pope", "aokvqa", "okvqa", "gqa", "scienceqa", "mmmu", "muslr"]
DS_LABELS = {
    "pope":      "POPE",
    "aokvqa":    "A-OKVQA",
    "okvqa":     "OK-VQA",
    "gqa":       "GQA",
    "scienceqa": "ScienceQA",
    "mmmu":      "MMMU",
    "muslr":     "MuSLR",
}

MAX_NEW_TOKENS = 32


# ── context managers ─────────────────────────────────────────────────────────

@contextlib.contextmanager
def disable_omp(model):
    for h in model._omp_handles:
        h.remove()
    orig_scale = model.adapter_logit_scale.data.clone()
    model.adapter_logit_scale.data.zero_()
    try:
        yield
    finally:
        model.adapter_logit_scale.data.copy_(orig_scale)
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
    try:
        yield
    finally:
        model.agca_gate.data.copy_(orig)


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
def zero_omp_max_frac(model):
    orig = model._omp_max_frac
    model._omp_max_frac = 0.0
    try:
        yield
    finally:
        model._omp_max_frac = orig


@contextlib.contextmanager
def zero_ont_inject(model):
    """Disable ontology injection during autoregressive generation by temporarily
    nulling _concept_embs. This bypasses the entire injection block in _make_omp_hook,
    including the ont_inject_ln LayerNorm that would otherwise be applied even when
    ont_inject_alpha=0, distorting hidden-state statistics at each decoder step.
    Zeroing ont_inject_alpha alone is insufficient because LayerNorm(hs + 0) ≠ hs."""
    orig = getattr(model, '_concept_embs', None)
    if orig is not None:
        model._concept_embs = None
        try:
            yield
        finally:
            model._concept_embs = orig
    else:
        yield


def variant_contexts(variant, model):
    ctx_omp  = disable_omp(model)  if variant in {"no_omp", "backbone"}              else contextlib.nullcontext()
    ctx_agca = disable_agca(model) if variant in {"no_agca", "backbone"}             else contextlib.nullcontext()
    ctx_lora = disable_lora(model) if variant in {"no_lora", "backbone"}             else contextlib.nullcontext()
    return ctx_omp, ctx_agca, ctx_lora


# ── dataset loading ──────────────────────────────────────────────────────────

def _parse_list(raw):
    if isinstance(raw, list): return raw
    if not isinstance(raw, str): return []
    try: return json.loads(raw)
    except Exception: pass
    try: return ast.literal_eval(raw)
    except Exception: return []


def load_dataset_samples(name: str, seed: int, max_n: int) -> list:
    import random
    import datasets as hf

    LOADERS = {
        "pope":      ("lmms-lab/POPE",                  None, "test"),
        "aokvqa":    ("HuggingFaceM4/A-OKVQA",          None, "validation"),
        "okvqa":     ("Multimodal-Fatima/OK-VQA_train", None, "train"),
        "gqa":       ("vikhyatk/gqa",                   None, "val_balanced"),
        "scienceqa": ("lmms-lab/ScienceQA-IMG",         None, "train"),
        "mmmu":      ("lmms-lab/MMMU",                  None, "validation"),
        "muslr":     ("Aiden0526/MuSLR",                None, "train"),
    }
    hf_id, cfg, split = LOADERS[name]
    kw = {"split": split, "cache_dir": CACHE_DIR}
    if cfg: kw["name"] = cfg
    try:
        ds = hf.load_dataset(hf_id, **kw)
        rng = random.Random(seed)
        idxs = list(range(len(ds))); rng.shuffle(idxs)
        idxs = sorted(idxs[:max_n])
        rows = list(ds.select(idxs))
    except Exception as e:
        print(f"  [WARN] {name}: {e}")
        return []

    samples = []
    for r in rows:
        s = _parse_row(r, name)
        if s is not None:
            samples.append(s)
    return samples


def _parse_row(r: dict, ds: str):
    try:
        if ds == "mmmu":
            img = None
            for k in ["image_1","image_2","image_3","image_4","image_5","image"]:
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
            return dict(image=img, question=q, answer=ans, prompt=q, choices=[], answer_idx=-1)

        q   = str(r.get("question", "")).strip()
        ans = r.get("answer", r.get("answers", ""))
        if isinstance(ans, list): ans = ans[0] if ans else ""
        ans = str(ans).strip()

        if ds == "mmmu":
            choices = _parse_list(r.get("options", r.get("choices", [])))
        else:
            choices = _parse_list(r.get("choices", []))

        answer_idx = -1

        if ds == "aokvqa":
            idx = r.get("correct_choice_idx", 0)
            answer_idx = int(idx) if isinstance(idx, int) else 0
            ans = choices[answer_idx] if choices and answer_idx < len(choices) else ans
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)."

        elif ds == "scienceqa":
            try:
                idx = int(ans)
                if choices and 0 <= idx < len(choices):
                    answer_idx = idx
                    ans = str(choices[idx])
            except (ValueError, TypeError): pass
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q

        elif ds == "mmmu":
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDEFG":
                idx = ord(ans.upper()) - ord('A')
                if choices and 0 <= idx < len(choices):
                    answer_idx = idx
                    ans = str(choices[idx])
            cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
            prompt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)." if choices else q

        elif ds == "muslr":
            if isinstance(ans, str) and len(ans) == 1 and ans.upper() in "ABCDE":
                idx = ord(ans.upper()) - ord('A')
                if choices and 0 <= idx < len(choices):
                    answer_idx = idx
                    ans = str(choices[idx])
            ctx = str(r.get("context", r.get("full_context", ""))).strip()
            if choices:
                cstr = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
                qtxt = f"{q}\n{cstr}\nAnswer with one letter (A/B/C/D)."
            else:
                qtxt = q + " Answer True or False."
            prompt = (ctx + "\n" + qtxt if ctx else qtxt)

        elif ds == "pope":
            prompt = q + " Answer yes or no."

        else:  # okvqa
            prompt = q

        return dict(image=img, question=q, answer=ans, prompt=prompt,
                    choices=choices, answer_idx=answer_idx)
    except Exception:
        return None


# ── accuracy helpers ──────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    return re.sub(r"[^\w\s]", " ", text.lower()).strip()


def is_correct_mc(pred_text: str, gold_text: str, choices: list, answer_idx: int) -> bool:
    """For multiple-choice: try letter extraction first, fall back to substring."""
    if choices and answer_idx >= 0:
        # Try to extract A/B/C/D from prediction
        m = re.search(r'\b([A-D])\b', pred_text.strip())
        if not m:
            first = pred_text.strip()[:1].upper()
            m_first = re.match(r'[A-D]', first)
            if m_first: m = m_first
        if m:
            pred_idx = ord(m.group(1 if hasattr(m, 'lastindex') else 0).upper()) - ord('A')
            if hasattr(m, 'group'):
                try:
                    pred_idx = ord(m.group(0).upper()) - ord('A')
                except Exception:
                    pred_idx = -1
            return pred_idx == answer_idx

    # Fall back to substring match (same formula as gen_improved_preds.py)
    pred_n = _norm(pred_text)
    ans_n  = _norm(gold_text)
    return pred_n == ans_n or (ans_n != "" and ans_n in pred_n)


def is_correct_open(pred_text: str, gold_text: str) -> bool:
    pred_n = _norm(pred_text)
    ans_n  = _norm(gold_text)
    return pred_n == ans_n or (ans_n != "" and ans_n in pred_n)


# ── POPE logit comparison ids ─────────────────────────────────────────────────

def yn_ids(tok):
    yes_ids, no_ids = [], []
    for token, token_id in tok.get_vocab().items():
        tl = token.strip().lower()
        if tl in {"yes", "▁yes", "Ġyes"}:
            yes_ids.append(token_id)
        elif tl in {"no", "▁no", "Ġno"}:
            no_ids.append(token_id)
    return (yes_ids or [9454]), (no_ids or [2201])


# ── per-dataset eval ─────────────────────────────────────────────────────────

def eval_pope(variant, model, crd_lp, samples, coll, tok, device, batch_sz):
    """POPE: logit comparison via GROUND-v2 forward(). Captures OMP+AGCA+LoRA."""
    yes_ids, no_ids = yn_ids(tok)
    yes_ids_t = torch.tensor(yes_ids, device=device)
    no_ids_t  = torch.tensor(no_ids,  device=device)

    preds_yn, golds = [], []
    use_crd = (variant == "full")
    lp = LogitsProcessorList([crd_lp]) if use_crd else None

    for i in range(0, len(samples), batch_sz):
        chunk = samples[i:i+batch_sz]
        vsamps = [VQASample(dataset="pope", task_type="yes_no",
                            image=_ensure_image(s["image"]),
                            prompt=s["prompt"], answer=s["answer"])
                  for s in chunk]
        batch = coll(vsamps)
        inp = {k: v.to(device) if torch.is_tensor(v) else v
               for k, v in batch.items() if k not in {"labels", "meta"}}

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inp)
            last_logit = out.logits[:, -1, :].float()
            yes_score = last_logit[:, yes_ids_t].max(dim=-1).values
            no_score  = last_logit[:, no_ids_t].max(dim=-1).values
            preds_yn.extend((yes_score > no_score).cpu().tolist())

        golds.extend([s["answer"].strip().lower() for s in chunk])
        if (i // batch_sz) % 20 == 0:
            print(f"      {min(i+batch_sz, len(samples))}/{len(samples)}", flush=True)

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
    return {"acc": round(acc, 2), "f1": round(f1, 2), "n": len(golds)}


def eval_generation(variant, model, crd_lp, samples, proc, tok, device, batch_sz, ds_name):
    """Non-POPE: model.base_model.generate(). Captures LoRA + CRD.
    proc = full AutoProcessor (handles images); tok = tokenizer (decode only).
    Zeroes _omp_max_frac AND ont_inject_alpha to prevent hook corruption during
    autoregressive generation (cascading hidden-state modification causes garbage)."""
    from qwen_vl_utils import process_vision_info

    use_crd = (variant == "full")
    lp = LogitsProcessorList([crd_lp]) if use_crd else None

    # MMMU may have large images — use batch_sz=1 to avoid OOM
    eff_batch = 1 if ds_name == "mmmu" else batch_sz

    correct = 0
    total   = 0

    with zero_omp_max_frac(model), zero_ont_inject(model):
        for i in range(0, len(samples), eff_batch):
            chunk = samples[i:i+eff_batch]
            for s in chunk:
                try:
                    msgs = [{"role": "user", "content": [
                        {"type": "image", "image": s["image"]},
                        {"type": "text",  "text":  s["prompt"]},
                    ]}]
                    text_inp = proc.apply_chat_template(msgs, tokenize=False,
                                                        add_generation_prompt=True)
                    img_in, _ = process_vision_info(msgs)
                    inp = proc(text=[text_inp], images=img_in,
                               padding=True, return_tensors="pt").to(device)

                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        gen_out = model.base_model.generate(
                            **inp,
                            max_new_tokens=MAX_NEW_TOKENS,
                            do_sample=False,
                            logits_processor=lp,
                        )
                    new_ids = gen_out[0, inp["input_ids"].shape[1]:]
                    pred = tok.decode(new_ids, skip_special_tokens=True).strip()

                    if ds_name in {"aokvqa", "scienceqa", "mmmu", "muslr"}:
                        ok = is_correct_mc(pred, s["answer"], s["choices"], s["answer_idx"])
                    else:
                        ok = is_correct_open(pred, s["answer"])

                    if ok: correct += 1
                    total += 1
                except Exception as e:
                    print(f"      [WARN] sample error: {e}", flush=True)
                    total += 1

            if (i // eff_batch) % 20 == 0:
                print(f"      {min(i+eff_batch, len(samples))}/{len(samples)}", flush=True)

    acc = 100.0 * correct / max(total, 1)
    return {"acc": round(acc, 2), "f1": round(acc, 2), "n": total}


# ── model loading ─────────────────────────────────────────────────────────────

def load_model(seed: int, device: str):
    cfg  = load_yaml("configs/ground_v2_improved.yaml")
    proc = load_processor(cfg["model"]["backbone_name"])
    ont  = OntologyStore.load(cfg["ontology_path"])

    emb_path = Path(cfg.get("concept_embeddings_path", ""))
    concept_emb = None
    if emb_path.exists():
        raw = torch.load(emb_path, map_location="cpu")
        concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)

    ckpt_dir   = CKPT_ROOT / f"improved_s{seed}"
    adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
    if adapter_pt.exists():
        model.load_ground(adapter_pt, strict=False)
        print(f"  Loaded adapter: {adapter_pt}", flush=True)
    lora_dir = ckpt_dir / "lora"
    if lora_dir.exists():
        model.base_model = PeftModel.from_pretrained(model.base_model, str(lora_dir))
        print(f"  Loaded LoRA: {lora_dir}", flush=True)

    model = model.to(device).eval()
    model._omp_max_frac = 0.0  # prevent hook corruption during generation

    crd_proc = build_crd_processor_v2(proc, ont, beta=cfg["ground"]["beta_crd"])
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=512)
    tok  = getattr(proc, "tokenizer", proc)

    return model, crd_proc, coll, proc, tok


# ── main evaluation loop ──────────────────────────────────────────────────────

def run_seed(args):
    device = f"cuda:{args.gpu}"
    print(f"\n=== build_ablation_multidataset  seed={args.seed}  device={device} ===",
          flush=True)

    model, crd_proc, coll, proc, tok = load_model(args.seed, device)

    per_seed_dir = OUTDIR / "per_seed"
    per_seed_dir.mkdir(parents=True, exist_ok=True)
    out_path = per_seed_dir / f"seed_{args.seed}_improved_s{args.seed}.json"

    # Load existing progress (resume)
    results: dict = {}
    if out_path.exists():
        results = json.loads(out_path.read_text())
        print(f"  Resuming from {out_path} ({len(results)} variants done)", flush=True)

    for variant in VARIANTS:
        if variant in results and len(results[variant]) == len(DATASETS):
            print(f"\n  [SKIP] {variant} already complete", flush=True)
            continue

        print(f"\n  [{VARIANT_LABELS[variant]}]", flush=True)
        ctx_omp, ctx_agca, ctx_lora = variant_contexts(variant, model)
        variant_result = results.get(variant, {})

        with ctx_omp, ctx_agca, ctx_lora, zero_omp_max_frac(model):
            for ds in DATASETS:
                if ds in variant_result:
                    print(f"    [{ds}] skip (done)", flush=True)
                    continue

                print(f"    [{ds}] loading {args.n_per_ds} samples …", flush=True)
                samples = load_dataset_samples(ds, args.seed, args.n_per_ds)
                if not samples:
                    print(f"    [{ds}] WARN: no samples loaded", flush=True)
                    continue
                print(f"    [{ds}] {len(samples)} samples", flush=True)

                if ds == "pope":
                    r = eval_pope(variant, model, crd_proc, samples, coll, tok,
                                  device, args.batch)
                else:
                    r = eval_generation(variant, model, crd_proc, samples, proc, tok,
                                        device, args.batch, ds)

                print(f"    [{ds}] acc={r['acc']:.1f}%  f1={r['f1']:.1f}  n={r['n']}",
                      flush=True)
                variant_result[ds] = r

                # Incremental save after each dataset
                results[variant] = variant_result
                out_path.write_text(json.dumps(results, indent=2))

        results[variant] = variant_result
        out_path.write_text(json.dumps(results, indent=2))
        print(f"  Saved: {out_path}", flush=True)

    print(f"\n=== seed {args.seed} COMPLETE ===", flush=True)


# ── aggregation ───────────────────────────────────────────────────────────────

def aggregate():
    per_seed_dir = OUTDIR / "per_seed"
    seeds = [13, 42, 100]
    seed_data = {}
    for s in seeds:
        p = per_seed_dir / f"seed_{s}_improved_s{s}.json"
        if not p.exists():
            print(f"[WARN] missing {p}")
            continue
        seed_data[s] = json.loads(p.read_text())

    if not seed_data:
        print("[ERROR] no per-seed JSONs found"); return

    # Compute mean±std per variant×dataset
    agg = {}
    for v in VARIANTS:
        agg[v] = {}
        for ds in DATASETS:
            accs = [seed_data[s].get(v, {}).get(ds, {}).get("acc")
                    for s in seed_data if v in seed_data[s] and ds in seed_data[s][v]]
            accs = [a for a in accs if a is not None]
            if accs:
                agg[v][ds] = (round(float(np.mean(accs)), 2),
                              round(float(np.std(accs)),  2))

    # Print Markdown table
    OUTDIR.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("## Ablation — All Table-2 Datasets (mean±std %, 3 seeds)\n")
    lines.append("_Checkpoints: improved_s{seed}. 200 samples/dataset._\n")

    # Header
    hdr  = "| Variant | " + " | ".join(DS_LABELS[d] for d in DATASETS) + " |"
    sep  = "|:---|" + ":---:|" * len(DATASETS)
    lines += [hdr, sep]

    full_accs = {ds: agg.get("full", {}).get(ds, (0,0))[0] for ds in DATASETS}

    for v in VARIANTS:
        label = VARIANT_LABELS[v]
        cells = []
        for ds in DATASETS:
            entry = agg.get(v, {}).get(ds)
            if entry is None:
                cells.append("—")
            else:
                mu, sd = entry
                delta  = mu - full_accs.get(ds, mu)
                s = f"{mu:.1f}±{sd:.1f}"
                if v != "full" and abs(delta) > 0.1:
                    s += f" ({delta:+.1f})"
                cells.append(s)
        row = f"| {'**'+label+'**' if v=='full' else label} | " + " | ".join(cells) + " |"
        lines.append(row)

    md = "\n".join(lines)
    out_md = OUTDIR / "ablation_multidataset.md"
    out_md.write_text(md)
    print(md)
    print(f"\nWritten: {out_md}")

    # Also write CSV
    csv_lines = ["variant," + ",".join(DATASETS)]
    for v in VARIANTS:
        row_vals = []
        for ds in DATASETS:
            entry = agg.get(v, {}).get(ds)
            row_vals.append(f"{entry[0]:.2f}" if entry else "NA")
        csv_lines.append(f"{v}," + ",".join(row_vals))
    (OUTDIR / "ablation_multidataset.csv").write_text("\n".join(csv_lines))

    # LaTeX table
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(r"\caption{Component ablation across all Table-2 datasets "
               r"(mean\,$\pm$\,std, 3 seeds 13/42/100, 200 samples/dataset). "
               r"$\Delta$ shown in parentheses vs Full.}")
    tex.append(r"\label{tab:ablation_multidataset}")
    tex.append(r"\small\setlength{\tabcolsep}{4pt}")
    col_spec = "l" + "c" * len(DATASETS)
    tex.append(rf"\begin{{tabular}}{{{col_spec}}}")
    tex.append(r"\toprule")
    tex.append("Variant & " + " & ".join(DS_LABELS[d] for d in DATASETS) + r" \\")
    tex.append(r"\midrule")
    for v in VARIANTS:
        lbl = VARIANT_LABELS[v].replace("&", r"\&")
        cells = []
        for ds in DATASETS:
            entry = agg.get(v, {}).get(ds)
            if entry is None:
                cells.append("---")
            else:
                mu, sd = entry
                delta  = mu - full_accs.get(ds, mu)
                s = f"{mu:.1f}\\,$\\pm$\\,{sd:.1f}"
                if v != "full" and abs(delta) > 0.1:
                    sign = "+" if delta > 0 else ""
                    s += f" $({sign}{delta:.1f})$"
                cells.append(s)
        row = ("\\textbf{" + lbl + "}" if v == "full" else lbl) + " & " + " & ".join(cells) + r" \\"
        tex.append(row)
        if v == "no_lora":
            tex.append(r"\midrule")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    (OUTDIR / "ablation_multidataset.tex").write_text("\n".join(tex))
    print(f"Written: {OUTDIR}/ablation_multidataset.{{md,csv,tex}}")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",         type=int, default=13)
    ap.add_argument("--gpu",          type=int, default=0)
    ap.add_argument("--n-per-ds",     type=int, default=200,
                    help="Samples per dataset per variant (default 200)")
    ap.add_argument("--batch",        type=int, default=4,
                    help="Batch size for POPE logit comparison")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Skip inference, just aggregate existing per-seed JSONs")
    args = ap.parse_args()

    if args.aggregate_only:
        aggregate()
    else:
        run_seed(args)


if __name__ == "__main__":
    main()
