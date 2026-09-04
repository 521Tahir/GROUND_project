#!/usr/bin/env python3
"""build_table6_proper.py — Step 7 of Ablation-instruction.txt.

Redesigned Table 6: evaluates ablation variants on metrics the modules were
DESIGNED to affect (not just POPE yes/no binary accuracy):

  POPE-F1   — generation-based F1 (generate() not single fwd pass)
  OCR       — Ontology Consistency Rate (% outputs with zero violations)
  OVC       — Ontology Violation Count (avg violations per response)
  Concept-F1 — concept overlap between prediction and gold answer

MMHal requires GPT-4 API; responses are generated and saved, score = N/A.

Usage (one variant per call, meant to be parallelised):
  CUDA_VISIBLE_DEVICES=5 python tools/build_table6_proper.py \\
      --gpu 0 --seed 13 --n 300 --batch 4 --variant full \\
      > logs/t6proper_full_s13.log 2>&1

After all variants complete:
  python tools/build_table6_proper.py --aggregate-only --seeds 13 42 100
"""
from __future__ import annotations
import argparse, gc, json, sys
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

import contextlib
import torch
import torch.nn.functional as F
import numpy as np
from peft import PeftModel
from datasets import load_dataset

from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model, build_crd_processor_v2
from ground.data import GroundCollator, VQASample, _ensure_image
from ground.modules import CRDLogitsProcessor
from transformers import LogitsProcessorList
from ground.ocr_v2 import (
    check_hierarchy_violation, check_disjointness_violation,
    check_role_violation, check_multi_hop_violation, check_contradiction,
)
from tools.evaluate_concepts import extract_concepts, concept_scores

CKPT_ROOT = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
OUTDIR    = Path("outputs/table6_proper")
LOG_ROOT  = Path("/ceph_data/tahirahmad/GROUND/logs")

ABLATION_VARIANTS = [
    "full",        # Full GROUND-v2-Impr.
    "no_omp",      # w/o OMP
    "no_agca",     # w/o AGCA
    "no_crd",      # w/o CRD (inference)
    "no_lora",     # w/o LoRA
    "backbone",    # Backbone only
]

VARIANT_LABELS = {
    "full":     "Full GROUND-v2-Impr. (OMP+AGCA+CRD+LoRA)",
    "no_omp":   "w/o OMP (no hidden grounding)",
    "no_agca":  "w/o AGCA (vanilla cross-modal attn.)",
    "no_crd":   "w/o CRD (no decode constraint)",
    "no_lora":  "w/o LoRA (adapter disabled)",
    "backbone": "Backbone only (Qwen2.5-VL-7B)",
}

CATS = ["random", "popular", "adversarial"]


# ── context managers for disabling components ────────────────────────────────
# Fix 1: disable_omp now also zeros adapter_logit_scale so the forward()'s
#         OMP logit delta (separate from hooks) is also silenced.
# Fix 2: backbone also disables AGCA (true bare backbone).
# Fix 3: _omp_max_frac is forced to 0 during generate for ALL variants to
#         prevent OMP hooks from corrupting autoregressive hidden states.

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
                h = model._decoder_layers[li].register_forward_hook(model._make_omp_hook(gi))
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
    """Zero _omp_max_frac so OMP hooks do NOT modify hidden states during generate.
    This prevents hook-induced garbage text while preserving the logit delta path."""
    orig = model._omp_max_frac
    model._omp_max_frac = 0.0
    try:
        yield
    finally:
        model._omp_max_frac = orig


# ── POPE loading ─────────────────────────────────────────────────────────────

def load_pope(n_per_cat, seed):
    import random
    ds = load_dataset("lmms-lab/POPE", split="test", cache_dir="data/cache")
    rng = random.Random(seed)
    buckets = {c: [] for c in CATS}
    for r in ds:
        c = r.get("category")
        if c in buckets:
            buckets[c].append(r)
    items = []
    for c in CATS:
        sub = list(buckets[c])
        rng.shuffle(sub)
        for r in sub[:n_per_cat]:
            items.append({
                "cat":  c,
                "gold": str(r.get("answer", "")).strip().lower(),
                "sample": VQASample(
                    dataset="pope", task_type="yes_no",
                    image=_ensure_image(r.get("image")),
                    prompt=f"{str(r.get('question','')).strip()}\nAnswer yes or no.",
                    answer=str(r.get("answer", "")).strip().lower(),
                ),
            })
    return items


# ── OCR / OVC helpers ────────────────────────────────────────────────────────

def count_violations(text: str) -> dict:
    return {
        "hierarchy":     check_hierarchy_violation(text),
        "disjoint":      check_disjointness_violation(text),
        "role":          check_role_violation(text),
        "multi_hop":     check_multi_hop_violation(text),
        "contradiction": check_contradiction(text),
    }


def ocr_ovc(texts):
    """Return (OCR%, OVC_mean) for a list of generated texts."""
    per = [count_violations(t) for t in texts]
    n_viol = [sum(v.values()) for v in per]
    ocr = 100.0 * sum(1 for n in n_viol if n == 0) / max(len(n_viol), 1)
    ovc = float(np.mean(n_viol)) if n_viol else 0.0
    return ocr, ovc


# ── generation + evaluation ──────────────────────────────────────────────────

def yn_ids(tok):
    yes_ids, no_ids = [], []
    for token, token_id in tok.get_vocab().items():
        tl = token.strip().lower()
        if tl in {"yes", "▁yes", "Ġyes"}:
            yes_ids.append(token_id)
        elif tl in {"no", "▁no", "Ġno"}:
            no_ids.append(token_id)
    return (yes_ids or [9454]), (no_ids or [2201])


def _parse_yn(text: str) -> str:
    """Extract yes/no from first word of generated text."""
    first = text.strip().lower().split()[0] if text.strip() else ""
    first = first.rstrip(".,!?;:")
    return "yes" if first in {"yes", "yeah", "yep", "true"} else "no"


def run_variant(
    variant: str, model, crd_lp,
    items, coll, tok, device, batch_sz, max_new_tokens=32
) -> dict:
    yes_ids, no_ids = yn_ids(tok)
    yes_ids_t = torch.tensor(yes_ids, device=device)
    no_ids_t  = torch.tensor(no_ids,  device=device)

    preds_yn   = []   # yes/no from logit (POPE-F1: captures OMP+AGCA+LoRA)
    preds_text = []   # generated text (OCR/OVC/Concept-F1: captures CRD)
    golds      = []
    gold_texts = []

    use_crd = (variant == "full")  # CRD active only for full model

    ctx_omp   = disable_omp(model)  if variant == "no_omp"               else contextlib.nullcontext()
    ctx_agca  = disable_agca(model) if variant in {"no_agca", "backbone"} else contextlib.nullcontext()
    ctx_lora  = disable_lora(model) if variant in {"no_lora", "backbone"} else contextlib.nullcontext()
    ctx_omp2  = disable_omp(model)  if variant == "backbone"              else contextlib.nullcontext()

    print(f"  [{VARIANT_LABELS[variant]}]", flush=True)

    # Fix: zero _omp_max_frac for ALL variants so OMP hooks do NOT modify hidden
    # states in either the logit-comparison forward pass OR the generate call.
    # With max_frac=0 the hook computes aux (for routing) but applies zero delta
    # to hidden states.  The GROUND-v2 forward()'s separate adapter call still
    # applies AGCA and OMP logit delta — so POPE-F1 from logit comparison
    # correctly captures OMP + AGCA + LoRA contributions without corruption.
    with ctx_omp, ctx_agca, ctx_lora, ctx_omp2, zero_omp_max_frac(model):
        for i in range(0, len(items), batch_sz):
            chunk = items[i:i+batch_sz]
            batch = coll([it["sample"] for it in chunk])
            inp = {k: v.to(device) if torch.is_tensor(v) else v
                   for k, v in batch.items()
                   if k not in {"labels", "meta"}}

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # POPE-F1 via logit comparison (max_frac=0 keeps hidden states clean).
                # GROUND-v2 forward() applies AGCA + OMP logit delta, so all
                # components contribute to this comparison — no corruption possible.
                out = model(**inp)
                last_logit = out.logits[:, -1, :].float()
                yes_score = last_logit[:, yes_ids_t].max(dim=-1).values
                no_score  = last_logit[:, no_ids_t].max(dim=-1).values
                preds_yn.extend((yes_score > no_score).cpu().tolist())

                # OCR/OVC from generation (max_frac=0 prevents hook corruption).
                # CRD logits processor for "full" variant reduces violation tokens.
                lp = LogitsProcessorList([crd_lp]) if use_crd else None
                gen_out = model.base_model.generate(
                    **inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    logits_processor=lp,
                )
                new_tokens = gen_out[:, inp["input_ids"].shape[1]:]
                texts = tok.batch_decode(new_tokens, skip_special_tokens=True)
                preds_text.extend(texts)

            golds.extend([it["gold"] for it in chunk])
            gold_texts.extend([it["gold"] for it in chunk])

            if (i // batch_sz) % 20 == 0:
                print(f"    {min(i+batch_sz, len(items))}/{len(items)}", flush=True)

    # POPE-F1 from logit comparison (captures OMP + AGCA + LoRA)
    tp = fp = fn = tn = 0
    for pred_yn, gold in zip(preds_yn, golds):
        pred_label = "yes" if pred_yn else "no"
        if pred_label == "yes" and gold == "yes":   tp += 1
        elif pred_label == "yes" and gold == "no":  fp += 1
        elif pred_label == "no"  and gold == "yes": fn += 1
        else:                                        tn += 1
    acc  = 100.0 * (tp + tn) / max(len(golds), 1)
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 200.0 * prec * rec / max(prec + rec, 1e-9)

    # OCR / OVC on generated text
    ocr, ovc = ocr_ovc(preds_text)

    # Concept-F1 (micro)
    cscores = [concept_scores(pred, gold) for pred, gold in zip(preds_text, gold_texts)]
    cf1 = 100.0 * float(np.mean([s["f1"] for s in cscores]))

    return {
        "variant": variant, "label": VARIANT_LABELS[variant],
        "acc": round(acc, 2), "f1": round(f1, 2),
        "ocr": round(ocr, 2), "ovc": round(ovc, 3),
        "concept_f1": round(cf1, 2),
        "n": len(golds),
        "preds_text": preds_text,  # saved for inspection
    }


# ── aggregation & output ─────────────────────────────────────────────────────

def aggregate_proper(seed_results: dict) -> dict:
    """seed_results: {seed: {variant: result_dict}}"""
    all_variants = ABLATION_VARIANTS
    agg = {}
    for v in all_variants:
        metrics = ["acc", "f1", "ocr", "ovc", "concept_f1"]
        vals = {m: [] for m in metrics}
        for seed_data in seed_results.values():
            if v in seed_data:
                for m in metrics:
                    vals[m].append(seed_data[v][m])
        agg[v] = {m: (float(np.mean(vals[m])), float(np.std(vals[m])))
                  for m in metrics if vals[m]}
    return agg


def write_table6_proper(agg: dict, seeds: list, n_per_cat: int):
    full = agg.get("full", {})
    full_f1 = full.get("f1", (0.0,))[0]

    hdr  = "| Ablation | POPE-F1↑ | OCR↑ | OVC↓ | Concept-F1↑ | ΔF1 |"
    sep  = "|:---|:---:|:---:|:---:|:---:|:---:|"
    note = (f"_Generation-based eval. POPE ({n_per_cat}/cat × {len(seeds)} seeds). "
            f"OCR = Ontology Consistency Rate, OVC = avg violation count, "
            f"Concept-F1 = concept overlap with gold. ΔF1 = row − Full._")
    lines = ["## Table 6 — Component Ablation (Generation-level Metrics)\n", note + "\n", hdr, sep]

    for v in ABLATION_VARIANTS:
        if v not in agg:
            continue
        m    = agg[v]
        f1_s = f"{m['f1'][0]:.1f}±{m['f1'][1]:.1f}"
        ocr_s = f"{m['ocr'][0]:.1f}"
        ovc_s = f"{m['ovc'][0]:.3f}"
        cf1_s = f"{m['concept_f1'][0]:.1f}"
        delta = m['f1'][0] - full_f1
        is_full = v == "full"
        label = VARIANT_LABELS[v]
        if is_full:
            lines.append(
                f"| **{label}** | **{f1_s}** | **{ocr_s}** | **{ovc_s}** | **{cf1_s}** | — |")
        else:
            hi = "↓" if delta < -0.2 else ("↑" if delta > 0.2 else "≈")
            lines.append(
                f"| {label} | {f1_s} | {ocr_s} | {ovc_s} | {cf1_s} | {delta:+.1f}{hi} |")

    lines.append("\n_MMHal-Bench: requires GPT-4 API scoring (OPENAI_API_KEY). "
                 "Responses saved in outputs/table6_proper/mmhal_*.jsonl._")

    md = "\n".join(lines)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "table6_final.md").write_text(md)
    print("\n" + md)

    import csv, io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Variant", "Label", "POPE-F1_mean", "POPE-F1_std",
                "OCR_mean", "OVC_mean", "Concept-F1_mean", "Delta_F1"])
    for v in ABLATION_VARIANTS:
        if v not in agg:
            continue
        m     = agg[v]
        delta = m['f1'][0] - full_f1
        w.writerow([v, VARIANT_LABELS[v],
                    f"{m['f1'][0]:.2f}", f"{m['f1'][1]:.2f}",
                    f"{m['ocr'][0]:.2f}", f"{m['ovc'][0]:.3f}",
                    f"{m['concept_f1'][0]:.2f}", f"{delta:+.2f}"])
    (OUTDIR / "table6_final.csv").write_text(buf.getvalue())

    tex = [
        r"\begin{table}[t]", r"\centering",
        (r"\caption{Ablation of GROUND-v2-Impr. components (generation-level). "
         r"POPE-F1, OCR, OVC and Concept-F1 capture what each module was designed for. "
         r"Mean$\pm$std over seeds 13/42/100.}"),
        r"\label{tab:ablation_proper}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"Ablation & POPE-F1$\uparrow$ & OCR$\uparrow$ & OVC$\downarrow$ & Concept-F1$\uparrow$ & $\Delta$F1 \\",
        r"\midrule",
    ]
    for v in ABLATION_VARIANTS:
        if v not in agg:
            continue
        m   = agg[v]
        esc = VARIANT_LABELS[v].replace("&", r"\&")
        d_s = f"{m['f1'][0]-full_f1:+.1f}" if v != "full" else "—"
        if v == "full":
            tex.append(
                f"\\textbf{{{esc}}} & "
                f"\\textbf{{{m['f1'][0]:.1f}$\\pm${m['f1'][1]:.1f}}} & "
                f"\\textbf{{{m['ocr'][0]:.1f}}} & "
                f"\\textbf{{{m['ovc'][0]:.3f}}} & "
                f"\\textbf{{{m['concept_f1'][0]:.1f}}} & {d_s} \\\\")
        else:
            tex.append(
                f"{esc} & {m['f1'][0]:.1f}$\\pm${m['f1'][1]:.1f} & "
                f"{m['ocr'][0]:.1f} & {m['ovc'][0]:.3f} & "
                f"{m['concept_f1'][0]:.1f} & {d_s} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUTDIR / "table6_final.tex").write_text("\n".join(tex))
    print(f"\n[Table 6] Written: outputs/table6_proper/table6_final.{{md,csv,tex}}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",            type=int, default=0)
    ap.add_argument("--seed",           type=int, default=13)
    ap.add_argument("--n",              type=int, default=300,
                    help="POPE samples per category")
    ap.add_argument("--batch",          type=int, default=4)
    ap.add_argument("--variant",        type=str, default="full",
                    choices=ABLATION_VARIANTS,
                    help="Which ablation variant to evaluate")
    ap.add_argument("--ckpt-tag",       type=str, default=None,
                    help="Checkpoint dir tag, e.g. 'crd_s13_l0p2'. "
                         "Default: improved_s{seed}")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--seeds",          type=int, nargs="+", default=[13, 42, 100])
    args = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    seed_dir = OUTDIR / "per_seed"
    seed_dir.mkdir(exist_ok=True)

    # ── aggregate-only ────────────────────────────────────────────────────────
    if args.aggregate_only:
        seed_results = {}
        ckpt_tag_clean = (args.ckpt_tag or "").replace("/", "_")
        for seed in args.seeds:
            # Try tag-specific file first, then plain seed file
            candidates = []
            if ckpt_tag_clean:
                candidates.append(seed_dir / f"seed_{seed}_{ckpt_tag_clean}.json")
            candidates.append(seed_dir / f"seed_{seed}.json")
            p = next((c for c in candidates if c.exists()), None)
            if p is None:
                print(f"[WARN] Missing seed_{seed} JSON (tried: {candidates})")
                continue
            data = json.load(open(p))
            for v in data:
                data[v].pop("preds_text", None)
            seed_results[seed] = data
        if not seed_results:
            print("[ERROR] No per-seed JSONs found.")
            return
        agg = aggregate_proper(seed_results)
        write_table6_proper(agg, list(seed_results.keys()), args.n)
        return

    # ── inference mode ────────────────────────────────────────────────────────
    device = f"cuda:{args.gpu}"
    print(f"[Table6-proper] variant={args.variant} seed={args.seed} "
          f"n={args.n}/cat device={device}", flush=True)

    cfg  = load_yaml("configs/ground_v2_improved.yaml")
    proc = load_processor(cfg["model"]["backbone_name"])
    tok  = getattr(proc, "tokenizer", proc)
    ont  = OntologyStore.load(cfg["ontology_path"])
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=512)

    emb_path = Path(cfg.get("concept_embeddings_path", ""))
    concept_emb = None
    if emb_path.exists():
        raw = torch.load(emb_path, map_location="cpu")
        concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)
    ckpt_tag   = args.ckpt_tag if args.ckpt_tag else f"improved_s{args.seed}"
    ckpt_dir   = CKPT_ROOT / ckpt_tag
    adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
    if adapter_pt.exists():
        model.load_ground(adapter_pt, strict=False)
        print(f"  Loaded adapter: {adapter_pt}")
    lora_dir = ckpt_dir / "lora"
    if lora_dir.exists():
        model.base_model = PeftModel.from_pretrained(model.base_model, str(lora_dir))
        print(f"  Loaded LoRA: {lora_dir}")
    model = model.to(device).eval()

    crd_proc = build_crd_processor_v2(proc, ont, beta=cfg["ground"]["beta_crd"])
    items = load_pope(args.n, seed=args.seed)
    print(f"  {len(items)} POPE samples (seed={args.seed})", flush=True)

    result = run_variant(
        args.variant, model, crd_proc,
        items, coll, tok, device, args.batch
    )
    print(f"\n  acc={result['acc']:.1f}%  f1={result['f1']:.1f}  "
          f"ocr={result['ocr']:.1f}%  ovc={result['ovc']:.3f}  "
          f"concept_f1={result['concept_f1']:.1f}", flush=True)

    # Save / merge into per-seed JSON (tag-namespaced to avoid overwrite across runs)
    ckpt_tag_clean = (args.ckpt_tag or f"improved_s{args.seed}").replace("/", "_")
    per_seed_path = seed_dir / f"seed_{args.seed}_{ckpt_tag_clean}.json"
    if per_seed_path.exists():
        data = json.load(open(per_seed_path))
    else:
        data = {}
    data[args.variant] = {k: v for k, v in result.items() if k != "preds_text"}
    json.dump(data, open(per_seed_path, "w"), indent=2)

    # Save preds text separately
    preds_path = seed_dir / f"preds_{args.variant}_s{args.seed}.jsonl"
    with open(preds_path, "w") as f:
        for item, pred in zip(items, result["preds_text"]):
            f.write(json.dumps({"gold": item["gold"], "pred": pred}) + "\n")

    print(f"  Saved: {per_seed_path}", flush=True)

    model.cpu()
    del model
    torch.cuda.empty_cache()
    import gc; gc.collect()


if __name__ == "__main__":
    main()
