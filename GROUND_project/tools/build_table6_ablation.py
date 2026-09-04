#!/usr/bin/env python3
"""Table 6 — Component ablation of GROUND-v2-Impr. on POPE.

Ablates the ACTUAL trained GROUND-v2-Impr. components one at a time:
  1. Full GROUND-v2-Impr.          (OMP + AGCA + CRD + LoRA)
  2. w/o OMP                       (OMP decoder hooks removed)
  3. w/o AGCA                      (AGCA gate zeroed)
  4. w/o CRD                       (no CRD logits processor)
  5. w/o LoRA                      (LoRA adapter disabled, GROUND modules active)
  6. Backbone only                  (bare Qwen2.5-VL-7B)

Evaluation: decision-level yes/no on POPE (single forward pass, no generate()).
Reports: Acc, F1, per-category F1 (random/popular/adversarial), ΔF1 vs Full.
Runs 3 seeds (13/42/100) per ablation row for mean±std.

CRITICAL: Only uses GPUs 5-9.
Writes: outputs/table6_final.{md,csv,tex}
"""
from __future__ import annotations
import argparse, json, sys, contextlib, re
from pathlib import Path

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

sys.path.insert(0, "src")

import torch
import numpy as np

OUTDIR   = Path("outputs")
CKPT_DIR = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
SEEDS    = [13, 42, 100]
CATS     = ["random", "popular", "adversarial"]
N_PER_CAT = 600   # samples per POPE category per seed
BATCH_SZ  = 8


# ── yes/no token IDs ──────────────────────────────────────────────────────────

def yn_ids(tok):
    yes_ids, no_ids = [], []
    for s in ["yes", "Yes", "YES"]:
        ids = tok.encode(s, add_special_tokens=False)
        yes_ids.extend(ids)
    for s in ["no", "No", "NO"]:
        ids = tok.encode(s, add_special_tokens=False)
        no_ids.extend(ids)
    return list(set(yes_ids)), list(set(no_ids))


def decide(logit_row, yes_ids, no_ids):
    ys = max(logit_row[i].item() for i in yes_ids)
    ns = max(logit_row[i].item() for i in no_ids)
    return "yes" if ys >= ns else "no"


# ── metrics ───────────────────────────────────────────────────────────────────

def prf(items):
    if not items:
        return {"acc": 0.0, "f1": 0.0, "yes_pct": 0.0}
    tp = sum(p["pred"] == "yes" and p["gold"] == "yes" for p in items)
    fp = sum(p["pred"] == "yes" and p["gold"] == "no"  for p in items)
    fn = sum(p["pred"] == "no"  and p["gold"] == "yes" for p in items)
    tn = sum(p["pred"] == "no"  and p["gold"] == "no"  for p in items)
    acc = (tp + tn) / len(items) * 100
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) * 100 if (prec + rec) > 0 else 0.0
    yes_pct = (tp + fp) / len(items) * 100
    return {"acc": acc, "f1": f1, "yes_pct": yes_pct}


# ── load POPE ─────────────────────────────────────────────────────────────────

def load_pope(n_per_cat, seed):
    from datasets import load_dataset
    from ground.data import VQASample, _ensure_image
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
                    sample_id=str(r.get("id", "")),
                ),
            })
    return items


# ── forward pass → last-token logits ────────────────────────────────────────

def forward_logits(model, batch, device):
    """Single forward pass; works for both Qwen2.5-VL and GroundedVLM_v2."""
    inp = {k: v.to(device) if torch.is_tensor(v) else v
           for k, v in batch.items()
           if k not in {"labels", "meta"}}
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        # Don't pass output_hidden_states/return_dict — GroundedVLM_v2 would
        # put them in **batch causing duplicate-kwarg errors.
        out = model(**inp)
    return out.logits[:, -1, :].float()


# ── OMP hook disable context ──────────────────────────────────────────────────

@contextlib.contextmanager
def disable_omp(ground_model):
    """Temporarily remove OMP decoder hooks, restore on exit."""
    for h in ground_model._omp_handles:
        h.remove()
    try:
        yield
    finally:
        # Re-register using already-resolved _decoder_layers (no import needed)
        layers = ground_model._decoder_layers
        new_handles = []
        if layers is not None:
            for gi, li in enumerate(ground_model._omp_target):
                h = layers[li].register_forward_hook(
                    ground_model._make_omp_hook(gi))
                new_handles.append(h)
        ground_model._omp_handles = new_handles


@contextlib.contextmanager
def disable_agca(ground_model):
    """Zero the AGCA gate so AGCA output is suppressed."""
    orig = ground_model.agca_gate.data.clone()
    ground_model.agca_gate.data.zero_()
    try:
        yield
    finally:
        ground_model.agca_gate.data.copy_(orig)


@contextlib.contextmanager
def disable_lora(ground_model):
    """Disable LoRA adapter layers (PEFT)."""
    base = ground_model.base_model
    if hasattr(base, "disable_adapter_layers"):
        base.disable_adapter_layers()
        try:
            yield
        finally:
            base.enable_adapter_layers()
    else:
        yield   # no LoRA found — no-op


# ── run one ablation configuration ────────────────────────────────────────────

def run_ablation(name, ground_model, base_model, items, collator,
                 yes_ids, no_ids, crd_lp, device, batch_sz=BATCH_SZ):
    """Returns list of {pred, gold, cat}."""
    print(f"  [{name}]", flush=True)
    preds = []

    is_backbone = (name == "Backbone only (Qwen2.5-VL-7B)")
    use_ground  = not is_backbone
    use_omp     = use_ground and ("w/o OMP"  not in name)
    use_agca    = use_ground and ("w/o AGCA" not in name)
    use_crd     = use_ground and ("w/o CRD"  not in name)
    use_lora    = use_ground and ("w/o LoRA" not in name)

    # For "Backbone only": use bare_base (ground_model.base_model) with LoRA disabled
    active_model = ground_model if use_ground else base_model

    @contextlib.contextmanager
    def ctx():
        cms = []
        if use_ground and not use_omp:
            cms.append(disable_omp(ground_model))
        if use_ground and not use_agca and ground_model.agca is not None:
            cms.append(disable_agca(ground_model))
        if use_ground and not use_lora:
            cms.append(disable_lora(ground_model))
        if is_backbone:
            # Disable LoRA in the base PeftModel for a true backbone comparison
            cms.append(disable_lora(ground_model))
            cms.append(disable_omp(ground_model))
        with contextlib.ExitStack() as stack:
            for cm in cms:
                stack.enter_context(cm)
            yield

    from transformers import LogitsProcessorList
    lp = LogitsProcessorList([crd_lp]) if (use_crd and crd_lp is not None) else None

    with torch.no_grad(), ctx():
        for bi in range(0, len(items), batch_sz):
            chunk   = items[bi:bi + batch_sz]
            batch   = collator([it["sample"] for it in chunk])

            raw = forward_logits(active_model, batch, device)
            if lp is not None:
                # Apply CRD logits processor: signature (input_ids, scores)
                input_ids = batch["input_ids"].to(device)
                logits_last = lp(input_ids, raw)
            else:
                logits_last = raw

            for j, it in enumerate(chunk):
                pred = decide(logits_last[j], yes_ids, no_ids)
                preds.append({"pred": pred, "gold": it["gold"], "cat": it["cat"]})

            if bi % (batch_sz * 10) == 0:
                print(f"    {bi+len(chunk)}/{len(items)}", flush=True)

    return preds


# ── aggregate across seeds ────────────────────────────────────────────────────

def aggregate(seed_results: dict) -> dict:
    """seed_results: {seed: {row_name: [preds]}}
    Returns {row_name: {metric: (mean, std)}}"""
    row_names = list(next(iter(seed_results.values())).keys())
    agg = {}
    for row in row_names:
        per_seed = {}
        for metric in ["acc", "f1"] + [f"{c}_f1" for c in CATS]:
            vals = []
            for seed, rows in seed_results.items():
                p = rows[row]
                o = prf(p)
                if metric == "acc":
                    vals.append(o["acc"])
                elif metric == "f1":
                    vals.append(o["f1"])
                else:
                    c = metric.replace("_f1", "")
                    vals.append(prf([x for x in p if x["cat"] == c])["f1"])
            per_seed[metric] = (float(np.mean(vals)),
                                float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        agg[row] = per_seed
    return agg


# ── main ──────────────────────────────────────────────────────────────────────

def write_outputs(agg, ablation_rows, n_per_cat, seeds):
    """Write md/csv/tex from aggregated results dict."""
    full_f1 = agg["Full GROUND-v2-Impr. (OMP+AGCA+CRD+LoRA)"]["f1"][0]
    hdr = "| Ablation | Acc↑ | F1↑ | rnd-F1 | pop-F1 | adv-F1 | ΔF1 |"
    sep = "|:---|:---:|:---:|:---:|:---:|:---:|:---:|"
    lines = [
        "## Table 6 — Component Ablation of GROUND-v2-Impr. on POPE\n",
        (f"_Decision-level yes/no, POPE ({n_per_cat}/category × {len(seeds)} seeds). "
         f"GROUND-v2-Impr. components ablated one at a time. "
         f"Mean±std over seeds {'/'.join(str(s) for s in seeds)}. ΔF1 = row − Full._\n"),
        hdr, sep,
    ]
    for row in ablation_rows:
        m = agg[row]
        acc_s = f"{m['acc'][0]:.1f}±{m['acc'][1]:.1f}"
        f1_s  = f"{m['f1'][0]:.1f}±{m['f1'][1]:.1f}"
        rnd   = f"{m['random_f1'][0]:.1f}"
        pop   = f"{m['popular_f1'][0]:.1f}"
        adv   = f"{m['adversarial_f1'][0]:.1f}"
        delta = m['f1'][0] - full_f1
        is_full = row.startswith("Full")
        if is_full:
            lines.append(
                f"| **{row}** | **{acc_s}** | **{f1_s}** | **{rnd}** | **{pop}** | **{adv}** | — |")
        else:
            hi = "↓" if delta < -0.1 else ("↑" if delta > 0.1 else "≈")
            lines.append(
                f"| {row} | {acc_s} | {f1_s} | {rnd} | {pop} | {adv} | {delta:+.1f}{hi} |")
    lines += [
        "\n_Rows where ΔF1 < 0 confirm that component contributes positively. "
        "LoRA row isolates fine-tuning vs structural modules (OMP/AGCA/CRD). "
        "Backbone = lower bound._",
    ]
    md = "\n".join(lines)
    (OUTDIR / "table6_final.md").write_text(md)
    print("\n" + md)

    import csv, io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Ablation","Acc_mean","Acc_std","F1_mean","F1_std",
                "rnd_F1","pop_F1","adv_F1","Delta_F1"])
    for row in ablation_rows:
        m = agg[row]
        delta = m['f1'][0] - full_f1
        w.writerow([row,
                    f"{m['acc'][0]:.2f}", f"{m['acc'][1]:.2f}",
                    f"{m['f1'][0]:.2f}",  f"{m['f1'][1]:.2f}",
                    f"{m['random_f1'][0]:.2f}",
                    f"{m['popular_f1'][0]:.2f}",
                    f"{m['adversarial_f1'][0]:.2f}",
                    f"{delta:+.2f}"])
    (OUTDIR / "table6_final.csv").write_text(buf.getvalue())

    tex = [
        r"\begin{table}[t]", r"\centering",
        (r"\caption{Component ablation of GROUND-v2-Impr.\ on POPE. "
         r"Mean$\pm$std over 3 seeds. $\Delta$F1 = ablated$-$Full.}"),
        r"\label{tab:table6_ablation}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"Ablation & Acc$\uparrow$ & F1$\uparrow$ & rnd-F1 & pop-F1 & adv-F1 & $\Delta$F1 \\",
        r"\midrule",
    ]
    for row in ablation_rows:
        m   = agg[row]
        esc = row.replace("&", r"\&")
        acc_s = f"{m['acc'][0]:.1f}$\\pm${m['acc'][1]:.1f}"
        f1_s  = f"{m['f1'][0]:.1f}$\\pm${m['f1'][1]:.1f}"
        d_s   = f"{m['f1'][0]-full_f1:+.1f}" if not row.startswith("Full") else "—"
        if row.startswith("Full"):
            tex.append(
                f"\\textbf{{{esc}}} & \\textbf{{{acc_s}}} & \\textbf{{{f1_s}}} & "
                f"\\textbf{{{m['random_f1'][0]:.1f}}} & \\textbf{{{m['popular_f1'][0]:.1f}}} & "
                f"\\textbf{{{m['adversarial_f1'][0]:.1f}}} & {d_s} \\\\")
        else:
            tex.append(
                f"{esc} & {acc_s} & {f1_s} & {m['random_f1'][0]:.1f} & "
                f"{m['popular_f1'][0]:.1f} & {m['adversarial_f1'][0]:.1f} & {d_s} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUTDIR / "table6_final.tex").write_text("\n".join(tex))
    print(f"\n[Table 6] Written: outputs/table6_final.md / .csv / .tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",            type=int, default=5)
    ap.add_argument("--n",              type=int, default=N_PER_CAT)
    ap.add_argument("--batch",          type=int, default=BATCH_SZ)
    ap.add_argument("--seeds",          type=int, nargs="+", default=SEEDS)
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Skip inference; load per-seed JSONs and write final table")
    args = ap.parse_args()

    ABLATION_ROWS = [
        "Full GROUND-v2-Impr. (OMP+AGCA+CRD+LoRA)",
        "w/o OMP (no hidden grounding)",
        "w/o AGCA (vanilla cross-modal attn.)",
        "w/o CRD (no decode constraint)",
        "w/o LoRA (adapter disabled)",
        "Backbone only (Qwen2.5-VL-7B)",
    ]

    # ── aggregate-only mode ───────────────────────────────────────────────────
    if args.aggregate_only:
        seed_dir = OUTDIR / "table6_seeds"
        seed_results = {}
        for seed in args.seeds:
            p = seed_dir / f"seed_{seed}.json"
            if not p.exists():
                print(f"[WARN] Missing {p} — skipping seed {seed}")
                continue
            seed_results[seed] = json.load(open(p))
        if not seed_results:
            print("[ERROR] No seed JSONs found. Run inference first.")
            return
        agg = aggregate(seed_results)
        write_outputs(agg, ABLATION_ROWS, args.n, list(seed_results.keys()))
        return

    # ── inference mode ────────────────────────────────────────────────────────
    device = f"cuda:{args.gpu}"
    batch_sz = args.batch
    print(f"[Table 6] Ablation on {device}, n_per_cat={args.n}, "
          f"seeds={args.seeds}", flush=True)

    from ground.config import load_yaml
    from ground.ontology import OntologyStore
    from ground.vlm import load_processor
    from ground.vlm_v2 import build_ground_v2_model, build_crd_processor_v2
    from ground.data import GroundCollator

    cfg  = load_yaml("configs/ground_v2_improved.yaml")
    proc = load_processor(cfg["model"]["backbone_name"])
    tok  = getattr(proc, "tokenizer", proc)
    yes_ids_list, no_ids_list = yn_ids(tok)

    ont = OntologyStore.load(cfg["ontology_path"])
    crd_lp = build_crd_processor_v2(proc, ont, beta=4.0)

    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=512)

    try:
        import peft.utils.save_and_load as _psl
        _psl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
    except Exception:
        pass

    # NOTE: no standalone base_model loaded upfront — it would sit on GPU throughout
    # all seeds wasting 14 GB. Instead "Backbone only" uses ground_model.base_model
    # with LoRA + OMP + AGCA all disabled (equivalent to bare backbone).

    seed_results: dict = {}

    for seed in args.seeds:
        print(f"\n[Table 6] ── Seed {seed} ────────────────────────────", flush=True)

        print(f"  Loading GROUND-v2-Impr. seed {seed}...", flush=True)
        emb_path = Path(cfg.get("concept_embeddings_path", ""))
        concept_emb = None
        if emb_path.exists():
            raw = torch.load(emb_path, map_location="cpu")
            concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

        ground_model = build_ground_v2_model(
            cfg, ont, proc, concept_embeddings=concept_emb)

        ckpt_dir   = CKPT_DIR / f"improved_s{seed}"
        adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
        if adapter_pt.exists():
            ground_model.load_ground(adapter_pt, strict=False)
            print(f"  Loaded adapter: {adapter_pt}")

        lora_dir = ckpt_dir / "lora"
        if lora_dir.exists():
            from peft import PeftModel
            ground_model.base_model = PeftModel.from_pretrained(
                ground_model.base_model, str(lora_dir))
            print(f"  Loaded LoRA: {lora_dir}")

        ground_model = ground_model.to(device).eval()

        # "Backbone only" row uses ground_model.base_model with everything disabled
        # (LoRA disabled via disable_adapter_layers, OMP hooks removed, no AGCA, no CRD)
        # It is functionally identical to loading the bare Qwen2.5-VL backbone.
        bare_base = ground_model.base_model

        items = load_pope(args.n, seed=seed)
        print(f"  {len(items)} POPE samples (seed {seed})", flush=True)

        seed_rows: dict = {}
        for row_name in ABLATION_ROWS:
            seed_rows[row_name] = run_ablation(
                row_name, ground_model, bare_base, items, coll,
                yes_ids_list, no_ids_list, crd_lp, device, batch_sz=batch_sz)

        seed_results[seed] = seed_rows

        # Checkpoint immediately so a later OOM doesn't lose completed seeds
        seed_dir = OUTDIR / "table6_seeds"
        seed_dir.mkdir(exist_ok=True)
        json.dump(seed_rows, open(seed_dir / f"seed_{seed}.json", "w"))
        print(f"  [Table 6] Saved outputs/table6_seeds/seed_{seed}.json", flush=True)

        # Explicitly move to CPU before deleting to release CUDA memory
        ground_model.cpu()
        del ground_model, bare_base, concept_emb
        torch.cuda.empty_cache()
        import gc; gc.collect()

    # ── aggregate & write ─────────────────────────────────────────────────────
    agg = aggregate(seed_results)
    write_outputs(agg, ABLATION_ROWS, args.n, args.seeds)


if __name__ == "__main__":
    main()
