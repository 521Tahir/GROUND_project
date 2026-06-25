#!/usr/bin/env python
"""Decisive shortcut probe: take a fold's TRAINED GROUND checkpoint and re-evaluate its
own held-out fold with the logical CONTEXT (premises) and/or IMAGE removed. If accuracy
stays high without the premises, the model is NOT doing symbolic reasoning — it is
exploiting a MuSLR answer-distribution shortcut. Compares to the with-context number.
"""
import argparse, json, sys, re
from pathlib import Path

try:
    import setproctitle
    setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass


def build_fold_samples(fold_idx, n_folds, seed, strip):
    import ast
    from datasets import load_dataset
    from ground.data import VQASample, _ensure_image, fold_indices
    from PIL import Image
    ds = load_dataset("Aiden0526/MuSLR", split="train", cache_dir="data/cache")
    _, test = fold_indices(len(ds), n_folds, fold_idx, seed)
    blank = Image.new("RGB", (336, 336), (255, 255, 255))
    items = []
    for i in test:
        r = ds[i]
        ctx = str(r.get("full_context", "")).strip()
        q = str(r.get("question", "")).strip()
        c = r.get("choices")
        choices = None
        if isinstance(c, str) and c.strip().startswith("["):
            try:
                p = ast.literal_eval(c)
                if isinstance(p, (list, tuple)) and len(p) > 1:
                    choices = [str(x) for x in p]
            except Exception:
                choices = None
        use_ctx = ctx if strip not in ("context", "both") else ""
        img = _ensure_image(r.get("image")) if strip not in ("image", "both") else blank
        if choices:
            head = (f"Context:\n{use_ctx}\n\n" if use_ctx else "")
            body = f"{head}Question: {q}\nChoices:\n" + "\n".join(choices) + \
                   "\nAnswer with the single option letter (A, B, C, or D)."
            gold = str(r.get("answer", "")).strip().upper()[:1]
            task = "II_mc"
        else:
            head = (f"Context:\n{use_ctx}\n\n" if use_ctx else "")
            body = f"{head}Question: {q}\nBased only on the context, answer with exactly one word: True or False."
            gold = str(r.get("answer", "")).strip().capitalize()
            task = "I_truth"
        items.append({"sample": VQASample(dataset="muslr", task_type="symbolic", image=img,
                                          prompt=body, answer=gold, choices=choices,
                                          sample_id=str(r.get("id"))),
                      "task": task, "depth": int(r.get("depth", 0)), "gold": gold})
    return items


_MC = re.compile(r"answer\s*[:\-]?\s*\(?\s*([ABCD])\b", re.I)
_L = re.compile(r"\b([ABCD])\b")
_TF = re.compile(r"\b(true|false)\b", re.I)


def extract(task, text, choices):
    if task == "II_mc":
        m = list(_MC.finditer(text)) or list(_L.finditer(text))
        if m:
            return m[-1].group(1).upper()
        if choices:
            low = text.lower()
            for i, ch in enumerate(choices):
                t = re.sub(r"^\s*[A-D][.)]\s*", "", ch).strip().lower()
                if t and t in low:
                    return chr(ord("A") + i)
        return ""
    m = list(_TF.finditer(text))
    return m[-1].group(1).capitalize() if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--strip", default="context", choices=["none", "context", "image", "both"])
    ap.add_argument("--config", default="configs/muslr_kfold.yaml")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    sys.path.insert(0, "src")
    import torch
    from ground.config import load_yaml
    from ground.ontology import OntologyStore
    from ground.data import GroundCollator
    from ground.vlm import build_ground_model, load_processor, greedy_generate
    from ground.baseline import _load_trained_lora

    cfg = load_yaml(args.config)
    proc = load_processor(cfg["model"]["backbone_name"])
    ont = OntologyStore.load(cfg["ontology_path"])
    model = build_ground_model(cfg, ont, proc)
    ck = Path(cfg["output_dir"]) / "checkpoints" / f"seed_{args.fold}"
    _load_trained_lora(model, ck)
    f = ck / "final" / "ground_adapter.pt"
    if f.exists():
        model.load_ground(f, strict=False)
    model = model.to("cuda").eval()
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=cfg["training"]["max_seq_length"])
    items = build_fold_samples(args.fold, 5, 1234, args.strip)
    print(f"[probe] fold={args.fold} strip={args.strip} N={len(items)}", flush=True)
    preds = []
    with torch.no_grad():
        for i in range(0, len(items), args.batch):
            chunk = items[i:i + args.batch]
            batch = coll([it["sample"] for it in chunk])
            texts, _ = greedy_generate(model, batch, proc, max_new_tokens=8)
            for it, t in zip(chunk, texts):
                p = extract(it["task"], t, it["sample"].choices)
                preds.append({"depth": it["depth"], "correct": int(p == it["gold"])})
    acc = 100 * sum(p["correct"] for p in preds) / len(preds)
    bins = [("2-3", {2, 3}), ("4-5", {4, 5}), ("6-7", {6, 7}), ("8-9", {8, 9})]
    print(f"\n=== PROBE fold={args.fold} strip={args.strip}: overall acc={acc:.1f} (N={len(preds)}) ===")
    for lbl, s in bins:
        sub = [p for p in preds if p["depth"] in s]
        if sub:
            print(f"  depth {lbl}: {100*sum(p['correct'] for p in sub)/len(sub):.1f} (n={len(sub)})")


if __name__ == "__main__":
    main()
