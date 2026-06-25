#!/usr/bin/env python
"""POPE evaluation split by category (random / popular / adversarial), the standard
reporting format used by every POPE paper (VCD CVPR'24, OPERA, LayerCD'25), so GROUND
lines up directly against them.

POPE is balanced yes/no; positive class = "yes". We report Accuracy, Precision, Recall,
F1 per category and overall, for a chosen method on the same Qwen2.5-VL-7B backbone.
"""
import argparse, json, re, sys, time
from pathlib import Path

try:
    import setproctitle
    setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

CATS = ["random", "popular", "adversarial"]


def build_pope_samples(n_per_cat):
    from datasets import load_dataset
    from ground.data import VQASample, _ensure_image
    ds = load_dataset("lmms-lab/POPE", split="test", cache_dir="data/cache")
    buckets = {c: [] for c in CATS}
    for r in ds:
        c = r.get("category")
        if c in buckets and (n_per_cat <= 0 or len(buckets[c]) < n_per_cat):
            buckets[c].append(r)
    items = []
    for c in CATS:
        for r in buckets[c]:
            items.append({
                "sample": VQASample(dataset="pope", task_type="yes_no",
                                    image=_ensure_image(r.get("image")),
                                    prompt=f"{str(r.get('question','')).strip()}\nAnswer yes or no.",
                                    answer=str(r.get("answer", "")).strip().lower(),
                                    sample_id=str(r.get("id"))),
                "category": c, "gold": str(r.get("answer", "")).strip().lower()})
    return items


def norm_yesno(text):
    t = text.strip().lower()
    if re.search(r"\byes\b", t):
        return "yes"
    if re.search(r"\bno\b", t):
        return "no"
    return "yes" if t.startswith("y") else "no"


def prf(sub):
    tp = sum(1 for p in sub if p["pred"] == "yes" and p["gold"] == "yes")
    fp = sum(1 for p in sub if p["pred"] == "yes" and p["gold"] == "no")
    fn = sum(1 for p in sub if p["pred"] == "no" and p["gold"] == "yes")
    tn = sum(1 for p in sub if p["pred"] == "no" and p["gold"] == "no")
    n = len(sub)
    acc = 100 * (tp + tn) / n if n else float("nan")
    prec = 100 * tp / (tp + fp) if (tp + fp) else 0.0
    rec = 100 * tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    yes_rate = 100 * (tp + fp) / n if n else float("nan")
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1, "yes_rate": yes_rate, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="qwen2_5_vl", choices=["qwen2_5_vl", "crd_only", "vcd", "ground", "ground_ft"])
    ap.add_argument("--config", default="configs/table2_full.yaml")
    ap.add_argument("--n-per-cat", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    sys.path.insert(0, "src")
    import torch
    from ground.config import load_yaml
    from ground.ontology import OntologyStore
    from ground.data import GroundCollator
    from ground.vlm import (load_base_model, load_processor, build_ground_model,
                            build_crd_processor, greedy_generate, vcd_generate)
    from ground.baseline import _load_trained_lora
    from ground.utils import set_seed

    set_seed(args.seed)
    cfg = load_yaml(args.config)
    proc = load_processor(cfg["model"]["backbone_name"])
    ont = OntologyStore.load(cfg["ontology_path"])

    crd = None
    if args.method in {"qwen2_5_vl", "vcd"}:
        model = load_base_model(cfg["model"])
    else:
        model = build_ground_model(cfg, ont, proc)
        if args.method == "ground_ft":
            ck = Path(cfg["output_dir"]) / "checkpoints" / f"seed_{args.seed}"
            _load_trained_lora(model, ck)
            f = ck / "final" / "ground_adapter.pt"
            if f.exists():
                model.load_ground(f, strict=False)
        crd = build_crd_processor(proc, ont, beta=float(cfg["ground"].get("beta_crd", 4.0)))
        if args.method == "crd_only":
            with torch.no_grad():
                model.adapter_logit_scale.zero_()
    model = model.to("cuda").eval()

    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False,
                          max_length=cfg["training"]["max_seq_length"])
    items = build_pope_samples(args.n_per_cat)
    print(f"[pope-cat] method={args.method} N={len(items)} "
          f"({args.n_per_cat}/cat)", flush=True)

    out_path = Path(f"outputs/pope_cat/{args.method}_seed{args.seed}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(items), args.batch):
            chunk = items[i:i + args.batch]
            batch = coll([it["sample"] for it in chunk])
            if args.method == "vcd":
                texts, _ = vcd_generate(model, batch, proc, max_new_tokens=8)
            else:
                texts, _ = greedy_generate(model, batch, proc, max_new_tokens=8,
                                           logits_processor=crd)
            for it, txt in zip(chunk, texts):
                preds.append({"sample_id": it["sample"].sample_id, "category": it["category"],
                              "gold": it["gold"], "pred": norm_yesno(txt), "raw": txt[:60]})
            if (i // args.batch) % 20 == 0:
                print(f"  {len(preds)}/{len(items)} ({(time.time()-t0)/60:.1f} min)", flush=True)

    with open(out_path, "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")

    res = {"method": args.method, "overall": prf(preds),
           "by_category": {c: prf([p for p in preds if p["category"] == c]) for c in CATS}}
    Path(str(out_path).replace(".jsonl", "_metrics.json")).write_text(json.dumps(res, indent=2))
    print(f"\n===== POPE by category  method={args.method} =====")
    hdr = f"{'split':12s} {'Acc':>6s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'yes%':>6s}  n"
    print(hdr)
    for c in CATS:
        m = res["by_category"][c]
        print(f"{c:12s} {m['acc']:6.2f} {m['precision']:6.2f} {m['recall']:6.2f} "
              f"{m['f1']:6.2f} {m['yes_rate']:6.1f}  {m['n']}")
    m = res["overall"]
    print(f"{'OVERALL':12s} {m['acc']:6.2f} {m['precision']:6.2f} {m['recall']:6.2f} "
          f"{m['f1']:6.2f} {m['yes_rate']:6.1f}  {m['n']}")


if __name__ == "__main__":
    main()
