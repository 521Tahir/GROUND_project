#!/usr/bin/env python
"""Run mPLUG-Owl3 as a Table-2 baseline via its native init_processor + generate API.
Reuses our standardized datasets/prompts/scoring. Greedy = deterministic."""
import argparse, sys, time
from pathlib import Path
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/table2_full.yaml")
    ap.add_argument("--model", default="mPLUG/mPLUG-Owl3-7B-241101")
    ap.add_argument("--method", default="mplug_owl3")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    sys.path.insert(0, "src")
    import torch
    from transformers import AutoModel, AutoTokenizer
    from ground.config import load_yaml
    from ground.data import build_datasets
    from ground.ontology import OntologyStore
    from ground.metrics import aggregate_predictions
    from ground.utils import append_jsonl, read_jsonl, write_json

    cfg = load_yaml(args.config)
    ont = OntologyStore.load(cfg["ontology_path"])
    model = AutoModel.from_pretrained(args.model, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                                      trust_remote_code=True, low_cpu_mem_usage=True).eval().cuda()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    processor = model.init_processor(tok)
    ds = build_datasets(cfg, split_kind=args.split)
    mnt = int(cfg["training"].get("max_new_tokens_eval", 32))
    out_dir = Path(f"outputs/table2_full/results/{args.method}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "seed_13_test.jsonl"
    if out.exists():
        out.unlink()
    print(f"[mplug] N={len(ds)} model={args.model}", flush=True)
    t0 = time.time()
    for i in range(len(ds)):
        s = ds[i]
        try:
            messages = [{"role": "user", "content": "<|image|>\n" + s.prompt},
                        {"role": "assistant", "content": ""}]
            inputs = processor(messages, images=[s.image.convert("RGB")], videos=None)
            inputs = inputs.to("cuda")
            inputs.update({"tokenizer": tok, "max_new_tokens": mnt, "decode_text": True})
            g = model.generate(**inputs)
            resp = g[0] if isinstance(g, (list, tuple)) else str(g)
        except Exception as e:
            resp = ""
            if i == 0:
                print("first-sample error:", str(e)[:300], flush=True)
        append_jsonl({"method": args.method, "seed": 13, "dataset": s.dataset,
                      "task_type": s.task_type, "sample_id": s.sample_id, "prompt": s.prompt,
                      "answer": s.answer, "prediction": str(resp).strip(), "confidence": None}, out)
        if i % 200 == 0:
            print(f"  {i}/{len(ds)} ({(time.time()-t0)/60:.1f} min)", flush=True)
    metrics = aggregate_predictions(read_jsonl(out), store=ont)
    write_json(metrics, out_dir / "seed_13_test_metrics.json")
    print(f"[mplug] done. overall_acc={metrics.get('overall_accuracy',0)*100:.1f}", flush=True)
    for d, m in metrics.get("datasets", {}).items():
        print(f"  {d:16s} acc={m.get('accuracy',0)*100:.1f} f1={m.get('f1',0)*100:.1f}", flush=True)


if __name__ == "__main__":
    main()
