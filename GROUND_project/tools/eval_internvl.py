#!/usr/bin/env python
"""Run InternVL2.5-8B as a Table-2 baseline via its native model.chat() + dynamic tiling.
Reuses our standardized datasets/prompts (build_datasets) and writes predictions in the same
jsonl format as the other methods, then scores with aggregate_predictions. Greedy = deterministic."""
import argparse, sys, time
from pathlib import Path
try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size=448):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def find_closest_ratio(ar, ratios, w, h, sz):
    best, bd = (1, 1), float("inf")
    for r in ratios:
        tar = r[0] / r[1]
        d = abs(ar - tar)
        if d < bd:
            bd, best = d, r
    return best


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448):
    w, h = image.size
    ar = w / h
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    rb = find_closest_ratio(ar, ratios, w, h, image_size)
    tw, th = image_size * rb[0], image_size * rb[1]
    blocks = rb[0] * rb[1]
    resized = image.resize((tw, th))
    imgs = []
    cols = tw // image_size
    for i in range(blocks):
        box = ((i % cols) * image_size, (i // cols) * image_size,
               ((i % cols) + 1) * image_size, ((i // cols) + 1) * image_size)
        imgs.append(resized.crop(box))
    if len(imgs) != 1:
        imgs.append(image.resize((image_size, image_size)))
    return imgs


def load_image(image, input_size=448, max_num=12):
    import torch
    tf = build_transform(input_size)
    imgs = dynamic_preprocess(image.convert("RGB"), max_num=max_num, image_size=input_size)
    return torch.stack([tf(im) for im in imgs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/table2_full.yaml")
    ap.add_argument("--model", default="OpenGVLab/InternVL2_5-8B")
    ap.add_argument("--method", default="internvl2_5")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out-root", default="outputs/table2_full/results")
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
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                      low_cpu_mem_usage=True).eval().cuda()
    # Compat: transformers>=4.50 moved generate() to GenerationMixin; the old
    # InternVL remote code's InternLM2ForCausalLM no longer inherits it.
    from transformers.generation.utils import GenerationMixin
    _lm = model.language_model
    if not hasattr(_lm, "generate"):
        _LM = type(_lm)
        _lm.__class__ = type("Patched" + _LM.__name__, (_LM, GenerationMixin), {})
        print("[compat] injected GenerationMixin into", _LM.__name__, flush=True)
    if getattr(_lm, "generation_config", None) is None:
        from transformers import GenerationConfig
        _lm.generation_config = GenerationConfig.from_model_config(_lm.config)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
    ds = build_datasets(cfg, split_kind=args.split)
    mnt = int(cfg["training"].get("max_new_tokens_eval", 32))
    out_dir = Path(args.out_root) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"seed_{args.seed}_test.jsonl"
    if out.exists():
        out.unlink()
    print(f"[internvl] N={len(ds)} model={args.model}", flush=True)
    gen = dict(max_new_tokens=mnt, do_sample=False)
    t0 = time.time()
    for i in range(len(ds)):
        s = ds[i]
        try:
            pv = load_image(s.image, max_num=6).to(torch.bfloat16).cuda()
            resp = model.chat(tok, pv, "<image>\n" + s.prompt, gen)
        except Exception as e:
            resp = ""
        append_jsonl({"method": args.method, "seed": args.seed, "dataset": s.dataset,
                      "task_type": s.task_type, "sample_id": s.sample_id, "prompt": s.prompt,
                      "answer": s.answer, "prediction": str(resp).strip(), "confidence": None}, out)
        if i % 200 == 0:
            print(f"  {i}/{len(ds)} ({(time.time()-t0)/60:.1f} min)", flush=True)
    metrics = aggregate_predictions(read_jsonl(out), store=ont)
    write_json(metrics, out_dir / f"seed_{args.seed}_test_metrics.json")
    print(f"[internvl] done. overall_acc={metrics.get('overall_accuracy',0)*100:.1f}", flush=True)
    for d, m in metrics.get("datasets", {}).items():
        print(f"  {d:16s} acc={m.get('accuracy',0)*100:.1f} f1={m.get('f1',0)*100:.1f}", flush=True)


if __name__ == "__main__":
    main()
