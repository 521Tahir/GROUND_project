#!/usr/bin/env python
"""Cross-backbone GROUND: apply the evidence-grounded visual-contrastive term
(the proven-active GROUND ingredient) on TOP of a non-Qwen backbone, and compare
plain backbone vs +GROUND on the SAME backbone.

This is the honest "GROUND is backbone-agnostic" experiment: mPLUG-Owl3 / InternVL2.5
are not methods you can re-host on Qwen; instead we apply GROUND's decoding-time
evidence module to THEM and show it improves each.

Phase 1: InternVL2.5 on POPE (yes/no). Single forward per branch (no AR loop needed
for yes/no), clean vs noised-image logits contrasted as in CRD/VCD.
"""
import argparse, sys, time, json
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


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448):
    w, h = image.size
    ar = w / h
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    best, bd = (1, 1), float("inf")
    for r in ratios:
        d = abs(ar - r[0] / r[1])
        if d < bd:
            bd, best = d, r
    tw, th = image_size * best[0], image_size * best[1]
    blocks = best[0] * best[1]
    resized = image.resize((tw, th))
    cols = tw // image_size
    imgs = []
    for i in range(blocks):
        box = ((i % cols) * image_size, (i // cols) * image_size,
               ((i % cols) + 1) * image_size, ((i // cols) + 1) * image_size)
        imgs.append(resized.crop(box))
    if len(imgs) != 1:
        imgs.append(image.resize((image_size, image_size)))
    return imgs


def load_image(image, input_size=448, max_num=6):
    import torch
    tf = build_transform(input_size)
    imgs = dynamic_preprocess(image.convert("RGB"), max_num=max_num, image_size=input_size)
    return torch.stack([tf(im) for im in imgs])


def noise_pixels(pv, strength=0.8):
    import torch
    eps = torch.randn_like(pv)
    a = max(0.0, min(1.0, strength))
    return (1.0 - a) ** 0.5 * pv + a ** 0.5 * eps


@__import__("torch").no_grad()
def internvl_last_logits(model, tok, pv, question, img_ctx_id):
    """Replicate InternVLChatModel.forward to get next-token logits for a single sample.
    Returns logits[vocab] at the final prompt position. Image features from `pv`."""
    import torch, sys
    # the model's modeling module already did `from .conversation import get_conv_template`
    get_conv_template = sys.modules[type(model).__module__].get_conv_template
    template = get_conv_template(model.template)
    template.system_message = model.system_message
    template.append_message(template.roles[0], "<image>\n" + question)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    n_patches = pv.shape[0]
    image_tokens = "<img>" + "<IMG_CONTEXT>" * (model.num_image_token * n_patches) + "</img>"
    query = query.replace("<image>", image_tokens, 1)
    ids = tok(query, return_tensors="pt")
    input_ids = ids["input_ids"].cuda()
    attn = ids["attention_mask"].cuda()
    vit = model.extract_feature(pv)  # [n_patches, num_image_token, C] -> [n_patches*num_image_token, C]
    vit = vit.reshape(-1, vit.shape[-1])
    emb = model.language_model.get_input_embeddings()(input_ids)
    B, N, C = emb.shape
    flat = emb.reshape(B * N, C)
    selected = (input_ids.reshape(B * N) == img_ctx_id)
    flat[selected] = vit.to(flat.dtype)
    emb = flat.reshape(B, N, C)
    out = model.language_model(inputs_embeds=emb, attention_mask=attn)
    return out.logits[0, -1, :].float()


@__import__("torch").no_grad()
def mplug_last_logits(model, processor, tok, pil_image, question, noise_strength=None):
    """Replicate mPLUGOwl3 forward to get next-token logits. If noise_strength is set,
    corrupt pixel_values before the vision encoder (contrastive/uninformative branch)."""
    import torch
    messages = [{"role": "user", "content": "<|image|>\n" + question},
                {"role": "assistant", "content": ""}]
    inputs = processor(messages, images=[pil_image.convert("RGB")], videos=None)
    inputs = inputs.to("cuda")
    pv = inputs["pixel_values"]
    if noise_strength is not None:
        pv = noise_pixels(pv, noise_strength)
    image_embeds = model.forward_image(pv)
    out = model.language_model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        image_embeds=image_embeds,
        media_offset=inputs["media_offset"],
        use_cache=False,
    )
    return out.logits[0, -1, :].float()


@__import__("torch").no_grad()
def qwen_last_logits(model, processor, pil_image, question, noise_strength=None):
    """Qwen2.5-VL next-token logits. Vision injection is internal to the model's forward
    (image_pad tokens), so we just pass processor outputs; noise corrupts pixel_values."""
    import torch
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[pil_image.convert("RGB")], return_tensors="pt").to("cuda")
    if noise_strength is not None and "pixel_values" in inputs:
        inputs["pixel_values"] = noise_pixels(inputs["pixel_values"], noise_strength)
    out = model(**inputs)
    return out.logits[0, -1, :].float()


def yn_token_ids(tok):
    yes, no = [], []
    for t in ["Yes", "yes", " Yes", " yes"]:
        i = tok.convert_tokens_to_ids(t) if hasattr(tok, "convert_tokens_to_ids") else None
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if ids:
            yes.append(ids[0])
    for t in ["No", "no", " No", " no"]:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if ids:
            no.append(ids[0])
    return sorted(set(yes)), sorted(set(no))


def decide_yn(logits, yes_ids, no_ids):
    y = max(logits[i].item() for i in yes_ids)
    n = max(logits[i].item() for i in no_ids)
    return "yes" if y >= n else "no"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/table2_full.yaml")
    ap.add_argument("--backbone", default="internvl2_5", choices=["internvl2_5", "mplug_owl3", "qwen2_5_vl"])
    ap.add_argument("--model", default="")
    ap.add_argument("--dataset", default="pope")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="cap #samples for smoke test (0=all)")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--alpha-grid", default="", help="comma list, e.g. 0,0.25,0.5,1.0 (0=backbone)")
    ap.add_argument("--noise", type=float, default=0.8)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=13, help="seeds the stochastic noised-image branch")
    ap.add_argument("--max-samples", type=int, default=0, help="override config cap to load more POPE")
    ap.add_argument("--pope-category", default="", choices=["", "adversarial", "popular", "random"],
                    help="load POPE directly and filter to this category (carries the subset label build_datasets drops)")
    ap.add_argument("--tune-frac", type=float, default=0.5, help="fraction used as disjoint dev set for alpha selection")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sys.path.insert(0, "src")
    import torch
    torch.manual_seed(args.seed)
    from transformers import AutoModel, AutoTokenizer
    from ground.config import load_yaml
    from ground.data import build_datasets

    # make the model's remote conversation.py importable
    import importlib.util, glob
    snap = glob.glob(f"{Path.home()}/.cache/huggingface/hub/models--{args.model.replace('/','--')}/snapshots/*/")
    if snap:
        sys.path.insert(0, snap[0])

    default_model = {"internvl2_5": "OpenGVLab/InternVL2_5-8B",
                     "mplug_owl3": "mPLUG/mPLUG-Owl3-7B-241101",
                     "qwen2_5_vl": "Qwen/Qwen2.5-VL-7B-Instruct"}[args.backbone]
    args.model = args.model or default_model

    cfg = load_yaml(args.config)
    attn_impl = None
    if args.backbone == "mplug_owl3":
        # mPLUG's remote code targets transformers ~4.37 (the version its original baseline ran
        # under, in the `internvl` env). On newer transformers Qwen2FlashAttention2/Qwen2SdpaAttention
        # were removed; if so, shim them and route all decoder layers through the remote
        # HyperQwen2SdpaAttention (old-style forward). On 4.37 this whole block is a no-op.
        import transformers.models.qwen2.modeling_qwen2 as mq
        needs_shim = not hasattr(mq, "Qwen2FlashAttention2")
        if needs_shim:
            mq.Qwen2FlashAttention2 = mq.Qwen2Attention
            mq.Qwen2SdpaAttention = mq.Qwen2Attention
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            get_class_from_dynamic_module("modeling_mplugowl3.mPLUGOwl3Model", args.model)
            for name, m in list(sys.modules.items()):
                if name.endswith("modeling_hyper_qwen2") and hasattr(m, "QWEN2_ATTENTION_CLASSES"):
                    m.QWEN2_ATTENTION_CLASSES = {k: m.HyperQwen2SdpaAttention for k in m.QWEN2_ATTENTION_CLASSES}
            attn_impl = "sdpa"
    processor = None
    img_ctx_id = None
    if args.backbone == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        # load from the LOCAL snapshot dir so transformers treats it as local and skips the
        # _patch_mistral_regex network call that HF_HUB_OFFLINE blocks.
        _snap = glob.glob(f"{Path.home()}/.cache/huggingface/hub/models--{args.model.replace('/','--')}/snapshots/*/")
        local_path = _snap[0] if _snap else args.model
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            local_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval().cuda()
        processor = AutoProcessor.from_pretrained(local_path)
        tok = processor.tokenizer
    else:
        load_kw = {"attn_implementation": attn_impl} if attn_impl else {}
        model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                          low_cpu_mem_usage=True, **load_kw).eval().cuda()
        if args.backbone == "mplug_owl3":
            for _m in model.modules():  # newer transformers: fill missing _attn_implementation (no-op on 4.37)
                if hasattr(_m, "config") and getattr(_m.config, "_attn_implementation", None) is None:
                    _m.config._attn_implementation = "sdpa"
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
        if args.backbone == "internvl2_5":
            img_ctx_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
            model.img_context_token_id = img_ctx_id
        else:  # mplug_owl3
            processor = model.init_processor(tok)
    yes_ids, no_ids = yn_token_ids(tok)
    print(f"[xbk] backbone={args.backbone} model={args.model} yes_ids={yes_ids} no_ids={no_ids} alpha={args.alpha} noise={args.noise}", flush=True)

    if args.pope_category:
        # load POPE directly so we keep the 'category' subset label and replicate the exact
        # build_prompt yes/no formatting used elsewhere.
        from datasets import load_dataset
        from types import SimpleNamespace
        raw = load_dataset("lmms-lab/POPE", split="test", cache_dir=cfg.get("cache_dir", "data/cache"))
        raw = raw.filter(lambda r: r["category"] == args.pope_category)
        items = [SimpleNamespace(image=r["image"], prompt=f"{r['question']}\nAnswer yes or no.",
                                 answer=str(r["answer"]), sample_id=str(r.get("question_id", i)),
                                 dataset="pope", task_type="yes_no")
                 for i, r in enumerate(raw)]
        if args.max_samples:
            items = items[:args.max_samples]
        print(f"[xbk] N={len(items)} dataset=pope category={args.pope_category}", flush=True)
    else:
        if args.max_samples:
            cfg.setdefault("data", {})["max_eval_samples_per_dataset"] = args.max_samples
            cfg["data"]["max_test_samples_per_dataset"] = args.max_samples
        ds = build_datasets(cfg, split_kind=args.split)
        items = [ds[i] for i in range(len(ds)) if ds[i].dataset == args.dataset]
        if args.limit:
            items = items[:args.limit]
        print(f"[xbk] N={len(items)} dataset={args.dataset}", flush=True)

    grid = [float(x) for x in args.alpha_grid.split(",")] if args.alpha_grid else [args.alpha]
    if 0.0 not in grid:
        grid = [0.0] + grid  # alpha=0 is exactly the backbone
    # cache per-sample yes/no token logits (clean & noisy) so the alpha grid is ~free
    cache = []  # (gold, clean_yes[list], clean_no[list], noisy_yes[list], noisy_no[list])
    t0 = time.time()
    n = 0
    n_err = 0
    t_clean_sum = 0.0   # latency of ONE forward (= backbone)
    t_total_sum = 0.0   # latency of clean+noised (= GROUND/VCD, 2 forwards)
    for s in items:
        gold = str(s.answer).strip().lower()
        gold = "yes" if gold.startswith("y") else "no"
        try:
            if args.backbone == "internvl2_5":
                pv = load_image(s.image, max_num=6).to(torch.bfloat16).cuda()
                torch.cuda.synchronize(); _t0 = time.time()
                clean = internvl_last_logits(model, tok, pv, s.prompt, img_ctx_id)
                torch.cuda.synchronize(); _t1 = time.time()
                noisy = internvl_last_logits(model, tok, noise_pixels(pv, args.noise), s.prompt, img_ctx_id)
                torch.cuda.synchronize(); _t2 = time.time()
                t_clean_sum += _t1 - _t0; t_total_sum += _t2 - _t0
            elif args.backbone == "mplug_owl3":
                torch.cuda.synchronize(); _t0 = time.time()
                clean = mplug_last_logits(model, processor, tok, s.image, s.prompt, noise_strength=None)
                torch.cuda.synchronize(); _t1 = time.time()
                noisy = mplug_last_logits(model, processor, tok, s.image, s.prompt, noise_strength=args.noise)
                torch.cuda.synchronize(); _t2 = time.time()
                t_clean_sum += _t1 - _t0; t_total_sum += _t2 - _t0
            else:  # qwen2_5_vl
                torch.cuda.synchronize(); _t0 = time.time()
                clean = qwen_last_logits(model, processor, s.image, s.prompt, noise_strength=None)
                torch.cuda.synchronize(); _t1 = time.time()
                noisy = qwen_last_logits(model, processor, s.image, s.prompt, noise_strength=args.noise)
                torch.cuda.synchronize(); _t2 = time.time()
                t_clean_sum += _t1 - _t0; t_total_sum += _t2 - _t0
            cy = [clean[i].item() for i in yes_ids]; cn = [clean[i].item() for i in no_ids]
            ny = [noisy[i].item() for i in yes_ids]; nn = [noisy[i].item() for i in no_ids]
            cache.append((gold, cy, cn, ny, nn))
        except Exception as e:
            n_err += 1
            if "out of memory" in str(e).lower():
                raise RuntimeError(f"CUDA OOM on sample {n} — aborting (result would be silently corrupted). Free a GPU and rerun.") from e
            if n_err <= 3:
                print(f"sample {n} error:", repr(e)[:200], flush=True)
            cache.append((gold, None, None, None, None))
        n += 1
        if n % 100 == 0:
            print(f"  {n}/{len(items)} ({(time.time()-t0)/60:.1f}m) cached, errors={n_err}", flush=True)

    def f1(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return 2 * p * r / (p + r) if p + r else 0.0

    def score_alpha(a, idx):
        tp = fp = fn = tn = correct = 0
        for j in idx:
            gold, cy, cn, ny, nn = cache[j]
            if cy is None:
                pred = "no"
            else:
                gy = max((1 + a) * cy[k] - a * ny[k] for k in range(len(cy)))
                gn = max((1 + a) * cn[k] - a * nn[k] for k in range(len(cn)))
                pred = "yes" if gy >= gn else "no"
            correct += (pred == gold)
            if gold == "yes":
                tp += (pred == "yes"); fn += (pred == "no")
            else:
                fp += (pred == "yes"); tn += (pred == "no")
        return {"alpha": a, "acc": 100 * correct / len(idx), "f1": 100 * f1(tp, fp, fn)}

    # Leakage-free protocol: deterministically split into DISJOINT dev/test halves.
    # alpha is selected on DEV (by F1); the reported number is that alpha on TEST.
    import random
    perm = list(range(len(cache)))
    random.Random(0).shuffle(perm)
    cut = int(len(perm) * args.tune_frac)
    dev_idx, test_idx = perm[:cut], perm[cut:]
    galpha = sorted(set(grid))
    dev_rows = [score_alpha(a, dev_idx) for a in galpha]
    test_rows = [score_alpha(a, test_idx) for a in galpha]
    dev_best = max(dev_rows, key=lambda r: r["f1"])["alpha"]
    t_base = next(r for r in test_rows if r["alpha"] == 0.0)
    t_sel = next(r for r in test_rows if r["alpha"] == dev_best)
    for r in test_rows:
        r["delta_f1"] = r["f1"] - t_base["f1"]; r["delta_acc"] = r["acc"] - t_base["acc"]
    res = {"model": args.model, "backbone": args.backbone, "dataset": args.dataset, "seed": args.seed,
           "noise": args.noise, "n_total": len(cache), "n_err": n_err, "n_dev": len(dev_idx), "n_test": len(test_idx),
           "dev_best_alpha": dev_best,
           "backbone_test_acc": t_base["acc"], "backbone_test_f1": t_base["f1"],
           "ground_test_acc": t_sel["acc"], "ground_test_f1": t_sel["f1"],
           "delta_test_acc": t_sel["acc"] - t_base["acc"], "delta_test_f1": t_sel["f1"] - t_base["f1"],
           "dev_grid": dev_rows, "test_grid": test_rows}
    ok = max(1, len(cache) - n_err)
    res["latency_backbone_ms"] = 1000 * t_clean_sum / ok          # one forward = backbone
    res["latency_ground_ms"] = 1000 * t_total_sum / ok            # clean+noised = GROUND/VCD (2 forwards)
    print(f"[xbk] LATENCY  backbone(1fwd)={res['latency_backbone_ms']:.1f}ms/sample  "
          f"GROUND/VCD(2fwd)={res['latency_ground_ms']:.1f}ms/sample  ratio={res['latency_ground_ms']/res['latency_backbone_ms']:.2f}x", flush=True)
    print("[xbk] RESULT:", json.dumps(res, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=2)
        print("[xbk] wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
