#!/usr/bin/env python
"""Official-protocol MuSLR evaluation, directly comparable to the MuSLR paper
(arXiv 2509.25851, NeurIPS 2025) leaderboard.

Protocol (matches the paper):
  * Full 1093 instances, one split (the benchmark ships only `train`).
  * Task-II (has 4 choices): 4-way multiple choice -> final answer is a letter A-D.
  * Task-I  (no choices)   : truth evaluation -> final answer is True / False.
    (this release contains only True/False golds, no 'Unknown'.)
  * Metric = FINAL-ANSWER accuracy (the paper's "direct answer match"); reasoning-step
    quality is a separate metric we do not claim here.
  * Chain-of-Thought decoding (paper uses 3-shot CoT; we run zero-shot CoT and also
    a direct-answer mode, each clearly labelled). Honest: zero-shot CoT <= 3-shot CoT.

The leaderboard numbers are ZERO-SHOT / few-shot frontier models (no training on the
1093). So the directly-comparable GROUND settings are TRAINING-FREE (backbone, +CRD).
A LoRA-fine-tuned number is NOT comparable (it would train on the only split) and is
reported, if at all, separately and explicitly flagged as leakage.
"""
import argparse, json, os, re, sys, time
from pathlib import Path

try:
    import setproctitle
    setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

PAPER_LEADERBOARD = [  # (model, overall_acc) -- paper Table 1, 3-shot CoT, final-answer
    ("GPT-4.1", 46.84), ("InternVL3-8B", 45.20), ("Qwen2.5-VL-7B", 41.63),
    ("GPT-4o", 38.93), ("InstructBLIP-Vicuna-13B", 35.59), ("LLaVA-1.5-7B", 35.13),
    ("Claude-3.7-Sonnet", 33.49),
]
DEPTH_BINS = [("2-3", {2, 3}), ("4-5", {4, 5}), ("6-7", {6, 7}), ("8-9", {8, 9})]


def build_samples(cot: bool):
    """Return list of dicts: {sample, task, depth, symbol, domain, gold} where
    `sample` is a ground.data.VQASample with the official prompt."""
    import ast
    from datasets import load_dataset
    from ground.data import VQASample, _ensure_image
    ds = load_dataset("Aiden0526/MuSLR", split="train", cache_dir="data/cache")
    out = []
    cot_mc = ("\nThink step by step, then end your answer with exactly "
              "'Answer: X' where X is one of A, B, C, D.") if cot else \
             "\nAnswer with the single option letter (A, B, C, or D)."
    cot_tf = ("\nThink step by step, then end your answer with exactly "
              "'Answer: True' or 'Answer: False'.") if cot else \
             "\nBased only on the context, answer with exactly one word: True or False."
    for r in ds:
        ctx = str(r.get("full_context", "")).strip()
        q = str(r.get("question", "")).strip()
        choices = None
        c = r.get("choices")
        if isinstance(c, str) and c.strip().startswith("["):
            try:
                parsed = ast.literal_eval(c)
                if isinstance(parsed, (list, tuple)) and len(parsed) > 1:
                    choices = [str(x) for x in parsed]
            except Exception:
                choices = None
        img = _ensure_image(r.get("image"))
        if choices:  # Task-II multiple choice
            # choices already carry "A. ..." prefixes; present verbatim
            body = f"Context:\n{ctx}\n\nQuestion: {q}\nChoices:\n" + "\n".join(choices) + cot_mc
            gold = str(r.get("answer", "")).strip().upper()[:1]  # letter
            task = "II_mc"
        else:  # Task-I truth evaluation
            body = f"Context:\n{ctx}\n\nQuestion: {q}{cot_tf}"
            gold = str(r.get("answer", "")).strip().capitalize()  # True / False
            task = "I_truth"
        out.append({
            "sample": VQASample(dataset="muslr", task_type="symbolic", image=img,
                                prompt=body, answer=gold, choices=choices,
                                sample_id=str(r.get("id"))),
            "task": task, "depth": int(r.get("depth", 0)),
            "symbol": str(r.get("symbol", "")), "domain": str(r.get("domain", "")),
            "gold": gold,
        })
    return out


_ANS_MC = re.compile(r"answer\s*[:\-]?\s*\(?\s*([ABCD])\b", re.I)
_ANY_LET = re.compile(r"\b([ABCD])\b")
_ANS_TF = re.compile(r"answer\s*[:\-]?\s*(true|false)\b", re.I)
_ANY_TF = re.compile(r"\b(true|false)\b", re.I)


def extract_mc(text: str, choices):
    m = list(_ANS_MC.finditer(text))
    if m:
        return m[-1].group(1).upper()
    # fall back: match option text
    if choices:
        low = text.lower()
        hit = None
        for i, ch in enumerate(choices):
            t = re.sub(r"^\s*[A-D][.)]\s*", "", ch).strip().lower()
            if t and t in low:
                if hit is None or len(t) > hit[1]:
                    hit = (chr(ord("A") + i), len(t))
        if hit:
            return hit[0]
    m = list(_ANY_LET.finditer(text))
    return m[-1].group(1).upper() if m else ""


def extract_tf(text: str):
    m = list(_ANS_TF.finditer(text))
    if m:
        return m[-1].group(1).capitalize()
    m = list(_ANY_TF.finditer(text))
    return m[-1].group(1).capitalize() if m else ""


def multiline_generate(model, batch, processor, max_new_tokens):
    """Greedy decode WITHOUT first-line truncation (needed for CoT)."""
    import torch
    device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device)
    attn = batch.get("attention_mask")
    attn = attn.to(device) if attn is not None else None
    tok = getattr(processor, "tokenizer", processor)
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = getattr(tok, "pad_token_id", None) or eos_id or 0
    if hasattr(model, "_acg_fixed_g"):
        model._acg_fixed_g = None
    bsz = input_ids.shape[0]
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    gen = input_ids
    statics = {k: v.to(device) for k, v in batch.items()
               if torch.is_tensor(v) and k not in {"input_ids", "attention_mask", "labels"}}
    for _ in range(max_new_tokens):
        cb = {"input_ids": gen, **statics}
        if attn is not None:
            cb["attention_mask"] = attn
        out = model(**cb)
        nxt = out.logits[:, -1, :].argmax(-1)
        nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
        gen = torch.cat([gen, nxt[:, None]], -1)
        if attn is not None:
            attn = torch.cat([attn, (~finished).long()[:, None]], -1)
        if eos_id is not None:
            finished = finished | (nxt == eos_id)
        if bool(finished.all()):
            break
    new = gen[:, input_ids.shape[-1]:]
    return [t.strip() for t in tok.batch_decode(new, skip_special_tokens=True)]


def hf_generate(model, batch, processor, max_new_tokens, sc=1, temp=0.7, top_p=0.9, do_sample=None):
    """Fast KV-cached generation via model.generate. Returns, per item, a list of `sc`
    decoded strings. do_sample defaults to (sc>1); pass True to sample a single chain."""
    import torch
    device = next(model.parameters()).device
    tok = getattr(processor, "tokenizer", processor)
    inputs = {k: v.to(device) for k, v in batch.items()
              if torch.is_tensor(v) and k != "labels"}
    n = inputs["input_ids"].shape[0]
    gkw = dict(max_new_tokens=max_new_tokens,
               pad_token_id=getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", 0))
    if do_sample is None:
        do_sample = sc > 1
    if do_sample:
        gkw.update(do_sample=True, temperature=temp, top_p=top_p, num_return_sequences=sc)
    else:
        gkw.update(do_sample=False)
    out = model.generate(**inputs, **gkw)
    new = out[:, inputs["input_ids"].shape[1]:]
    texts = tok.batch_decode(new, skip_special_tokens=True)
    # regroup: generate returns n*sc rows in order [item0_s0..item0_s(sc-1), item1_...]
    return [[texts[i * sc + k].strip() for k in range(sc)] for i in range(n)]


def sample_generate(model, batch, processor, max_new_tokens, temp=0.7, top_p=0.9):
    """Temperature/top-p sampled CoT decode (for TTR self-consistency). Like
    multiline_generate but draws from the softmax instead of argmax."""
    import torch
    device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device)
    attn = batch.get("attention_mask")
    attn = attn.to(device) if attn is not None else None
    tok = getattr(processor, "tokenizer", processor)
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = getattr(tok, "pad_token_id", None) or eos_id or 0
    if hasattr(model, "_acg_fixed_g"):
        model._acg_fixed_g = None
    bsz = input_ids.shape[0]
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    gen = input_ids
    statics = {k: v.to(device) for k, v in batch.items()
               if torch.is_tensor(v) and k not in {"input_ids", "attention_mask", "labels"}}
    for _ in range(max_new_tokens):
        cb = {"input_ids": gen, **statics}
        if attn is not None:
            cb["attention_mask"] = attn
        logits = model(**cb).logits[:, -1, :].float() / max(temp, 1e-5)
        probs = torch.softmax(logits, dim=-1)
        # top-p (nucleus) filter
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cdf = sp.cumsum(-1)
        mask = cdf - sp > top_p
        sp = sp.masked_fill(mask, 0.0)
        sp = sp / sp.sum(-1, keepdim=True)
        nxt = si.gather(-1, torch.multinomial(sp, 1)).squeeze(-1)
        nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
        gen = torch.cat([gen, nxt[:, None]], -1)
        if attn is not None:
            attn = torch.cat([attn, (~finished).long()[:, None]], -1)
        if eos_id is not None:
            finished = finished | (nxt == eos_id)
        if bool(finished.all()):
            break
    new = gen[:, input_ids.shape[-1]:]
    return [t.strip() for t in tok.batch_decode(new, skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="qwen2_5_vl", choices=["qwen2_5_vl", "crd_only", "ground", "ground_ft", "ground_ttr"])
    ap.add_argument("--config", default="configs/table2_full.yaml")
    ap.add_argument("--cot", action="store_true", help="zero-shot chain-of-thought")
    ap.add_argument("--sc", type=int, default=1, help="self-consistency: #sampled CoT chains to majority-vote (TTR)")
    ap.add_argument("--temp", type=float, default=0.7, help="sampling temperature for self-consistency")
    ap.add_argument("--do-sample", action="store_true", help="force sampling even at sc=1 (single sampled CoT baseline, no vote)")
    ap.add_argument("--decoder", default="auto", choices=["auto", "custom", "hf"],
                    help="custom = force the multiline_generate greedy loop (for apples-to-apples ablation)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=0, help="0=auto (256 cot / 8 direct)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sys.path.insert(0, "src")
    import torch
    from ground.config import load_yaml
    from ground.ontology import OntologyStore
    from ground.data import GroundCollator
    from ground.vlm import (load_base_model, load_processor, build_ground_model,
                            build_crd_processor)
    from ground.baseline import _load_trained_lora
    from ground.utils import set_seed

    set_seed(args.seed)
    cfg = load_yaml(args.config)
    # Resolve backbone to its LOCAL snapshot dir so transformers treats it as local and skips
    # the _patch_mistral_regex network call that HF_HUB_OFFLINE blocks (transformers>=4.56).
    import glob
    _bn = cfg["model"]["backbone_name"]
    _snap = glob.glob(f"{Path.home()}/.cache/huggingface/hub/models--{_bn.replace('/','--')}/snapshots/*/")
    if _snap:
        cfg["model"]["backbone_name"] = _snap[0]
        print(f"[muslr-official] using local snapshot: {_snap[0]}", flush=True)
    max_new = args.max_new or (256 if args.cot else 8)
    proc = load_processor(cfg["model"]["backbone_name"])
    ont = OntologyStore.load(cfg["ontology_path"])

    # ---- model ----
    crd = None
    if args.method in {"qwen2_5_vl", "ground_ttr"}:
        # ground_ttr = backbone + test-time self-consistency (TTR); modules play no role,
        # so it runs on the plain backbone with sampled CoT + majority vote.
        model = load_base_model(cfg["model"])
        if args.method == "ground_ttr" and args.sc <= 1:
            args.sc = 5
    else:
        model = build_ground_model(cfg, ont, proc)
        if args.method == "ground_ft":  # LEAKAGE: trained on the only split
            ck = Path(cfg["output_dir"]) / "checkpoints" / f"seed_{args.seed}"
            _load_trained_lora(model, ck)
            f = ck / "final" / "ground_adapter.pt"
            if f.exists():
                model.load_ground(f, strict=False)
        if args.method in {"crd_only", "ground", "ground_ft"}:
            crd = build_crd_processor(proc, ont, beta=float(cfg["ground"].get("beta_crd", 4.0)))
        if args.method == "crd_only":  # backbone + CRD only, modules at init (identity)
            with torch.no_grad():
                model.adapter_logit_scale.zero_()
    model = model.to("cuda").eval()

    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=False,
                          max_length=cfg["training"]["max_seq_length"])
    items = build_samples(cot=args.cot)
    if args.nshard > 1:
        items = items[args.shard::args.nshard]
    print(f"[muslr-official] method={args.method} cot={args.cot} sc={args.sc} max_new={max_new} "
          f"N={len(items)} shard={args.shard}/{args.nshard}", flush=True)

    shard_tag = f"_shard{args.shard}of{args.nshard}" if args.nshard > 1 else ""
    out_path = Path(args.out or f"outputs/muslr_official/{args.method}_{'cot' if args.cot else 'direct'}_seed{args.seed}{shard_tag}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    preds = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(items), args.batch):
            chunk = items[i:i + args.batch]
            batch = coll([it["sample"] for it in chunk])
            # Fast KV-cached path for plain-backbone methods (backbone CoT and TTR self-consistency).
            # --decoder custom forces the multiline_generate greedy loop instead (apples-to-apples ablation).
            if args.method in {"qwen2_5_vl", "ground_ttr"} and args.cot and args.decoder != "custom":
                from collections import Counter
                torch.manual_seed(args.seed * 1000 + i)
                per_item = hf_generate(model, batch, proc, max_new, sc=args.sc, temp=args.temp,
                                       do_sample=(args.do_sample or args.sc > 1))
                for it, chains in zip(chunk, per_item):
                    vs = []
                    for txt in chains:
                        p = extract_mc(txt, it["sample"].choices) if it["task"] == "II_mc" else extract_tf(txt)
                        if p:
                            vs.append(p)
                    pred = Counter(vs).most_common(1)[0][0] if vs else ""
                    ok = int(pred == it["gold"])
                    rec = {"sample_id": it["sample"].sample_id, "task": it["task"],
                           "depth": it["depth"], "symbol": it["symbol"], "domain": it["domain"],
                           "gold": it["gold"], "pred": pred, "correct": ok}
                    if args.sc > 1:
                        rec["votes"] = vs
                    preds.append(rec)
                continue
            if args.cot:
                texts = multiline_generate(model, batch, proc, max_new)
            else:
                from ground.vlm import greedy_generate
                texts, _ = greedy_generate(model, batch, proc, max_new_tokens=max_new,
                                           logits_processor=crd)
            for it, txt in zip(chunk, texts):
                if it["task"] == "II_mc":
                    pred = extract_mc(txt, it["sample"].choices)
                else:
                    pred = extract_tf(txt)
                ok = int(pred == it["gold"])
                rec = {"sample_id": it["sample"].sample_id, "task": it["task"],
                       "depth": it["depth"], "symbol": it["symbol"], "domain": it["domain"],
                       "gold": it["gold"], "pred": pred, "raw": txt[:400], "correct": ok}
                preds.append(rec)
            if (i // args.batch) % 10 == 0:
                acc = 100 * sum(p["correct"] for p in preds) / len(preds)
                print(f"  {len(preds)}/{len(items)} running_acc={acc:.1f} "
                      f"({(time.time()-t0)/60:.1f} min)", flush=True)

    with open(out_path, "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    score(preds, args.method, args.cot, out_path)


def score(preds, method, cot, out_path):
    def acc(sub):
        return (100 * sum(p["correct"] for p in sub) / len(sub)) if sub else float("nan"), len(sub)
    overall = acc(preds)
    by_task = {t: acc([p for p in preds if p["task"] == t]) for t in ("I_truth", "II_mc")}
    by_depth = {lbl: acc([p for p in preds if p["depth"] in s]) for lbl, s in DEPTH_BINS}
    res = {"method": method, "protocol": ("zero-shot CoT" if cot else "zero-shot direct"),
           "overall_acc": overall[0], "n": overall[1],
           "by_task": {k: v[0] for k, v in by_task.items()},
           "by_task_n": {k: v[1] for k, v in by_task.items()},
           "by_depth": {k: v[0] for k, v in by_depth.items()}}
    Path(str(out_path).replace(".jsonl", "_metrics.json")).write_text(json.dumps(res, indent=2))
    print("\n===== MuSLR OFFICIAL =====")
    print(f"method={method} protocol={res['protocol']}  OVERALL={overall[0]:.2f}  (N={overall[1]})")
    print(f"  Task-I (True/False): {by_task['I_truth'][0]:.2f} (n={by_task['I_truth'][1]})")
    print(f"  Task-II (4-way MC) : {by_task['II_mc'][0]:.2f} (n={by_task['II_mc'][1]})")
    print("  by depth:", {k: f"{v[0]:.1f}" for k, v in by_depth.items()})
    print("\n  paper leaderboard (3-shot CoT, final-answer acc):")
    for m, a in PAPER_LEADERBOARD:
        tag = "  <-- our backbone" if m == "Qwen2.5-VL-7B" else ""
        print(f"    {m:24s} {a:5.2f}{tag}")


if __name__ == "__main__":
    main()
