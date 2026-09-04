#!/usr/bin/env python3
"""calib_crd.py — CRD mode/β calibration on TRAINING-DOMAIN data.

The proposal specifies a τ-gated hybrid CRD with a calibration stage; the
deployed modular eval used soft mode with the (barely-trained) β≈3.65.
This grid evaluates CRD configs on a validation slice drawn from the
TRAINING block indices (first 3000 of the seed shuffle — the same rows the
model trained on; NEVER the held-out eval pools), so config selection does
not touch test data.

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/calib_crd.py --seed 13 --n 250
"""
from __future__ import annotations
import argparse, importlib.util, json, random, re, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
sys.path.insert(0, str(_HERE))
_spec = importlib.util.spec_from_file_location("tgi", _HERE / "train_ground_improved.py")
tgi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tgi)

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-crdcal")
except ImportError:
    pass

import torch
from eval_t6_modular import build, _State, SoftCRD, IMG_TOK
from transformers import LogitsProcessor

_CEPH = Path("/ceph_data/tahirahmad/GROUND")


class HybridCRD(LogitsProcessor):
    """τ-gated hybrid: hard-mask violating tokens when model is confident,
    soft-penalise otherwise (the proposal's CRD)."""

    def __init__(self, crd, beta: float, tau: float):
        self.crd = crd
        self.beta = float(beta)
        self.tau = float(tau)

    def __call__(self, input_ids, scores):
        try:
            pen = self.crd._penalty(input_ids, scores.shape[-1],
                                    scores.device).to(scores.dtype)
            probs = torch.softmax(scores.float(), dim=-1)
            conf = probs.max(dim=-1).values  # [B]
            out = scores.clone()
            for b in range(scores.shape[0]):
                if float(conf[b]) > self.tau:
                    out[b] = scores[b].masked_fill(pen[b] > 0, -1e9)
                else:
                    out[b] = scores[b] - self.beta * pen[b]
            return out
        except Exception:
            return scores


def load_trainblock(ds_name: str, seed: int, max_n: int) -> list:
    """Validation slice = rows from the TRAINING block (first 3000 shuffle)."""
    import datasets as hf
    LOADERS = {
        "pope":  ("lmms-lab/POPE", "test"),
        "okvqa": ("Multimodal-Fatima/OK-VQA_train", "train"),
        "gqa":   ("vikhyatk/gqa", "val_balanced"),
        "muslr": ("Aiden0526/MuSLR", "train"),
    }
    hf_id, split = LOADERS[ds_name]
    ds = hf.load_dataset(hf_id, split=split)
    rng = random.Random(seed)
    idxs = list(range(len(ds))); rng.shuffle(idxs)
    idxs = sorted(idxs[:min(3000, len(idxs))])[:max_n]
    return list(ds.select(idxs))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--n", type=int, default=250)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    model, processor, crd_proc, _mods = build("full", args.seed, device)
    crd = crd_proc.crd  # underlying HybridCRDProcessor with maps

    CONFIGS = [
        ("none",        None),
        ("soft_b0.5",   SoftCRD.__new__(SoftCRD)),
        ("soft_b1",     SoftCRD.__new__(SoftCRD)),
        ("soft_b2",     SoftCRD.__new__(SoftCRD)),
        ("soft_b3.65",  SoftCRD.__new__(SoftCRD)),
        ("hybrid_t0.8", HybridCRD(crd, beta=3.65, tau=0.8)),
        ("hybrid_t0.6", HybridCRD(crd, beta=3.65, tau=0.6)),
    ]
    for name, proc in CONFIGS:
        if name.startswith("soft"):
            proc.crd = crd
            proc.beta = float(name.split("_b")[1])

    from qwen_vl_utils import process_vision_info

    def norm(t):
        t = str(t).lower().strip()
        t = re.sub(r"[^\w\s]", " ", t)
        return " ".join(t.split())

    def yes_no(t):
        n = norm(t)
        return 1 if n.startswith("yes") or "yes" in n.split() else 0

    def ok(pred, gold, ds):
        if ds == "pope":
            return int(yes_no(pred) == yes_no(gold))
        p, g = norm(pred), norm(gold)
        if not p or not g:
            return 0
        return int(p == g or g in p or p in g)

    # Pre-parse validation samples once
    data = {}
    parser = tgi.GroundTrainDataset.__new__(tgi.GroundTrainDataset)
    for ds in ["pope", "okvqa", "gqa", "muslr"]:
        raw = load_trainblock(ds, args.seed, args.n)
        data[ds] = [s for r in raw
                    if (s := tgi.GroundTrainDataset._parse(parser, r, ds))][:args.n]
        print(f"[{ds}] {len(data[ds])} validation samples (training block)",
              flush=True)

    results = {}
    for name, proc in CONFIGS:
        lp = [proc] if proc is not None else None
        accs = {}
        for ds, samples in data.items():
            cs = []
            t0 = time.time()
            for s in samples:
                try:
                    msgs = [{"role": "user", "content": [
                        {"type": "image", "image": s["image"]},
                        {"type": "text",  "text":  s["prompt"]},
                    ]}]
                    text = processor.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True)
                    img_in, _ = process_vision_info(msgs)
                    inp = processor(text=[text], images=img_in, padding=True,
                                    return_tensors="pt").to("cuda:0")
                    _State.vis_mask = (inp["input_ids"] == IMG_TOK)
                    out = model.generate(**inp, max_new_tokens=24,
                                         do_sample=False, use_cache=True,
                                         logits_processor=lp)
                    pred = processor.tokenizer.decode(
                        out[0, inp["input_ids"].shape[1]:],
                        skip_special_tokens=True).strip()
                except Exception:
                    pred = ""
                cs.append(ok(pred, s["answer"], ds))
            accs[ds] = round(sum(cs) / max(len(cs), 1) * 100, 1)
            print(f"  {name:12s} {ds:8s}: {accs[ds]:.1f}%  "
                  f"({time.time()-t0:.0f}s)", flush=True)
        accs["mean"] = round(sum(accs.values()) / len(accs), 2)
        results[name] = accs
        print(f"{name}: {accs}", flush=True)

    out_p = _CEPH / "ablations" / "t6" / f"crd_calibration_s{args.seed}.json"
    json.dump(results, open(out_p, "w"), indent=2)
    print(f"\n→ {out_p}")
    for name, a in sorted(results.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"  {name:14s} mean={a['mean']}")


if __name__ == "__main__":
    main()
