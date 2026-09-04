#!/usr/bin/env python3
"""eval_t6_modular.py — Held-out eval with GROUND modules ACTIVE at inference.

Faithful to the research proposal: OMP corrects hidden states, AGCA biases
attention (prefill), CRD reshapes next-token logits during decoding.
Consistent ablation: each variant is evaluated with exactly the module set it
was trained with (t6m checkpoints, raw frozen backbone, no LoRA).

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/eval_t6_modular.py --variant full --seed 13

Outputs:
  /ceph_data/tahirahmad/GROUND/ablations/t6/t6m_{variant}_s{seed}_modular.json
  /ceph_data/tahirahmad/GROUND/ablations/t6/preds_t6m_{variant}_s{seed}_modular.jsonl
"""
from __future__ import annotations
import argparse, glob, importlib.util, json, re, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
sys.path.insert(0, str(_HERE))
_spec = importlib.util.spec_from_file_location("tgi", _HERE / "train_ground_improved.py")
tgi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tgi)

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-t6meval")
except ImportError:
    pass

import torch
from transformers import LogitsProcessor

_CEPH = Path("/ceph_data/tahirahmad/GROUND")
_ABLDIR = _CEPH / "ablations" / "t6"
IMG_TOK = 151655
CAP = 0.30


class _State:
    vis_mask = None


def _capped_add(hs, delta, gate):
    gate = torch.tanh(gate).to(hs.dtype)
    hn = hs.norm(dim=-1, keepdim=True)
    dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(CAP * hn / dn, max=1.0)
    return hs + gate * delta * scale


def install_hooks(model, mods, variant):
    from ground.spin import _find_decoder_layers
    dec = _find_decoder_layers(model)
    n = len(dec)
    handles = []
    if variant != "no_omp":
        for gi, li in enumerate(range(n - 8, n)):
            def omp_hook(module, inputs, output, _gi=gi):
                hs = output[0] if isinstance(output, tuple) else output
                if hs is None or hs.dim() != 3:
                    return output
                try:
                    corrected, _ = mods["adapter"](hs)
                    new_hs = _capped_add(hs, corrected - hs,
                                         mods["layer_gates"][_gi])
                    if not torch.isfinite(new_hs).all():
                        return output
                    return ((new_hs,) + tuple(output[1:])
                            if isinstance(output, tuple) else new_hs)
                except Exception:
                    return output
            handles.append(dec[li].register_forward_hook(omp_hook))
    if variant != "no_agca":
        def agca_hook(module, inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            if hs is None or hs.dim() != 3:
                return output
            vm = _State.vis_mask
            if vm is None or vm.shape[1] != hs.shape[1]:
                return output   # decode steps: prefill-only application
            try:
                delta = torch.zeros_like(hs)
                for b in range(hs.shape[0]):
                    vb = vm[b]
                    if not bool(vb.any()) or bool(vb.all()):
                        continue
                    vis = hs[b:b + 1, vb, :]
                    pooled = hs[b:b + 1, ~vb, :].mean(dim=1, keepdim=True)
                    ids, w, _ = mods["text_router"](pooled)
                    att = mods["agca"](hs[b:b + 1], vis, ids[:, 0, :], w[:, 0, :])
                    tmask = ~vb
                    delta[b:b + 1, tmask, :] = att[:, tmask, :].to(delta.dtype)
                if not torch.isfinite(delta).all():
                    return output
                new_hs = _capped_add(hs, delta, mods["agca_gate"])
                if not torch.isfinite(new_hs).all():
                    return output
                return ((new_hs,) + tuple(output[1:])
                        if isinstance(output, tuple) else new_hs)
            except Exception:
                return output
        handles.append(dec[n - 9].register_forward_hook(agca_hook))
    return handles


class SoftCRD(LogitsProcessor):
    def __init__(self, crd):
        self.crd = crd
        self.beta = float(crd.beta.item())

    def __call__(self, input_ids, scores):
        try:
            pen = self.crd._penalty(input_ids, scores.shape[-1],
                                    scores.device).to(scores.dtype)
            return scores - self.beta * pen
        except Exception:
            return scores


def build(variant, seed, device):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    snaps = glob.glob(f"{Path.home()}/.cache/huggingface/hub/"
                      f"models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        snaps[0], dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": device})
    processor = AutoProcessor.from_pretrained(snaps[0], use_fast=True)
    model.eval()

    from ground.ontology import OntologyStore
    from ground.modules import (GeometricOntologyPrior, GroundAdapter,
                                AGCALayerV2, ConceptRouter)
    ont = OntologyStore.load("data/ontology/ground_ontology_v2.json")
    H = model.config.hidden_size
    prior = GeometricOntologyPrior(num_concepts=len(ont.concepts),
                                   num_roles=max(1, len(ont.roles)),
                                   d_e=64, d_h=64, tau_box=0.5, cone_K=0.1
                                   ).to(device).to(torch.bfloat16)
    adapter = GroundAdapter(H, prior, top_k=8, eta_omp=0.05,
                            multi_step=True, omp_steps=3
                            ).to(device).to(torch.bfloat16)
    agca = AGCALayerV2(H, prior, lambda_agca=0.5, method=1,
                       disjoint_threshold=0.2).to(device).to(torch.bfloat16)
    text_router = ConceptRouter(H, prior.num_concepts, top_k=8
                                ).to(device).to(torch.bfloat16)

    blob = torch.load(_CEPH / "checkpoints" / f"t6m_{variant}_s{seed}" /
                      "ground_modules.pt", map_location="cpu")
    prior.load_state_dict(blob["prior"], strict=False)
    adapter.load_state_dict(blob["adapter"], strict=False)
    agca.load_state_dict(blob["agca"], strict=False)
    text_router.load_state_dict(blob["text_router"])
    if variant in ("eu_only", "hy_only"):
        adapter.omp.geometry_mask = ("euclidean" if variant == "eu_only"
                                     else "hyperbolic")
        print(f"  [geometry] OMP restricted: {adapter.omp.geometry_mask} only",
              flush=True)
    mods = dict(adapter=adapter, agca=agca, text_router=text_router,
                layer_gates=blob["layer_gates"].to(device),
                agca_gate=blob["agca_gate"].to(device))

    crd_proc = None
    if variant != "no_crd":
        from ground.crd_v2 import HybridCRDProcessor
        crd = HybridCRDProcessor.from_ontology(
            processor.tokenizer, ont, beta=4.0, tau=0.8, mode="soft",
            learnable=False, expand_closure=True, min_token_chars=3,
            strict_token_map=True)
        if blob.get("crd_log_beta") is not None:
            crd.log_beta = blob["crd_log_beta"]
        crd_proc = SoftCRD(crd)
        print(f"  CRD at decode (beta={crd_proc.beta:.2f})", flush=True)

    handles = install_hooks(model, mods, variant)
    print(f"  hooks installed: {len(handles)} (variant={variant})", flush=True)
    return model, processor, crd_proc, mods


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["full", "no_omp", "no_agca", "no_crd",
                             "eu_only", "hy_only"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-eval", type=int, default=600)
    ap.add_argument("--datasets", nargs="+",
                    default=["pope", "scienceqa", "muslr"])
    ap.add_argument("--out-suffix", default="modular")
    ap.add_argument("--viol-coverage", type=float, default=1.0,
                    help="Table 7: retain this fraction of violation-matrix "
                         "entries (constraint knowledge), rest zeroed")
    ap.add_argument("--topk", type=int, default=0,
                    help="override OMP concept-router top_k at inference")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    print(f"\n=== modular eval: {args.variant} s{args.seed} "
          f"(cov={args.viol_coverage} topk={args.topk}) ===", flush=True)
    model, processor, crd_proc, mods = build(args.variant, args.seed, device)
    if args.viol_coverage < 1.0 and crd_proc is not None:
        vm = crd_proc.crd.violation_matrix
        nz = (vm > 0).nonzero()
        g = torch.Generator().manual_seed(args.seed)
        keep = torch.rand(nz.shape[0], generator=g) < args.viol_coverage
        drop = nz[~keep]
        vm[drop[:, 0], drop[:, 1]] = 0.0
        print(f"  [coverage] retained {int(keep.sum())}/{nz.shape[0]} "
              f"violation entries ({args.viol_coverage:.0%})", flush=True)
    if args.topk > 0:
        mods["adapter"].omp.router.top_k = args.topk
        print(f"  [topk] OMP router top_k → {args.topk}", flush=True)

    from qwen_vl_utils import process_vision_info
    from eval_t6_heldout import load_heldout

    def norm(t):
        t = str(t).lower().strip()
        t = re.sub(r"[^\w\s]", " ", t)
        return " ".join(t.split())

    def yes_no(t):
        n = norm(t)
        return 1 if n.startswith("yes") or "yes" in n.split() else 0

    _L = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\].:]?\s*$")
    _C = re.compile(r"(?:^|\n)([A-Fa-f])[).\s]+([^\n]+)", re.MULTILINE)

    def resolve(pred, prompt):
        m = _L.match(str(pred))
        if not m:
            return pred
        opts = {om.group(1).upper(): om.group(2).strip()
                for om in _C.finditer(str(prompt))}
        return opts.get(m.group(1).upper(), pred)

    def ok(pred, gold, prompt, ds):
        if ds == "pope":
            return int(yes_no(pred) == yes_no(gold))
        p, g = norm(resolve(pred, prompt)), norm(gold)
        # Empty prediction or unnormalizable gold is never correct: the old
        # `p in g` branch scored empty predictions as hits ('' in g is True),
        # and empty gold made the boolean chain return '' → int('') crash.
        if not p or not g:
            return 0
        return int(p == g or g in p or p in g)

    _ABLDIR.mkdir(parents=True, exist_ok=True)
    preds_path = _ABLDIR / (f"preds_t6m_{args.variant}_s{args.seed}"
                            f"_{args.out_suffix}.jsonl")
    results = {}
    lp = [crd_proc] if crd_proc is not None else None
    with open(preds_path, "w") as fout:
        for ds in args.datasets:
            raw = load_heldout(ds, args.seed, args.max_eval)
            parser = tgi.GroundTrainDataset.__new__(tgi.GroundTrainDataset)
            samples = [s for r in raw
                       if (s := tgi.GroundTrainDataset._parse(parser, r, ds))]
            cs, tp, fp, fn = [], 0, 0, 0
            t0 = time.time()
            for i, s in enumerate(samples):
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
                c = ok(pred, s["answer"], s["prompt"], ds)
                cs.append(c)
                if ds == "pope":
                    py, gy = yes_no(pred), yes_no(s["answer"])
                    if py == 1 and gy == 1: tp += 1
                    elif py == 1 and gy == 0: fp += 1
                    elif py == 0 and gy == 1: fn += 1
                fout.write(json.dumps({
                    "method": f"t6m_{args.variant}", "seed": args.seed,
                    "dataset": ds, "sample_id": i, "prompt": s["prompt"],
                    "answer": s["answer"], "prediction": pred,
                }, ensure_ascii=False) + "\n")
                if (i + 1) % 150 == 0:
                    fout.flush()
                    print(f"    [{ds}] {i+1}/{len(samples)} "
                          f"acc={sum(cs)/len(cs)*100:.1f}% "
                          f"({time.time()-t0:.0f}s)", flush=True)
            acc = sum(cs) / max(len(cs), 1) * 100
            results[ds] = round(acc, 1)
            if ds == "pope":
                pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
                results["pope_f1"] = round(2 * pr * rc / max(pr + rc, 1e-9) * 100, 1)
            print(f"  {ds:12s}: {acc:.1f}%", flush=True)

    res_path = _ABLDIR / f"t6m_{args.variant}_s{args.seed}_{args.out_suffix}.json"
    json.dump({"tag": f"t6m_{args.variant}", "seed": args.seed,
               "protocol": f"modular-heldout-{args.out_suffix}",
               "results": results},
              open(res_path, "w"), indent=2)
    print(f"\nResults → {res_path}\n{results}", flush=True)


if __name__ == "__main__":
    main()
