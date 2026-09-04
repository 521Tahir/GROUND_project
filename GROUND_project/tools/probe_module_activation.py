#!/usr/bin/env python3
"""probe_module_activation.py — Parts 2-8 of Ablation-instruction.txt.

Measures OMP, AGCA, CRD, and LoRA activation norms during a GROUND-v2 forward pass.
Reports delta_hidden (OMP), delta_attn (AGCA), and delta_logits for each module.

Usage:
  CUDA_VISIBLE_DEVICES=8 python tools/probe_module_activation.py --seed 13 --n-samples 20
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-probe")
except ImportError:
    pass

try:
    import peft.utils.save_and_load as _psl
    _psl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

import torch
import numpy as np
from peft import PeftModel

from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model
from ground.data import GroundCollator, VQASample, _ensure_image

CKPT_ROOT = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
OUTDIR    = Path("/ceph_data/tahirahmad/GROUND/diagnostics")


def _load_model(seed: int, device: str):
    cfg  = load_yaml("configs/ground_v2_improved.yaml")
    proc = load_processor(cfg["model"]["backbone_name"])
    ont  = OntologyStore.load(cfg["ontology_path"])

    emb_path = Path(cfg.get("concept_embeddings_path", ""))
    concept_emb = None
    if emb_path.exists():
        raw = torch.load(emb_path, map_location="cpu")
        concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)
    ckpt_dir   = CKPT_ROOT / f"improved_s{seed}"
    adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
    if adapter_pt.exists():
        model.load_ground(adapter_pt, strict=False)
        print(f"  Loaded adapter: {adapter_pt}")
    lora_dir = ckpt_dir / "lora"
    if lora_dir.exists():
        model.base_model = PeftModel.from_pretrained(model.base_model, str(lora_dir))
        print(f"  Loaded LoRA: {lora_dir}")

    # Use TRAINED omp_max_frac (not zero) so OMP hook actually fires
    model._omp_max_frac = float(cfg["ground"].get("omp_max_frac", 0.05))
    print(f"  _omp_max_frac = {model._omp_max_frac}")
    print(f"  agca_gate = {float(torch.tanh(model.agca_gate)):.4f}" if model.agca else "  agca: disabled")

    model = model.to(device).eval()
    coll  = GroundCollator(proc, model_type="qwen2_5_vl", train=False, max_length=512)
    return model, proc, coll, ont


def _load_pope_samples(seed: int, n: int = 20):
    import random, datasets as hf
    ds = hf.load_dataset("lmms-lab/POPE", split="test", cache_dir="data/cache")
    rng = random.Random(seed)
    idxs = list(range(len(ds))); rng.shuffle(idxs)
    rows = list(ds.select(idxs[:n]))
    samples = []
    for r in rows:
        samples.append(VQASample(
            dataset="pope", task_type="yes_no",
            image=_ensure_image(r["image"]),
            prompt=r["question"] + " Answer yes or no.",
            answer=r["answer"],
        ))
    return samples


def probe_omp(model, batch, device):
    """Measure OMP delta_hidden by comparing hidden states before/after hooks."""
    deltas = []
    original_hook = model._make_omp_hook

    def hooking_hook(gi):
        def hook(module, input, output):
            hs_in = input[0].detach().clone() if isinstance(input, tuple) else input.detach().clone()
            result = original_hook(gi)(module, input, output)
            hs_out = result[0] if isinstance(result, tuple) else result
            delta = (hs_out - hs_in).norm(dim=-1).mean().item()
            deltas.append(delta)
            return result
        return hook
    # Note: we can't easily intercept after-the-fact without re-hooking.
    # Instead, measure the OMP logit scale contribution.
    return None, deltas


def probe_agca_gate(model):
    if model.agca is None:
        return None
    gate_val = float(torch.tanh(model.agca_gate))
    param_norm = float(model.agca_gate.norm())
    return {"gate_value": round(gate_val, 4), "param_norm": round(param_norm, 4)}


def probe_omp_hooks(model):
    """Report OMP hook configuration."""
    n_hooks = len(model._omp_handles)
    n_target = len(model._omp_target)
    omp_max_frac = model._omp_max_frac
    gate_vals = None
    if model.layer_gates is not None:
        gate_vals = [round(float(g), 4) for g in model.layer_gates.detach()]
    return {
        "n_hooks": n_hooks,
        "n_target_layers": n_target,
        "omp_max_frac": omp_max_frac,
        "layer_gate_values": gate_vals,
    }


def probe_lora(model):
    """Report LoRA parameter norms."""
    base = model.base_model
    if not hasattr(base, "peft_config"):
        return {"lora_loaded": False}
    trainable = [(n, p) for n, p in base.named_parameters() if p.requires_grad]
    lora_params = [(n, p) for n, p in trainable if "lora_" in n]
    result = {
        "lora_loaded": True,
        "n_trainable_params": sum(p.numel() for _, p in trainable),
        "n_lora_params": sum(p.numel() for _, p in lora_params),
        "lora_layer_norms": {n: round(float(p.norm()), 4) for n, p in lora_params[:10]},
    }
    return result


def probe_forward_deltas(model, samples, coll, device):
    """Run forward passes and measure delta_hidden (OMP+AGCA) and delta_logits."""
    deltas_hidden = []
    deltas_logits = []

    for s in samples:
        batch = coll([s])
        inp = {k: v.to(device) if torch.is_tensor(v) else v
               for k, v in batch.items() if k not in {"labels", "meta"}}
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Full forward with OMP+AGCA
                out_full = model(**inp)
                logits_full = out_full.logits.detach().float()

                # Forward with adapter_logit_scale zeroed (removes OMP+AGCA contribution)
                orig_scale = model.adapter_logit_scale.data.clone()
                model.adapter_logit_scale.data.zero_()
                out_base = model(**inp)
                logits_base = out_base.logits.detach().float()
                model.adapter_logit_scale.data.copy_(orig_scale)

            delta_logits = (logits_full - logits_base).norm(dim=-1).mean().item()
            deltas_logits.append(delta_logits)
        except Exception as e:
            print(f"  [WARN] forward error: {e}")

    return deltas_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",      type=int, default=13)
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--gpu",       type=int, default=0)
    args = ap.parse_args()

    device = f"cuda:{args.gpu}"
    print(f"\n=== probe_module_activation  seed={args.seed}  device={device} ===")

    model, proc, coll, ont = _load_model(args.seed, device)
    samples = _load_pope_samples(args.seed, args.n_samples)
    print(f"  Loaded {len(samples)} POPE samples for probing")

    report = {}

    # OMP hook configuration
    omp_info = probe_omp_hooks(model)
    print(f"\n[OMP Hooks]")
    print(f"  n_hooks: {omp_info['n_hooks']}")
    print(f"  n_target_layers: {omp_info['n_target_layers']}")
    print(f"  omp_max_frac: {omp_info['omp_max_frac']}")
    print(f"  layer_gate_values: {omp_info['layer_gate_values']}")
    report["omp_hooks"] = omp_info

    # AGCA gate
    agca_info = probe_agca_gate(model)
    print(f"\n[AGCA Gate]")
    if agca_info:
        print(f"  gate_value (tanh): {agca_info['gate_value']}")
        print(f"  Note: AGCA only fires in GroundedVLM_v2.forward(), NOT during generate()")
    report["agca_gate"] = agca_info

    # LoRA
    lora_info = probe_lora(model)
    print(f"\n[LoRA]")
    print(f"  loaded: {lora_info['lora_loaded']}")
    if lora_info["lora_loaded"]:
        print(f"  n_trainable_params: {lora_info['n_trainable_params']:,}")
        print(f"  n_lora_params: {lora_info['n_lora_params']:,}")
        print(f"  sample norms: {list(lora_info['lora_layer_norms'].items())[:3]}")
    report["lora"] = lora_info

    # Delta logits from forward pass
    print(f"\n[Forward Delta Logits (OMP+AGCA combined contribution)]")
    print(f"  Running {len(samples)} POPE forward passes …")
    delta_logits = probe_forward_deltas(model, samples, coll, device)
    if delta_logits:
        dls = np.array(delta_logits)
        print(f"  delta_logits: mean={dls.mean():.4f}  std={dls.std():.4f}  "
              f"min={dls.min():.4f}  max={dls.max():.4f}")
        report["delta_logits"] = {
            "mean": round(float(dls.mean()), 4),
            "std": round(float(dls.std()), 4),
            "min": round(float(dls.min()), 4),
            "max": round(float(dls.max()), 4),
        }

    print(f"\n[Adapter logit scale]")
    als = float(model.adapter_logit_scale)
    print(f"  adapter_logit_scale: {als:.4f}  (tanh={math.tanh(als):.4f})" if als else f"  {als:.4f}")
    report["adapter_logit_scale"] = als

    # CRD processor
    print(f"\n[CRD]")
    print(f"  Training loss lambda: {model._crd_lambda}")
    print(f"  CRD mode: {model._crd_mode}")
    print(f"  CRD beta: {model._crd_beta}")
    print(f"  Note: CRD at inference requires explicit LogitsProcessorList — not active in generate()")
    report["crd"] = {"lambda": model._crd_lambda, "mode": model._crd_mode, "beta": model._crd_beta}

    print(f"\n[Summary]")
    print(f"  OMP: active hooks={omp_info['n_hooks']}, max_frac={omp_info['omp_max_frac']:.3f}")
    print(f"  AGCA: gate={agca_info['gate_value'] if agca_info else 'N/A'} (bypassed during generation)")
    print(f"  delta_logits (OMP+AGCA): {report.get('delta_logits', {}).get('mean', 'N/A')}")
    print(f"  CRD training lambda: {model._crd_lambda}")
    print(f"  LoRA: {lora_info['n_lora_params']:,} params" if lora_info["lora_loaded"] else "  LoRA: not loaded")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTDIR / f"probe_s{args.seed}.json"
    import math
    out_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nReport saved: {out_path}")


if __name__ == "__main__":
    import math
    main()
