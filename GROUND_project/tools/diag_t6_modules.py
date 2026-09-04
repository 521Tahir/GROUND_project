#!/usr/bin/env python3
"""diag_t6_modules.py — Stage 1-5 module-liveness diagnostics for Table 6.

Loads a trained t6 checkpoint WITH its GROUND modules and measures, on real
held-out samples:
  Stage 1/7: omp_ratio  = ||Δh_omp||/||h||  per hooked layer (post gate+cap)
             agca_ratio = ||Δh_agca||/||h||
  Stage 1:   CRD activation rate (fraction of samples whose answer-position
             penalty mass is non-zero) and mean penalty magnitude
  Stage 4:   first-token logit KL(full ‖ w/o module) for OMP / AGCA / CRD

Usage:
  CUDA_VISIBLE_DEVICES=5 python tools/diag_t6_modules.py --seed 13 --n 40
Output: /ceph_data/tahirahmad/GROUND/tables/table6_diagnostics.md (+json)
"""
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))
_spec = importlib.util.spec_from_file_location("tgi", _HERE / "train_ground_improved.py")
tgi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tgi)

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-t6diag")
except ImportError:
    pass

import torch
import torch.nn.functional as F

_CEPH = Path("/ceph_data/tahirahmad/GROUND")
IMG_TOK = 151655


def build(seed, device):
    """Qwen + stage3 merged + t6_full LoRA + trained GROUND modules."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    import glob
    snaps = glob.glob(f"{Path.home()}/.cache/huggingface/hub/"
                      f"models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        snaps[0], dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": device})
    processor = AutoProcessor.from_pretrained(snaps[0], use_fast=True)
    s3 = Path("outputs/ground_v2_trained") / f"seed_{seed}" / "stage_3"
    base = PeftModel.from_pretrained(base, str(s3)).merge_and_unload()
    lora = _CEPH / "checkpoints" / f"t6_full_s{seed}" / "lora"
    base = PeftModel.from_pretrained(base, str(lora))
    base.eval()

    # Modules
    from ground.ontology import OntologyStore
    from ground.modules import (GeometricOntologyPrior, GroundAdapter,
                                AGCALayerV2, ConceptRouter)
    ont = OntologyStore.load("data/ontology/ground_ontology_v2.json")
    H = base.config.hidden_size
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

    blob = torch.load(_CEPH / "checkpoints" / f"t6_full_s{seed}" /
                      "ground_v2_adapter.pt", map_location="cpu")
    prior.load_state_dict(blob["prior"], strict=False)
    adapter.load_state_dict(blob["adapter"], strict=False)
    agca.load_state_dict(blob["agca"], strict=False)
    if "agca_text_router" in blob:
        text_router.load_state_dict(blob["agca_text_router"])
    agca_gate = blob["agca_gate"].to(device)
    layer_gates = blob["layer_gates"].to(device)
    crd_log_beta = blob.get("crd_log_beta")

    from ground.crd_v2 import HybridCRDProcessor
    crd = HybridCRDProcessor.from_ontology(
        processor.tokenizer, ont, beta=4.0, tau=0.8, mode="soft",
        learnable=False, expand_closure=True, min_token_chars=3,
        strict_token_map=True)
    if crd_log_beta is not None:
        crd.log_beta = crd_log_beta

    return base, processor, dict(adapter=adapter, agca=agca,
                                 text_router=text_router, agca_gate=agca_gate,
                                 layer_gates=layer_gates, crd=crd, ont=ont)


class Hooks:
    """OMP + AGCA hooks with per-call instrumentation and on/off switches."""

    def __init__(self, model, mods):
        from ground.spin import _find_decoder_layers
        self.m = mods
        self.omp_on = True
        self.agca_on = True
        self.vis_mask = None
        self.omp_ratios = []
        self.agca_ratios = []
        dec = _find_decoder_layers(model)
        n = len(dec)
        self.handles = []
        for gi, li in enumerate(range(n - 8, n)):
            self.handles.append(dec[li].register_forward_hook(self._omp(gi)))
        self.handles.append(dec[n - 9].register_forward_hook(self._agca()))

    def _omp(self, gi):
        def hook(module, inputs, output):
            if not self.omp_on:
                return output
            hs = output[0] if isinstance(output, tuple) else output
            if hs is None or hs.dim() != 3:
                return output
            try:
                corrected, _ = self.m["adapter"](hs)
                gate = torch.tanh(self.m["layer_gates"][gi]).to(hs.dtype)
                delta = corrected - hs
                hn = hs.norm(dim=-1, keepdim=True)
                dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scale = torch.clamp(0.05 * hn / dn, max=1.0)
                eff = gate * delta * scale
                self.omp_ratios.append(
                    float((eff.norm(dim=-1) / hn.squeeze(-1).clamp_min(1e-6))
                          .mean().item()))
                new_hs = hs + eff
                if not torch.isfinite(new_hs).all():
                    return output
                return ((new_hs,) + tuple(output[1:])
                        if isinstance(output, tuple) else new_hs)
            except Exception:
                return output
        return hook

    def _agca(self):
        def hook(module, inputs, output):
            if not self.agca_on:
                return output
            hs = output[0] if isinstance(output, tuple) else output
            if hs is None or hs.dim() != 3:
                return output
            vm = self.vis_mask
            if vm is None or vm.shape[1] != hs.shape[1]:
                return output
            try:
                delta = torch.zeros_like(hs)
                for b in range(hs.shape[0]):
                    vb = vm[b]
                    if not bool(vb.any()) or bool(vb.all()):
                        continue
                    vis = hs[b:b + 1, vb, :]
                    pooled = hs[b:b + 1, ~vb, :].mean(dim=1, keepdim=True)
                    ids, w, _ = self.m["text_router"](pooled)
                    attended = self.m["agca"](hs[b:b + 1], vis,
                                              ids[:, 0, :], w[:, 0, :])
                    tmask = ~vb
                    delta[b:b + 1, tmask, :] = attended[:, tmask, :].to(delta.dtype)
                if not torch.isfinite(delta).all():
                    return output
                gate = torch.tanh(self.m["agca_gate"]).to(hs.dtype)
                hn = hs.norm(dim=-1, keepdim=True)
                dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scale = torch.clamp(0.05 * hn / dn, max=1.0)
                eff = gate * delta * scale
                self.agca_ratios.append(
                    float((eff.norm(dim=-1) / hn.squeeze(-1).clamp_min(1e-6))
                          .mean().item()))
                new_hs = hs + eff
                if not torch.isfinite(new_hs).all():
                    return output
                return ((new_hs,) + tuple(output[1:])
                        if isinstance(output, tuple) else new_hs)
            except Exception:
                return output
        return hook


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--n", type=int, default=40, help="samples per dataset")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    model, processor, mods = build(args.seed, device)
    hooks = Hooks(model, mods)
    crd = mods["crd"]
    beta = float(crd.beta.item())
    from qwen_vl_utils import process_vision_info

    # Held-out samples (same protocol as eval_t6_heldout)
    sys.path.insert(0, str(_HERE))
    from eval_t6_heldout import load_heldout

    kls = {"omp": [], "agca": [], "crd": []}
    crd_active, crd_mass = [], []

    for ds in ["pope", "scienceqa", "muslr"]:
        raw = load_heldout(ds, args.seed, args.n)
        parser = tgi.GroundTrainDataset.__new__(tgi.GroundTrainDataset)
        samples = [s for r in raw
                   if (s := tgi.GroundTrainDataset._parse(parser, r, ds))]
        for s in samples[:args.n]:
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": s["image"]},
                {"type": "text",  "text":  s["prompt"]},
            ]}]
            text = processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            img_in, _ = process_vision_info(msgs)
            inp = processor(text=[text], images=img_in, padding=True,
                            return_tensors="pt").to("cuda:0")
            hooks.vis_mask = (inp["input_ids"] == IMG_TOK)

            def last_logits():
                out = model(**inp, return_dict=True)
                return out.logits[0, -1, :].float()

            hooks.omp_on, hooks.agca_on = True, True
            lg_full = last_logits()
            hooks.omp_on = False
            lg_no_omp = last_logits()
            hooks.omp_on, hooks.agca_on = True, False
            lg_no_agca = last_logits()
            hooks.agca_on = True

            pen = crd._penalty(inp["input_ids"], lg_full.shape[-1],
                               lg_full.device)[0].to(lg_full.dtype)
            lg_crd = lg_full - beta * pen  # CRD applied
            p_full = F.softmax(lg_crd, dim=-1)   # full system incl CRD
            mass = float((F.softmax(lg_full, -1) * (pen > 0)).sum().item())
            crd_active.append(1 if mass > 1e-4 else 0)
            crd_mass.append(mass)

            def kl(p_ref, lg_b):
                q = F.softmax(lg_b, dim=-1)
                return float((p_ref * (torch.log(p_ref + 1e-10)
                                       - torch.log(q + 1e-10))).sum().item())

            kls["omp"].append(kl(p_full, lg_no_omp - beta * pen))
            kls["agca"].append(kl(p_full, lg_no_agca - beta * pen))
            kls["crd"].append(kl(p_full, lg_full))  # w/o CRD = raw logits

    import statistics as st
    omp_r = st.mean(hooks.omp_ratios) if hooks.omp_ratios else 0.0
    agca_r = st.mean(hooks.agca_ratios) if hooks.agca_ratios else 0.0
    act = 100.0 * st.mean(crd_active)
    res = {
        "seed": args.seed, "n_samples": len(crd_active),
        "omp_ratio_mean": round(omp_r, 4),
        "agca_ratio_mean": round(agca_r, 4),
        "crd_activation_rate_pct": round(act, 1),
        "crd_penalty_mass_mean": round(st.mean(crd_mass), 5),
        "crd_beta": round(beta, 3),
        "logit_KL_omp": round(st.mean(kls["omp"]), 4),
        "logit_KL_agca": round(st.mean(kls["agca"]), 4),
        "logit_KL_crd": round(st.mean(kls["crd"]), 4),
    }
    out = _CEPH / "tables" / f"table6_diagnostics_s{args.seed}.json"
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps(res, indent=2))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
