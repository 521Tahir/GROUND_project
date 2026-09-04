#!/usr/bin/env python3
"""diagnose_modules.py — Steps 1-6 of Ablation-instruction.txt.

Checks whether OMP, AGCA, CRD, LoRA genuinely participate in the forward graph.
Reports:
  - activation norm, parameter norm, gradient norm, contribution magnitude per module
  - delta_hidden for OMP (||hidden_after - hidden_before||)
  - delta_attn for AGCA  (||attn_after - attn_before||)
  - CRD: confirms it is inference-only (no training loss wired)
  - LoRA: trainable param count + all trainable param names
"""
from __future__ import annotations
import argparse, gc, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except ImportError:
    pass

try:
    import peft.utils.save_and_load as _psl
    _psl._maybe_shard_state_dict_for_tp = lambda *a, **kw: None
except Exception:
    pass

import torch
import torch.nn.functional as F
from peft import PeftModel

from ground.config import load_yaml
from ground.ontology import OntologyStore
from ground.vlm import load_processor
from ground.vlm_v2 import build_ground_v2_model, build_crd_processor_v2
from ground.data import GroundCollator
from ground.modules import CRDLogitsProcessor


CKPT_ROOT = Path("/ceph_data/tahirahmad/GROUND/checkpoints")
OUTDIR = Path("outputs/diagnosis")


def _norm(t):
    if t is None:
        return float("nan")
    return float(t.float().norm())


def _pnorm(m):
    try:
        return float(sum(p.float().norm() ** 2 for p in m.parameters()) ** 0.5)
    except Exception:
        return float("nan")


def _gnorm(m):
    try:
        gs = [p.grad.float().norm() ** 2 for p in m.parameters() if p.grad is not None]
        return float(sum(gs) ** 0.5) if gs else 0.0
    except Exception:
        return float("nan")


def _load_model(cfg, ont, proc, seed, device):
    emb_path = Path(cfg.get("concept_embeddings_path", ""))
    concept_emb = None
    if emb_path.exists():
        raw = torch.load(emb_path, map_location="cpu")
        concept_emb = raw["embeddings"] if isinstance(raw, dict) else raw

    model = build_ground_v2_model(cfg, ont, proc, concept_embeddings=concept_emb)
    ckpt_dir = CKPT_ROOT / f"improved_s{seed}"
    adapter_pt = ckpt_dir / "ground_v2_adapter.pt"
    if adapter_pt.exists():
        model.load_ground(adapter_pt, strict=False)
        print(f"  Loaded adapter: {adapter_pt}")
    lora_dir = ckpt_dir / "lora"
    if lora_dir.exists():
        model.base_model = PeftModel.from_pretrained(model.base_model, str(lora_dir))
        print(f"  Loaded LoRA: {lora_dir}")
    model = model.to(device).eval()
    return model, concept_emb


def step1_param_norms(model, report):
    """Step 1: parameter norms for OMP, AGCA, CRD (none), LoRA."""
    print("\n=== Step 1: Parameter norms ===")
    modules = {
        "OMP (adapter)":      model.adapter,
        "AGCA":               model.agca,
        "CRD (logits proc.)": None,          # no trainable params
        "LoRA (base_model)":  model.base_model,
        "layer_gates":        model.layer_gates,
        "agca_gate":          model.agca_gate,
        "adapter_logit_scale": model.adapter_logit_scale,
    }
    for name, m in modules.items():
        if m is None:
            pn = float("nan")
        elif isinstance(m, torch.Tensor):
            pn = float(m.float().norm())
        else:
            pn = _pnorm(m)
        print(f"  {name:35s}  param_norm = {pn:.6f}")
        report[f"param_norm/{name}"] = pn

    # Specifically check zero-init projections
    print("\n  [OMP] back.weight norm:",  float(model.adapter.omp.back.weight.float().norm()))
    print("  [OMP] gate.weight norm:",   float(model.adapter.omp.gate.weight.float().norm()))
    if model.agca is not None:
        print("  [AGCA] out.weight norm:", float(model.agca.out.weight.float().norm()))
    print(f"  [Scale] adapter_logit_scale = {float(model.adapter_logit_scale):.6f}")
    print(f"  [Gate]  agca_gate = {float(model.agca_gate):.6f} -> tanh={float(model.agca_gate.tanh()):.6f}")
    print(f"  [Layer gates] min={float(model.layer_gates.min()):.4f} max={float(model.layer_gates.max()):.4f}")
    report["omp_back_weight_norm"] = float(model.adapter.omp.back.weight.float().norm())
    report["adapter_logit_scale"] = float(model.adapter_logit_scale)
    report["agca_gate"] = float(model.agca_gate)
    if model.agca is not None:
        report["agca_out_weight_norm"] = float(model.agca.out.weight.float().norm())


def step2_gradient_norms(model, batch, device, report):
    """Step 2: gradient norms after backward."""
    print("\n=== Step 2: Gradient norms (after backward on one batch) ===")
    model.train()
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()
    inp = {k: v.to(device) if torch.is_tensor(v) else v
           for k, v in batch.items()
           if k not in {"meta"}}
    # Need labels to compute loss
    if "labels" not in inp:
        inp["labels"] = inp.get("input_ids", None)
        if inp["labels"] is not None:
            inp["labels"] = inp["labels"].clone()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(**inp)
    if out.loss is not None:
        out.loss.backward()
    else:
        out.logits.mean().backward()
    model.eval()

    modules = {
        "OMP (adapter)":    model.adapter,
        "AGCA":             model.agca,
        "layer_gates":      None,  # tensor
        "agca_gate":        None,
        "adapter_logit_scale": None,
    }
    for name, m in modules.items():
        if m is None:
            # check tensor params
            if name == "layer_gates":
                g = model.layer_gates.grad
                gn = float(g.float().norm()) if g is not None else 0.0
            elif name == "agca_gate":
                g = model.agca_gate.grad
                gn = float(g.float().norm()) if g is not None else 0.0
            elif name == "adapter_logit_scale":
                g = model.adapter_logit_scale.grad
                gn = float(g.float().norm()) if g is not None else 0.0
            else:
                gn = float("nan")
        else:
            gn = _gnorm(m)
        flag = "  [DEAD - no gradient!]" if gn == 0.0 else ""
        print(f"  {name:35s}  grad_norm = {gn:.6f}{flag}")
        report[f"grad_norm/{name}"] = gn

    # Check LoRA grad norms
    lora_gnorms = {}
    for name, p in model.base_model.named_parameters():
        if "lora_" in name and p.grad is not None:
            lora_gnorms[name] = float(p.grad.float().norm())
    if lora_gnorms:
        total = float(sum(v**2 for v in lora_gnorms.values())**0.5)
        print(f"  {'LoRA weights (total grad norm)':35s}  grad_norm = {total:.6f}")
        report["grad_norm/LoRA_total"] = total
    else:
        print(f"  {'LoRA weights':35s}  grad_norm = 0.0  [DEAD - no gradient!]")
        report["grad_norm/LoRA_total"] = 0.0


def step3_omp_delta(model, batch, device, report):
    """Step 3: measure delta_hidden = ||h_after_omp - h_before||."""
    print("\n=== Step 3: OMP delta_hidden ===")
    deltas = []
    hook_handles = []

    def capture_hook(module, inputs, output):
        hs_in  = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
        hs_out = output[0] if isinstance(output, tuple) else output
        if hs_in.shape == hs_out.shape:
            d = (hs_out - hs_in).float().norm(dim=-1)
            deltas.append(float(d.mean()))

    # Temporarily patch OMP hook to also record delta
    before_hidden = {}
    after_hidden  = {}

    # Measure at each decoder layer that OMP hooks into
    if model._decoder_layers is not None:
        for gi, li in enumerate(model._omp_target):
            h = model._decoder_layers[li].register_forward_hook(capture_hook)
            hook_handles.append(h)

    model.eval()
    with torch.no_grad():
        inp = {k: v.to(device) if torch.is_tensor(v) else v
               for k, v in batch.items()
               if k not in {"labels", "meta"}}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Run without OMP
            for h in model._omp_handles:
                h.remove()
            out_no_omp = model.base_model(**inp, output_hidden_states=True, return_dict=True)
            h_no_omp = out_no_omp.hidden_states[-1]

            # Re-register OMP hooks
            new_handles = []
            if model._decoder_layers is not None:
                for gi, li in enumerate(model._omp_target):
                    handle = model._decoder_layers[li].register_forward_hook(model._make_omp_hook(gi))
                    new_handles.append(handle)
            model._omp_handles = new_handles

            out_with_omp = model(**inp)
            h_with_omp = out_with_omp.hidden_states[-1] if out_with_omp.hidden_states else None

    for h in hook_handles:
        h.remove()

    if h_with_omp is not None:
        delta = (h_with_omp - h_no_omp).float()
        mean_delta = float(delta.norm(dim=-1).mean())
        std_delta  = float(delta.norm(dim=-1).std())
        print(f"  OMP delta_hidden mean = {mean_delta:.6f}  std = {std_delta:.6f}")
        if mean_delta < 1e-4:
            print("  [WARN] OMP delta_hidden ≈ 0 — OMP is NOT modifying hidden states!")
            print("  [FIX]  Redesign: hidden = LayerNorm(hidden + alpha * ont_emb)")
        report["omp_delta_hidden_mean"] = mean_delta
        report["omp_delta_hidden_std"]  = std_delta
    else:
        print("  [SKIP] Could not capture hidden states")
        report["omp_delta_hidden_mean"] = float("nan")

    # Also check adapter_logit_scale contribution
    scale = float(model.adapter_logit_scale.detach())
    print(f"  adapter_logit_scale = {scale:.6f}  (logit delta multiplier)")
    if abs(scale) < 1e-4:
        print("  [WARN] adapter_logit_scale ≈ 0 — logit delta from OMP is suppressed to zero!")
    report["adapter_logit_scale_val"] = scale


def step4_agca_delta(model, batch, device, report):
    """Step 4: measure delta_attn = ||attn_after - attn_before||."""
    print("\n=== Step 4: AGCA delta_attn ===")
    if model.agca is None:
        print("  [SKIP] AGCA disabled in config")
        report["agca_delta_attn_mean"] = float("nan")
        return

    model.eval()
    with torch.no_grad():
        inp = {k: v.to(device) if torch.is_tensor(v) else v
               for k, v in batch.items()
               if k not in {"labels", "meta"}}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inp)
        hs = out.hidden_states[-1] if out.hidden_states else None

        if hs is None:
            print("  [SKIP] No hidden states")
            report["agca_delta_attn_mean"] = float("nan")
            return

        # Compute AGCA output directly
        input_ids = inp.get("input_ids")
        vis_mask = (input_ids == model.agca_image_token_id) if input_ids is not None else None
        if vis_mask is None or not vis_mask.any():
            print("  [SKIP] No visual tokens found")
            report["agca_delta_attn_mean"] = float("nan")
            return

        # Run _apply_agca and measure its output norm
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, aux = model.adapter(hs)
        agca_delta = model._apply_agca(hs, aux, input_ids)
        gate_val = float(model.agca_gate.tanh())
        effective_delta = gate_val * agca_delta.float()

        mean_delta = float(effective_delta.norm(dim=-1).mean())
        std_delta  = float(effective_delta.norm(dim=-1).std())
        print(f"  AGCA delta_attn mean = {mean_delta:.6f}  std = {std_delta:.6f}")
        print(f"  agca_gate = {float(model.agca_gate):.4f} -> tanh = {gate_val:.4f}")
        print(f"  AGCA out.weight norm = {float(model.agca.out.weight.float().norm()):.6f}")
        if mean_delta < 1e-4:
            print("  [WARN] AGCA delta_attn ≈ 0 — AGCA not modifying attention!")
            print("  [FIX]  Use multiplicative compat matrix + remove zero-init on out")
        report["agca_delta_attn_mean"] = mean_delta
        report["agca_delta_attn_std"]  = std_delta
        report["agca_gate_val"] = gate_val
        report["agca_out_weight_norm"] = float(model.agca.out.weight.float().norm())


def step5_crd_check(model, report):
    """Step 5: verify CRD wiring in forward()."""
    print("\n=== Step 5: CRD training wiring ===")
    crd_lambda = getattr(model, "_crd_lambda", None)
    print(f"  model._crd_lambda = {crd_lambda}")
    has_viol  = hasattr(model, "_viol_matrix") and model._viol_matrix is not None
    has_t2c   = hasattr(model, "_token_to_concept") and model._token_to_concept is not None
    print(f"  CRD violation matrix registered: {has_viol}")
    print(f"  CRD token_to_concept registered: {has_t2c}")

    # Inspect forward() source to see if L_crd is used
    import inspect
    src = inspect.getsource(model.forward)
    has_crd_in_forward = "_crd_lambda" in src and "L_crd" in src
    print(f"  L_crd loss present in forward(): {has_crd_in_forward}")
    if not has_crd_in_forward:
        print("  [WARN] CRD training loss is NOT wired into forward()!")
        print("         lambda_crd=0.30 in config is stored but never applied.")
        print("  [FIX]  Implement L_crd = KL(p_model, p_constrained) in forward()")
    report["crd_lambda"] = crd_lambda
    report["crd_in_forward"] = has_crd_in_forward
    report["crd_viol_matrix_registered"] = has_viol


def step6_lora_check(model, report):
    """Step 6: verify LoRA trainable parameters."""
    print("\n=== Step 6: LoRA parameter verification ===")
    trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    total = sum(n for _, n in trainable)
    print(f"  Total trainable parameters: {total:,}")
    report["trainable_params_total"] = total

    expected_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]
    lora_names = [n for n, _ in trainable if "lora_" in n]
    print(f"  LoRA parameter tensors: {len(lora_names)}")
    for exp in expected_modules:
        has = any(exp in n for n in lora_names)
        mark = "✓" if has else "✗ MISSING"
        print(f"    {exp:15s}: {mark}")
        report[f"lora_has_{exp}"] = has

    # Sample 5 LoRA param names
    print("  Sample LoRA param names:")
    for n in lora_names[:5]:
        print(f"    {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu",  type=int, default=0)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    device = f"cuda:{args.gpu}"
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print(f"[Diagnose] Loading model seed={args.seed} on {device}")
    cfg  = load_yaml("configs/ground_v2_improved.yaml")
    proc = load_processor(cfg["model"]["backbone_name"])
    ont  = OntologyStore.load(cfg["ontology_path"])
    coll = GroundCollator(proc, model_type="qwen2_5_vl", train=True, max_length=512)

    model, concept_emb = _load_model(cfg, ont, proc, args.seed, device)

    # Build one batch from POPE
    from datasets import load_dataset
    from ground.data import VQASample, _ensure_image
    pope_ds = load_dataset("lmms-lab/POPE", split="test", cache_dir="data/cache")
    pope_rows = list(pope_ds.select(range(8)))
    samples = []
    for row in pope_rows:
        samples.append(VQASample(
            dataset="pope", task_type="yes_no",
            image=_ensure_image(row.get("image")),
            prompt=f"{str(row.get('question', row.get('text', ''))).strip()}\nAnswer yes or no.",
            answer=str(row.get("answer", "yes")).strip().lower(),
        ))
    batch = coll(samples)

    report = {}

    # Steps 1-6
    step1_param_norms(model, report)
    step2_gradient_norms(model, batch, device, report)
    step3_omp_delta(model, batch, device, report)
    step4_agca_delta(model, batch, device, report)
    step5_crd_check(model, report)
    step6_lora_check(model, report)

    # Summary
    print("\n=== DIAGNOSIS SUMMARY ===")
    problems = []
    if report.get("omp_back_weight_norm", 1.0) < 1e-3:
        problems.append("OMP back.weight ≈ 0 → zero logit contribution")
    if abs(report.get("adapter_logit_scale_val", 1.0)) < 1e-3:
        problems.append("adapter_logit_scale ≈ 0 → OMP logit delta suppressed")
    if report.get("omp_delta_hidden_mean", 1.0) < 1e-4:
        problems.append("OMP delta_hidden ≈ 0 → OMP not modifying hidden states")
    if report.get("agca_out_weight_norm", 1.0) < 1e-3:
        problems.append("AGCA out.weight ≈ 0 → AGCA produces zero output")
    if report.get("agca_delta_attn_mean", 1.0) < 1e-4:
        problems.append("AGCA delta_attn ≈ 0 → AGCA not modifying attention")
    if not report.get("crd_in_forward", True):
        problems.append("CRD training loss NOT in forward() — lambda_crd wired but unused")
    if report.get("grad_norm/adapter_logit_scale", 1.0) == 0.0:
        problems.append("adapter_logit_scale has no gradient → OMP logit path dead")
    if report.get("grad_norm/LoRA_total", 1.0) == 0.0:
        problems.append("LoRA has no gradient → LoRA not training")

    if problems:
        print("PROBLEMS FOUND:")
        for p in problems:
            print(f"  ✗ {p}")
    else:
        print("All modules appear to be contributing normally.")

    out_path = OUTDIR / f"diagnosis_s{args.seed}.json"
    json.dump(report, open(out_path, "w"), indent=2)
    print(f"\n[Diagnose] Report saved: {out_path}")


if __name__ == "__main__":
    main()
