"""SPIN (Sarkar et al., EMNLP 2025, [18]) — image-guided attention-head
suppression, re-implemented on the Qwen2.5-VL wrapper.

Mechanism (official repo YUECHE77/SPIN, README defaults):
  For each text query token, rank the attention heads of every language
  layer by their attention mass on IMAGE tokens; keep the top
  `routed_heads` fraction intact and scale the remaining heads' outputs
  by `small_num_mask`. Applied to all language layers.
    POPE / short answers : routed_heads=0.8,  small_num_mask=0.1
    CHAIR / captions     : routed_heads=0.95, small_num_mask=0.08
  (task regime chosen by max_new_tokens, matching how the official repo
  parameterizes each evaluation; recorded in HARNESS_CHANGELOG.)

Realized as a custom attention function (registered in transformers'
ALL_ATTENTION_FUNCTIONS) active only on tagged language-model attention
modules — the vision tower keeps its stock implementation.
"""
from __future__ import annotations

import torch

_CTX = {"img_mask": None, "routed": 0.8, "small": 0.1, "on": False}


def _spin_eager(module, query, key, value, attention_mask,
                scaling=None, dropout=0.0, **kwargs):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        eager_attention_forward)
    out, w = eager_attention_forward(module, query, key, value,
                                     attention_mask, scaling=scaling,
                                     dropout=0.0, **kwargs)
    # out: [B, Tq, H, D]; w: [B, H, Tq, K]
    if _CTX["on"] and getattr(module, "_spin", False) and w is not None \
            and _CTX["img_mask"] is not None:
        # suppress only GENERATION rows: the current decode step (Tq==1),
        # or just the final row of the prefill (it produces the first
        # token). Scaling earlier prompt rows corrupts the KV the whole
        # sequence conditions on (observed: garbage output).
        Tq = w.shape[2]
        img = _CTX["img_mask"]
        K = w.shape[-1]
        m = torch.zeros(K, dtype=torch.bool, device=w.device)
        n = min(img.shape[0], K)
        m[:n] = img[:n]
        if m.any():
            mass = w[..., m].sum(-1)                     # [B, H, Tq]
            H = mass.shape[1]
            keep = max(1, int(round(_CTX["routed"] * H)))
            thr = mass.topk(keep, dim=1).values.min(1, keepdim=True).values
            supp = (mass < thr).permute(0, 2, 1).unsqueeze(-1)  # [B,Tq,H,1]
            row_gate = torch.zeros(Tq, dtype=torch.bool, device=w.device)
            row_gate[-1] = True                          # generation row only
            supp = supp & row_gate.view(1, Tq, 1, 1)
            scale = torch.where(supp, torch.full_like(out, _CTX["small"]),
                                torch.ones_like(out))
            out = out * scale
    return out, w


class SpinQwen:
    """Harness-compatible: generate(image, prompt, max_new_tokens)."""

    def __init__(self, device: str = "cuda:0"):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from ..models.wrapper import VLM
        self.base = VLM("qwen2_5_vl_7b", device=device)
        self.model = self.base.model
        self.tok = self.base.tok
        self.processor = self.base.processor
        self.device = device
        ALL_ATTENTION_FUNCTIONS["spin_eager"] = _spin_eager
        lm = self.model.model.language_model
        lm.config._attn_implementation = "spin_eager"
        for layer in lm.layers:
            layer.self_attn._spin = True
        self.image_token_id = int(getattr(self.model.config,
                                          "image_token_id", 151655))

    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        # regime per official repo: QA params for short answers,
        # CHAIR params for caption-length generation
        if max_new_tokens <= 32:
            _CTX["routed"], _CTX["small"] = 0.8, 0.1
        else:
            _CTX["routed"], _CTX["small"] = 0.95, 0.08
        from qwen_vl_utils import process_vision_info
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        imgs, _ = process_vision_info(msgs)
        inputs = self.processor(text=[text], images=imgs, padding=True,
                                return_tensors="pt").to(self.device)
        _CTX["img_mask"] = (inputs["input_ids"][0]
                            == self.image_token_id).to(self.device)
        _CTX["on"] = True
        try:
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                use_cache=True)
        finally:
            _CTX["on"] = False
            _CTX["img_mask"] = None
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip()
