"""SPIN (Sarkar et al., EMNLP 2025, [18]) — image-guided attention-head
suppression, re-implemented on the Qwen2.5-VL wrapper.

Mechanism (official repo YUECHE77/SPIN, README defaults):
  For each text query token, rank the attention heads of every language
  layer by their attention mass on IMAGE tokens; keep the top
  `routed_heads` fraction intact and scale the remaining heads' outputs
  by `small_num_mask`. Applied to all language layers.
  Settings = the paper's Qwen2.5-VL (7B) configuration (Sarkar et al.,
  arXiv:2505.16411v2, Appendix Tables 12/13; adopted 2026-09-19 — the
  earlier Qwen-VL-Chat defaults, layers 0-20 / routed 0.7 / mask 0.08,
  over-suppressed Qwen2.5-VL):
    CHAIR, MMHal, MMMU: layers 1-16, r = 0.02 heads suppressed (routed 0.98),
                        alpha = 0.0
    POPE:               layers 1-20, r = 0.02, alpha = 0.001
  Env overrides: GROUND_SPIN_LAYERS (int, default 16), GROUND_SPIN_ROUTED
  (default 0.98), GROUND_SPIN_SMALL (default 0.0).

Realized as a custom attention function (registered in transformers'
ALL_ATTENTION_FUNCTIONS) active only on tagged language-model attention
modules — the vision tower keeps its stock implementation.
"""
from __future__ import annotations

import torch

_CTX = {"img_mask": None, "routed": 0.8, "small": 0.1, "on": False}


def _spin_eager(module, query, key, value, attention_mask,
                scaling=None, dropout=0.0, **kwargs):
    """Official SPIN gating (attentionSPIN.py), ported: rank heads by the
    PRE-softmax attention logits of the LAST query row summed over the
    image-token range, std-normalize, softmax-gate, keep top-k heads at 1
    and scale the rest by small_num_mask; multiply per-head outputs
    before o_proj. Earlier prefill rows are never scaled (official
    behavior: mask=1 for all rows but the last)."""
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        repeat_kv)
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    B, H, Tq, K = (query.shape[0], query.shape[1], query.shape[2],
                   key_states.shape[2])
    if Tq > 1:
        # eager materializes [B,H,Tq,K] — 69 GB at T≈11k (native-res
        # AMBER images). Compute the OUTPUT via memory-efficient SDPA and
        # only the LAST row's weights explicitly (that row is all the
        # gating needs).
        am4 = attention_mask[:, :, :, :K] if attention_mask is not None \
            else None
        if am4 is None:
            # 2026-09-20 fix: for a custom attention name transformers passes
            # NO mask for an unpadded sequence (it expects the callee to be
            # causal). SDPA without is_causal then attends to the future during
            # prefill — this produced degenerate generations ("You are ```python"
            # captions, POPE F1 ~74). Build the explicit causal additive mask.
            neg = torch.finfo(query.dtype).min
            causal = torch.ones(Tq, K, dtype=torch.bool, device=query.device).tril(
                diagonal=K - Tq)
            am4 = torch.zeros(1, 1, Tq, K, dtype=query.dtype, device=query.device)
            am4 = am4.masked_fill(~causal, neg)
        # chunk over query rows: with a float mask SDPA can fall back to
        # the math backend and materialize [B,H,Tq,K] in its softmax
        # (27 GB at T≈11k, observed). 1024-row chunks keep it exact and
        # bounded.
        chunks = []
        CH = 1024
        for lo in range(0, Tq, CH):
            hi = min(lo + CH, Tq)
            amc = am4[:, :, lo:hi, :] if am4 is not None else None
            chunks.append(torch.nn.functional.scaled_dot_product_attention(
                query[:, :, lo:hi, :], key_states, value_states,
                attn_mask=amc, scale=scaling))
        out_sdpa = torch.cat(chunks, dim=2)
        aw_last = torch.matmul(query[:, :, -1:, :],
                               key_states.transpose(2, 3)) * scaling
        if am4 is not None:
            aw_last = aw_last + am4[:, :, -1:, :]
        p_last = torch.softmax(aw_last, dim=-1,
                               dtype=torch.float32).to(query.dtype)
        out = out_sdpa.transpose(1, 2).contiguous()      # [B,Tq,H,D]
        if _CTX["on"] and getattr(module, "_spin", False) \
                and _CTX["img_mask"] is not None:
            img = _CTX["img_mask"]
            sel = torch.zeros(K, dtype=torch.bool, device=query.device)
            n = min(img.shape[0], K)
            sel[:n] = img[:n]
            if sel.any():
                scores = aw_last[:, :, 0, :][..., sel].sum(-1)   # [B,H]
                std = scores.std(dim=1, keepdim=True).clamp_min(1e-6)
                gates = torch.softmax(scores / std, dim=1)
                keep = max(1, int(round(_CTX["routed"] * H)))
                idx = torch.topk(gates, k=keep, dim=1).indices
                mask = torch.full((B, H), _CTX["small"],
                                  dtype=query.dtype, device=query.device)
                mask.scatter_(1, idx, 1.0)
                out[:, -1, :, :] = out[:, -1, :, :] * mask.unsqueeze(-1)
        return out, p_last
    aw = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        aw = aw + attention_mask[:, :, :, : key_states.shape[-2]]
        aw = torch.max(aw, torch.tensor(torch.finfo(aw.dtype).min,
                                        device=aw.device))
    mask = None
    if _CTX["on"] and getattr(module, "_spin", False) \
            and _CTX["img_mask"] is not None:
        img = _CTX["img_mask"]
        sel = torch.zeros(K, dtype=torch.bool, device=aw.device)
        n = min(img.shape[0], K)
        sel[:n] = img[:n]
        if sel.any():
            scores = aw[:, :, -1, :][..., sel].sum(-1)   # [B, H] pre-softmax
            std = scores.std(dim=1, keepdim=True).clamp_min(1e-6)
            gates = torch.softmax(scores / std, dim=1)
            keep = max(1, int(round(_CTX["routed"] * H)))
            idx = torch.topk(gates, k=keep, dim=1).indices
            mask = torch.full((B, H), _CTX["small"], dtype=query.dtype,
                              device=aw.device)
            mask.scatter_(1, idx, 1.0)
    p = torch.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(p, value_states)                  # [B, H, Tq, D]
    out = out.transpose(1, 2).contiguous()               # [B, Tq, H, D]
    if mask is not None:
        out[:, -1, :, :] = out[:, -1, :, :] * mask.unsqueeze(-1)
    return out, p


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
        # Register under a CUSTOM name, not "eager": the Qwen text
        # attention hardcodes `eager_attention_forward` whenever
        # config=="eager" and NEVER consults the registry (verified in
        # modeling_qwen2_5_vl), so overriding "eager" was dead code —
        # SPIN's suppression never ran and long sequences OOMed on the
        # unchunked original. A name != "eager" resolves via
        # ALL_ATTENTION_FUNCTIONS to _spin_eager (which chunks for T>1),
        # while transformers still builds the eager 4D causal mask for an
        # unrecognized impl, so causality is preserved.
        ALL_ATTENTION_FUNCTIONS["spin"] = _spin_eager
        lm = self.model.model.language_model
        lm.config._attn_implementation = "spin"
        # vision tower stays on its own efficient SDPA path
        if hasattr(self.model.model, "visual"):
            self.model.model.visual.config._attn_implementation = "sdpa"
        import os as _os
        n_layers = int(_os.environ.get("GROUND_SPIN_LAYERS", 16))   # paper: 1-16 (CHAIR), 1-20 (POPE)
        for li, layer in enumerate(lm.layers):
            layer.self_attn._spin = li < n_layers
        self.image_token_id = int(getattr(self.model.config,
                                          "image_token_id", 151655))

    def arm(self, inputs):
        """Enable SPIN gating for a plain forward pass on `inputs` (used by
        ground/eval/calibrate.py, which reads first-token logits); pair with
        disarm()."""
        import os as _os
        _CTX["routed"] = float(_os.environ.get("GROUND_SPIN_ROUTED", 0.98))
        _CTX["small"] = float(_os.environ.get("GROUND_SPIN_SMALL", 0.0))
        _CTX["img_mask"] = (inputs["input_ids"][0]
                            == self.image_token_id).to(self.device)
        _CTX["on"] = True

    def disarm(self):
        _CTX["on"] = False
        _CTX["img_mask"] = None

    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        import os as _os
        _CTX["routed"] = float(_os.environ.get("GROUND_SPIN_ROUTED", 0.98))   # r = 0.02
        _CTX["small"] = float(_os.environ.get("GROUND_SPIN_SMALL", 0.0))      # alpha = 0.0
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
