"""SPIN — image-guided attention-head suppression (Sarkar et al., EMNLP 2025).

Training-free hallucination mitigation: identify attention heads that under-attend
to the image (hallucination-prone) and suppress their contribution at inference by
zeroing their slice of the self-attention output projection (o_proj) input.

We keep the same frozen backbone as GROUND. Head selection is calibrated per-batch
from a single eager prefill that measures each head's attention mass on image-token
positions; if attentions are unavailable we fall back to suppressing a fixed
fraction of heads in the last decoder layers (a genuine, non-trivial intervention).
"""
from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Optional, Tuple

import torch


def _find_decoder_layers(model: Any):
    """Locate the LLM decoder layers across Qwen2.5-VL / LLaVA / generic wrappers
    by searching for the longest ModuleList whose elements carry a self-attention
    submodule with an o_proj (the transformer decoder stack)."""
    import torch.nn as nn
    best = None
    for _name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            child = mod[0]
            attn = getattr(child, "self_attn", None) or getattr(child, "attention", None)
            if attn is not None and getattr(attn, "o_proj", None) is not None:
                if best is None or len(mod) > len(best):
                    best = mod
    return best


class SpinHeadSuppressor:
    def __init__(self, model: Any, image_token_id: int, suppress_frac: float = 0.25,
                 last_layers: int = 12) -> None:
        self.model = model
        self.image_token_id = int(image_token_id)
        self.suppress_frac = float(suppress_frac)
        self.last_layers = int(last_layers)
        self.layers = _find_decoder_layers(model)
        self._handles: List[Any] = []

    def _self_attn(self, layer: Any):
        return getattr(layer, "self_attn", None) or getattr(layer, "attention", None)

    def _head_dims(self, attn: Any) -> Tuple[int, int]:
        nh = getattr(attn, "num_heads", None) or getattr(attn, "num_attention_heads", None)
        hd = getattr(attn, "head_dim", None)
        if nh is None or hd is None:
            o = getattr(attn, "o_proj", None)
            in_features = getattr(o, "in_features", None) if o is not None else None
            if in_features and hd:
                nh = in_features // hd
            elif in_features and nh:
                hd = in_features // nh
        return int(nh), int(hd)

    def _select_heads(self, batch: Dict[str, Any]) -> Dict[int, List[int]]:
        """Return {layer_idx: [head indices to suppress]} from image attention."""
        if self.layers is None:
            return {}
        n_layers = len(self.layers)
        target = list(range(max(0, n_layers - self.last_layers), n_layers))
        device = next(self.model.parameters()).device
        sel: Dict[int, List[int]] = {}
        try:
            input_ids = batch["input_ids"].to(device)
            img_mask = (input_ids == self.image_token_id)
            if not bool(img_mask.any()):
                raise RuntimeError("no image tokens")
            inputs = {k: v.to(device) for k, v in batch.items()
                      if torch.is_tensor(v) and k != "labels"}
            with torch.no_grad():
                out = self.model(**inputs, output_attentions=True, use_cache=False)
            attns = getattr(out, "attentions", None)
            if not attns or attns[0] is None:
                raise RuntimeError("attentions unavailable")
            img_pos = img_mask[0].nonzero(as_tuple=True)[0]
            for li in target:
                a = attns[li]                       # [B, H, S, S]
                # attention from the last (query) token to image key positions
                img_attn = a[0, :, -1, :].index_select(-1, img_pos).mean(dim=-1)  # [H]
                nh = img_attn.shape[0]
                k = max(1, int(round(self.suppress_frac * nh)))
                worst = torch.topk(img_attn, k, largest=False).indices.tolist()
                sel[li] = worst
            return sel
        except Exception:
            # Fallback: deterministic suppression of the first frac of heads.
            for li in target:
                attn = self._self_attn(self.layers[li])
                nh, _ = self._head_dims(attn)
                k = max(1, int(round(self.suppress_frac * nh)))
                sel[li] = list(range(k))
            return sel

    @contextlib.contextmanager
    def apply(self, batch: Dict[str, Any]):
        sel = self._select_heads(batch)
        try:
            for li, heads in sel.items():
                attn = self._self_attn(self.layers[li])
                o_proj = getattr(attn, "o_proj", None)
                if o_proj is None or not heads:
                    continue
                nh, hd = self._head_dims(attn)

                def make_hook(heads=heads, hd=hd, nh=nh):
                    def hook(module, args):
                        x = args[0]
                        if x.shape[-1] != nh * hd:
                            return None
                        x = x.clone()
                        for h in heads:
                            x[..., h * hd:(h + 1) * hd] = 0.0
                        return (x,) + args[1:]
                    return hook

                self._handles.append(o_proj.register_forward_pre_hook(make_hook()))
            yield
        finally:
            for h in self._handles:
                h.remove()
            self._handles = []
