"""VTI — Visual and Textual Intervention (Liu et al., ICLR 2025, "Reducing hallucinations in
vision-language models via latent space steering"; code shengliu66/VTI, LLaVA) ported to the
frozen Qwen2.5-VL-7B backbone for E38 (reviewer §7, second representation-steering baseline).

As in the official code (vti_utils/llm_layers.py, icv_utils.py):
  * a steering direction per decoder layer (textual VTI) and per vision block (visual VTI) is
    obtained from paired demonstrations — hidden-state differences between a non-hallucinated and
    a hallucinated version — reduced by rank-1 PCA (+ mean) over the demonstrations;
  * at inference every layer's MLP output x is shifted along its direction with the norm kept:
        x' = normalize( normalize(x) + 0.1 · α · normalize(d_ℓ) ) · ‖x‖      (α_text = α_image = 0.9)
Demonstrations (disclosed; the release does not ship its demo builder): 70 DEV COCO-train images
(never test): textual pairs = (COCO gold caption, the same caption + one sentence asserting an
absent COCO object); visual pairs = (clean image, Gaussian-noised image), as in VCD's distortion.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

CKPT = Path(os.environ.get("GROUND_CKPT", "/ceph_data/tahirahmad/GROUND_v2/checkpoints"))


def text_layers(model):
    for path in ("model.language_model.layers", "model.layers", "language_model.model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("no decoder layers")


def vision_blocks(model):
    for path in ("model.visual.blocks", "visual.blocks", "model.vision_tower.blocks"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("no vision blocks")


def _shift(x, d, alpha):
    if d is None or alpha == 0.0:
        return x
    xf = x.float(); norm = xf.norm(dim=-1, keepdim=True)
    y = F.normalize(F.normalize(xf, dim=-1) + 0.1 * float(alpha) * F.normalize(d.float(), dim=0), dim=-1) * norm
    return y.to(x.dtype)


class VtiQwen:
    """generate(image, prompt, max_new_tokens) → str (harness interface)."""

    def __init__(self, device: str = "cuda:0", directions: Optional[str] = None,
                 alpha_text: float = 0.9, alpha_image: float = 0.9):
        from ..models.wrapper import VLM
        self.base = VLM("qwen2_5_vl_7b", device=device)
        self.model, self.tok, self.processor, self.device = self.base.model, self.base.tok, self.base.processor, device
        path = directions or os.environ.get("GROUND_VTI_DIRECTIONS", str(CKPT / "vti_directions" / "directions.pt"))
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.alpha_text = float(os.environ.get("GROUND_VTI_ALPHA_TEXT", alpha_text))
        self.alpha_image = float(os.environ.get("GROUND_VTI_ALPHA_IMAGE", alpha_image))
        self.d_text = [d.to(device) if d is not None else None for d in blob["text"]]
        self.d_vis = [d.to(device) if d is not None else None for d in blob["vision"]]
        self._h = []
        for i, layer in enumerate(text_layers(self.model)):
            if i < len(self.d_text) and self.d_text[i] is not None:
                self._h.append(layer.mlp.register_forward_hook(lambda m, inp, out, i=i: _shift(out, self.d_text[i], self.alpha_text)))
        for i, blk in enumerate(vision_blocks(self.model)):
            if i < len(self.d_vis) and self.d_vis[i] is not None:
                self._h.append(blk.mlp.register_forward_hook(lambda m, inp, out, i=i: _shift(out, self.d_vis[i], self.alpha_image)))
        print(f"[vti] {path}: {sum(d is not None for d in self.d_text)} text / {sum(d is not None for d in self.d_vis)} vision directions; "
              f"alpha_text {self.alpha_text} alpha_image {self.alpha_image}", flush=True)

    @torch.no_grad()
    def generate(self, image, prompt: str, max_new_tokens: int = 32, logits_processor=None) -> str:
        return self.base.generate(image, prompt, max_new_tokens=max_new_tokens, logits_processor=logits_processor)
