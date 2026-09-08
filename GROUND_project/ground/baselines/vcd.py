"""VCD — Visual Contrastive Decoding (Leng et al., CVPR 2024), faithful
re-implementation on the Qwen2.5-VL wrapper for Table III/IV baselines.

At each decode step:
  logits = (1+α)·logits(v, x_<t) − α·logits(v', x_<t)
with v' the diffusion-noised image (forward process, t=500 of a linear
1e-4→0.02 schedule over 1000 steps → ᾱ_t ≈ 0.27), and the adaptive
plausibility constraint: candidate tokens must satisfy
  p_θ(y | v, x_<t) ≥ β · max_w p_θ(w | v, x_<t)          (β = 0.1)
Greedy over the contrasted logits (deterministic, matching our protocol).
α = 1.0, β = 0.1 (paper defaults).
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def _alpha_bar(t: int = 500, T: int = 1000,
               beta0: float = 1e-4, beta1: float = 0.02) -> float:
    betas = np.linspace(beta0, beta1, T)
    return float(np.prod(1.0 - betas[:t]))


def add_diffusion_noise(image: Image.Image, t: int = 500) -> Image.Image:
    x = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    ab = _alpha_bar(t)
    noise = np.random.default_rng(0).normal(size=x.shape).astype(np.float32)
    xt = np.sqrt(ab) * x + np.sqrt(1.0 - ab) * noise
    xt = np.clip(xt, 0.0, 1.0)
    return Image.fromarray((xt * 255).astype(np.uint8))


class VCDQwen:
    """Harness-compatible: generate(image, prompt, max_new_tokens)."""

    def __init__(self, device: str = "cuda:0", alpha: float = 1.0,
                 beta: float = 0.1, noise_t: int = 500):
        from ..models.wrapper import VLM
        self.base = VLM("qwen2_5_vl_7b", device=device)
        self.model = self.base.model
        self.tok = self.base.tok
        self.processor = self.base.processor
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.noise_t = noise_t

    def _prep(self, image, prompt):
        from qwen_vl_utils import process_vision_info
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        imgs, _ = process_vision_info(msgs)
        return self.processor(text=[text], images=imgs, padding=True,
                              return_tensors="pt").to(self.device)

    @torch.no_grad()
    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        clean = self._prep(image, prompt)
        noisy = self._prep(add_diffusion_noise(image.convert("RGB"),
                                               self.noise_t), prompt)
        out_c = self.model(**clean, use_cache=True)
        out_n = self.model(**noisy, use_cache=True)
        past_c, past_n = out_c.past_key_values, out_n.past_key_values
        lc, ln = out_c.logits[:, -1], out_n.logits[:, -1]
        eos = self.tok.eos_token_id
        ids = []
        for _ in range(max_new_tokens):
            probs_c = torch.softmax(lc.float(), -1)
            cutoff = self.beta * probs_c.max()
            contrast = (1 + self.alpha) * lc.float() - self.alpha * ln.float()
            contrast = contrast.masked_fill(probs_c < cutoff,
                                            float("-inf"))
            nxt = int(contrast.argmax(-1))
            if nxt == eos:
                break
            ids.append(nxt)
            step = torch.tensor([[nxt]], device=self.device)
            out_c = self.model(input_ids=step, past_key_values=past_c,
                               use_cache=True)
            out_n = self.model(input_ids=step, past_key_values=past_n,
                               use_cache=True)
            past_c, past_n = out_c.past_key_values, out_n.past_key_values
            lc, ln = out_c.logits[:, -1], out_n.logits[:, -1]
        return self.tok.decode(ids, skip_special_tokens=True).strip()
