"""VCD — Visual Contrastive Decoding (Leng et al., CVPR 2024), faithful
re-implementation on the Qwen2.5-VL wrapper for Table III/IV baselines.

At each decode step:
  logits = (1+α)·logits(v, x_<t) − α·logits(v', x_<t)
with v' the diffusion-noised image (forward process, t=500 of a linear
1e-4→0.02 schedule over 1000 steps → ᾱ_t ≈ 0.27), and the adaptive
plausibility constraint: candidate tokens must satisfy
  p_θ(y | v, x_<t) ≥ β · max_w p_θ(w | v, x_<t)          (β = 0.1)
Decoding SAMPLES from the contrasted distribution (temperature 1, top-p 1),
matching the official implementation; seeded per run for reproducibility.
α = 1.0, β = 0.1 (paper defaults).
"""
from __future__ import annotations

import os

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
        # decode-sampling seed: harness runs set GROUND_RUN_ID env; fall
        # back to the eval seed env or 0 so runs stay reproducible
        self.seed = int(os.environ.get("GROUND_EVAL_SEED", "0"))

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
        inner = self.model.model          # Qwen2_5_VLModel (owns rope_deltas)
        out_c = self.model(**clean, use_cache=True)
        delta_c = inner.rope_deltas.clone()
        out_n = self.model(**noisy, use_cache=True)
        delta_n = inner.rope_deltas.clone()
        past_c, past_n = out_c.past_key_values, out_n.past_key_values
        len_c = clean["input_ids"].shape[1]
        len_n = noisy["input_ids"].shape[1]
        lc, ln = out_c.logits[:, -1], out_n.logits[:, -1]
        eos = self.tok.eos_token_id
        ids = []
        # Official VCD (CVPR'24) SAMPLES from the contrasted distribution
        # (temperature 1, top-p 1). Greedy argmax on the contrast
        # degenerates on long-form output (repetition loops, off-manifold
        # tokens) and unfairly cripples the baseline — see
        # HARNESS_CHANGELOG 2026-09-09.
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed)
        for _ in range(max_new_tokens):
            probs_c = torch.softmax(lc.float(), -1)
            cutoff = self.beta * probs_c.max()
            contrast = (1 + self.alpha) * lc.float() - self.alpha * ln.float()
            contrast = contrast.masked_fill(probs_c < cutoff,
                                            float("-inf"))
            dist = torch.softmax(contrast, -1)
            nxt = int(torch.multinomial(dist[0], 1, generator=gen))
            if nxt == eos:
                break
            ids.append(nxt)
            step = torch.tensor([[nxt]], device=self.device)
            # mrope: without cache_position the model would place every
            # decode step at position 0 (delta falls back to zeros) — and
            # rope_deltas is shared model state, so restore each stream's
            # own delta before its forward (the two prefills overwrote it)
            inner.rope_deltas = delta_c
            out_c = self.model(
                input_ids=step, past_key_values=past_c, use_cache=True,
                cache_position=torch.tensor([len_c], device=self.device))
            inner.rope_deltas = delta_n
            out_n = self.model(
                input_ids=step, past_key_values=past_n, use_cache=True,
                cache_position=torch.tensor([len_n], device=self.device))
            len_c += 1
            len_n += 1
            past_c, past_n = out_c.past_key_values, out_n.past_key_values
            lc, ln = out_c.logits[:, -1], out_n.logits[:, -1]
        return self.tok.decode(ids, skip_special_tokens=True).strip()
