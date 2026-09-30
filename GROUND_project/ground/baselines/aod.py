"""Activation Steering Decoding (ASD, Su et al., ACL 2025; official code: AOD, Hunter-Wrynn/AOD)
ported to the GROUND harness on the SAME frozen Qwen2.5-VL-7B backbone (E38, reviewer §7).

Method (as in the official implementation, src/aod/vlm/intervention.py):
  * a single unit direction v at decoder layer L (default 24) is learned offline by the
    adversarial orthogonal disentangler (consistency probe on the projection, GRL adversary on
    the residual) from hidden states of yes/no questions labelled by the base model's correctness;
  * at every decode step the LAST-position hidden state at layer L is steered
    h ± α (h·v) v (α = 1.0): "−" removes the hallucination component (positive stream),
    "+" amplifies it (negative stream);
  * contrastive decoding  logits_cd = (1+β) logits_pos − β logits_neg (β = 0.5) with the
    adaptive plausibility constraint (tokens with p_pos < 0.1·max p_pos masked to −inf).

Protocol difference (disclosed): the official pipeline trains the direction on an 80/20 split
of each hallucination benchmark's own test set (in-domain). Under the GROUND protocol nothing is
fitted on test data, so the direction is trained on the DEV presence questions
(presence_dev + presence_dev_adv, COCO-train images) — the same DEV data GROUND's fusion uses —
and applied zero-shot to every benchmark (their "utility" protocol).

Implementation: one HF generate() call on a batch of two identical inputs; a forward hook on
layer L steers row 0 with −α and row 1 with +α at the last position (prefill and every step);
a logits processor combines the two rows into the CD logits and forces both rows to emit the
same token, so the two streams stay identical except for the steering. Greedy decoding.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
from transformers import LogitsProcessor, LogitsProcessorList

CKPT = Path(os.environ.get("GROUND_CKPT", "/ceph_data/tahirahmad/GROUND_v2/checkpoints"))


def decoder_layers(model):
    for path in ("model.language_model.layers", "model.layers", "language_model.model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("cannot locate decoder layers")


class _CD(LogitsProcessor):
    def __init__(self, beta: float, apc_alpha: float):
        self.beta, self.apc = float(beta), float(apc_alpha)

    def __call__(self, input_ids, scores):
        pos, neg = scores[0:1].float(), scores[1:2].float()
        cd = (1.0 + self.beta) * pos - self.beta * neg
        p = torch.softmax(pos, dim=-1)
        plausible = p >= self.apc * p.max(dim=-1, keepdim=True).values
        cd = torch.where(plausible, cd, torch.full_like(cd, float("-inf")))
        return torch.cat([cd, cd], dim=0).to(scores.dtype)     # both rows emit the same token


class AodQwen:
    """generate(image, prompt, max_new_tokens) → str (harness interface)."""

    def __init__(self, device: str = "cuda:0", direction_path: Optional[str] = None,
                 alpha: float = 1.0, beta: float = 0.5, apc_alpha: float = 0.1):
        from ..models.wrapper import VLM
        self.base = VLM("qwen2_5_vl_7b", device=device)
        self.model, self.tok, self.processor = self.base.model, self.base.tok, self.base.processor
        self.device = device
        path = direction_path or os.environ.get("GROUND_AOD_DIRECTION", str(CKPT / "aod_direction_L24" / "direction.pt"))
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.layer = int(blob["layer"])
        self.v = torch.nn.functional.normalize(blob["direction"].float().view(-1), dim=0).to(device)
        self.alpha = float(os.environ.get("GROUND_AOD_ALPHA", alpha))
        self.beta = float(os.environ.get("GROUND_AOD_BETA", beta))
        self.apc = float(os.environ.get("GROUND_AOD_APC", apc_alpha))
        layers = decoder_layers(self.model)
        self._h = layers[self.layer - 1].register_forward_hook(self._hook)   # layer index 1-based (hidden_states[L])
        print(f"[aod] direction {path} layer {self.layer} alpha {self.alpha} beta {self.beta} apc {self.apc}", flush=True)

    def _hook(self, module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if hs.shape[0] != 2:
            return output
        v = self.v.to(hs.dtype)
        tok = hs[:, -1, :].float()
        proj = (tok @ self.v).unsqueeze(-1) * self.v.unsqueeze(0)              # [2, H]
        sign = torch.tensor([-self.alpha, self.alpha], device=hs.device).unsqueeze(-1)
        hs = hs.clone(); hs[:, -1, :] = (tok + sign * proj).to(hs.dtype)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

    @torch.no_grad()
    def generate(self, image, prompt: str, max_new_tokens: int = 32, logits_processor=None) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        from qwen_vl_utils import process_vision_info
        imgs, _ = process_vision_info(msgs)
        inputs = self.processor(text=[text, text], images=imgs + imgs, padding=True, return_tensors="pt").to(self.device)
        procs = LogitsProcessorList([_CD(self.beta, self.apc)])
        if logits_processor is not None:
            procs.extend(list(logits_processor))
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  logits_processor=procs, pad_token_id=self.tok.pad_token_id)
        new = out[0, inputs["input_ids"].shape[1]:]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self.tok.decode(new, skip_special_tokens=True).strip()
