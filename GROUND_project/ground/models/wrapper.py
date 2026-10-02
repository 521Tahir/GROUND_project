"""Backbone wrappers — each model uses ITS OWN chat template (MIGRATION
Step 8: a template mismatch costs points and is silently attributed to the
method).

Supported: qwen2_5_vl_7b, llava_1_5_7b, llava_next_7b, internvl2_5_8b.
InternVL's remote code requires transformers < 4.50; the loader raises a
clear error under newer versions so the runner selects the pinned env
($GROUND_CEPH/envs/tf449).
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Callable, Optional

import torch

MODELS = {
    "qwen2_5_vl_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "llava_1_5_7b": "llava-hf/llava-1.5-7b-hf",
    "llava_next_7b": "llava-hf/llava-v1.6-mistral-7b-hf",
    "internvl2_5_8b": "OpenGVLab/InternVL2_5-8B",
    "mplug_owl3_7b": "mPLUG/mPLUG-Owl3-7B-241101",
}


class VLM:
    """generate(image: PIL, prompt: str, max_new_tokens) → str"""

    def __init__(self, name: str, device: str = "cuda:0",
                 dtype=torch.bfloat16):
        self.name = name
        self.device = device
        self.model_id = MODELS[name]
        self._load(dtype)

    # ------------------------------------------------------------------
    def _load(self, dtype):
        import transformers
        if self.name == "internvl2_5_8b":
            major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
            if (major, minor) >= (4, 50):
                raise RuntimeError(
                    "InternVL2.5 remote code needs transformers<4.50 — run "
                    "under $GROUND_CEPH/envs/tf449/bin/python")
            from transformers import AutoModel, AutoTokenizer
            self.model = AutoModel.from_pretrained(
                self.model_id, torch_dtype=dtype, trust_remote_code=True,
                low_cpu_mem_usage=True).eval().to(self.device)
            self.tok = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True, use_fast=False)
            self.processor = None
            return
        if self.name == "mplug_owl3_7b":
            # remote code imports Qwen2FlashAttention2, removed in tf>=4.48
            # — run under the py3.10 internvl conda env (tf 4.37.2)
            try:
                from transformers.models.qwen2.modeling_qwen2 import (  # noqa: F401
                    Qwen2FlashAttention2)
            except ImportError:
                raise RuntimeError(
                    "mPLUG-Owl3 remote code needs transformers<4.48 — run "
                    "under /home/tahirahmad/miniconda3/envs/internvl/bin/python")
            from transformers import AutoModel, AutoTokenizer
            self.model = AutoModel.from_pretrained(
                self.model_id, attn_implementation="sdpa", torch_dtype=dtype,
                trust_remote_code=True).eval().to(self.device)
            self.tok = AutoTokenizer.from_pretrained(self.model_id,
                                                     trust_remote_code=True)
            self.processor = self.model.init_processor(self.tok)
            return
        if self.name == "qwen2_5_vl_7b":
            from transformers import (AutoProcessor,
                                      Qwen2_5_VLForConditionalGeneration)
            cls = Qwen2_5_VLForConditionalGeneration
        elif self.name == "llava_1_5_7b":
            from transformers import (AutoProcessor,
                                      LlavaForConditionalGeneration)
            cls = LlavaForConditionalGeneration
        else:  # llava_next
            from transformers import (AutoProcessor,
                                      LlavaNextForConditionalGeneration)
            cls = LlavaNextForConditionalGeneration
        from transformers import AutoProcessor
        self.model = cls.from_pretrained(
            self.model_id, dtype=dtype, attn_implementation=os.environ.get("GROUND_ATTN_IMPL", "sdpa"),   # E48: "eager" returns attention weights
            device_map={"": self.device}).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id,
                                                       use_fast=True)
        self.tok = self.processor.tokenizer

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, image, prompt: str, max_new_tokens: int = 32,
                 logits_processor=None) -> str:
        if self.name == "internvl2_5_8b":
            from .internvl_util import load_image_tiles
            pv = load_image_tiles(image).to(torch.bfloat16).to(self.device)
            return str(self.model.chat(
                self.tok, pv, "<image>\n" + prompt,
                dict(max_new_tokens=max_new_tokens, do_sample=False))).strip()
        if self.name == "mplug_owl3_7b":
            msgs = [{"role": "user", "content": "<|image|>" + prompt},
                    {"role": "assistant", "content": ""}]
            inputs = self.processor(msgs, images=[image.convert("RGB")],
                                    videos=None)
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v)
                      for k, v in inputs.items()}
            inputs.update({"tokenizer": self.tok,
                           "max_new_tokens": max_new_tokens,
                           "decode_text": True})
            out = self.model.generate(**inputs)
            return str(out[0]).strip()
        msgs = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt}]}]
        if self.name == "qwen2_5_vl_7b":
            msgs[0]["content"][0] = {"type": "image", "image": image}
            text = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            from qwen_vl_utils import process_vision_info
            imgs, _ = process_vision_info(msgs)
            inputs = self.processor(text=[text], images=imgs, padding=True,
                                    return_tensors="pt").to(self.device)
        else:
            text = self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(images=image.convert("RGB"), text=text,
                                    return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            use_cache=True, logits_processor=logits_processor)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip()
