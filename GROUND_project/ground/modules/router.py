"""Concept routing — METHODOLOGY v2.0.0 Eq. (8).

r_t = softmax_{top-k}( W_r h_t / tau_r ): sparse distribution over the
ontology vocabulary; only the k retained entries are ever materialized.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class ConceptRouter(nn.Module):
    def __init__(self, hidden_size: int, n_concepts: int, top_k: int = 8,
                 tau: float = 1.0):
        super().__init__()
        self.proj = nn.Linear(hidden_size, n_concepts, bias=False)
        self.top_k = int(top_k)
        self.tau = float(tau)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """h: [..., H] → (ids [..., k], weights [..., k]) with weights
        renormalized over the retained entries (softmax_{top-k})."""
        # decoder streams arrive bf16; routing math stays fp32
        logits = self.proj(h.float()) / self.tau
        k = min(self.top_k, logits.shape[-1])
        vals, ids = torch.topk(logits, k=k, dim=-1)
        return ids, torch.softmax(vals, dim=-1)

    @torch.no_grad()
    def entropy(self, h: torch.Tensor) -> torch.Tensor:
        """Router diagnostic: entropy of the top-k weights (collapse check)."""
        _, w = self.forward(h)
        return -(w * (w.clamp_min(1e-9)).log()).sum(-1)
