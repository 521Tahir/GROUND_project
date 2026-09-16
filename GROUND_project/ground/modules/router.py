"""Concept routing — METHODOLOGY v3.3.0 Eq. (8) / (8′).

Plain mode (v2.0):  r_t = softmax_{top-k}( W_r h_t / tau_r ) with a free
                    N×H projection W_r.
Anchored mode (v3.3, "LAR" — lexically-anchored abstaining router):

    W_r   = W_anchor + A B + (per-concept bias)                      (8′a)
    z_t   = W_r h_t / tau_r ;   s_t = (max_c z_t[c] − mean_c z_t) / std_c z_t
    p_t   = σ( (s_t − b_∅) / tau_a )        route mass / abstain        (8′b)

W_anchor[c] is the mean of the backbone LM-head rows of concept c's name
tokens (logit-lens anchor): at initialization the router already fires for
"dog" on states that are about to emit "dog". It is recomputed from the
backbone at load time and never stored. A[N,r]·B[r,H] is a trainable low-rank
delta (zero at init) and b_∅ a learned null threshold; p_t gates the OMP
write-back, the AGCA text weights and the CRD prefix push, so tokens that name
no concept are left untouched instead of being routed to the nearest hub.

Why: the deployed v2 router (free W_r, 30k classes, no per-position
supervision) was measured to be random — Concept-F1 0.0004, hub concepts
"politeness"/"carbamate" on COCO photos (WORKLOG 2026-09-16). Every module
downstream consumed noise. See DEFICIT_ANALYSIS D7.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn


# v3.5.0/3.5.2: lexicon entries that are never concept mentions/assertions.
# WordNet-derived T-Boxes contain "a", "image", "here", ... as concepts;
# naming them (a) teaches the router to fire on articles/prompt words and
# (b) turns every emitted article into an ontological "assertion". Used for
# router targets (training) and for AssertConfirm (inference). Attributes
# such as colours are NOT listed — they are legitimate assertions.
MENTION_STOPLIST = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "he",
    "she", "they", "we", "you", "i", "me", "us", "them", "one", "ones",
    "some", "any", "all", "each", "many", "much", "few", "more", "most",
    "other", "same", "such", "own", "so", "no", "not", "yes", "as", "at",
    "by", "for", "from", "in", "into", "of", "on", "to", "with", "and",
    "or", "but", "if", "then", "than", "is", "are", "was", "were", "be",
    "been", "being", "has", "have", "had", "do", "does", "did", "can",
    "could", "may", "might", "will", "would", "shall", "should", "must",
    "here", "there", "where", "when", "what", "which", "who", "how", "why",
    "image", "picture", "photo", "photograph", "scene", "view", "shot",
    "thing", "things", "something", "anything", "nothing", "way", "time",
    "present", "set", "kind", "sort", "type", "lot", "lots", "number",
}


@torch.no_grad()
def lexical_anchor(lm_head_weight: torch.Tensor, tokenizer,
                   concept_names: Sequence[str]) -> torch.Tensor:
    """W_anchor [N,H] (fp32, CPU): mean LM-head row over each name's tokens
    (" " + name, no specials). Deterministic given backbone+tokenizer+names."""
    W = lm_head_weight.detach().float().cpu()
    out = torch.zeros(len(concept_names), W.shape[1], dtype=torch.float32)
    for c, nm in enumerate(concept_names):
        ids = tokenizer(" " + nm, add_special_tokens=False)["input_ids"]
        if not ids:
            ids = tokenizer(nm, add_special_tokens=False)["input_ids"] or [0]
        out[c] = W[ids].mean(0)
    return out


class ConceptRouter(nn.Module):
    def __init__(self, hidden_size: int, n_concepts: int, top_k: int = 8,
                 tau: float = 1.0, anchor: Optional[torch.Tensor] = None,
                 rank: int = 64, null_init: float = 4.0, tau_a: float = 0.5):
        super().__init__()
        self.top_k = int(top_k)
        self.tau = float(tau)
        self.anchored = anchor is not None
        self.last_route_p: Optional[torch.Tensor] = None
        if self.anchored:
            assert anchor.shape == (n_concepts, hidden_size)
            # non-persistent: recomputed from the backbone at load (v3.3)
            self.register_buffer("anchor", anchor.float(), persistent=False)
            self.A = nn.Parameter(torch.zeros(n_concepts, rank))
            self.B = nn.Parameter(torch.randn(rank, hidden_size) * 0.02)
            self.bias = nn.Parameter(torch.zeros(n_concepts))
            # b_∅ ≈ typical max-z of ~N gaussian logits → p≈0.5 at init
            self.null_logit = nn.Parameter(torch.tensor(float(null_init)))
            self.tau_a = float(tau_a)
        else:
            self.proj = nn.Linear(hidden_size, n_concepts, bias=False)

    # ------------------------------------------------------------------
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """[..., N] concept logits (fp32)."""
        h = h.float()
        if self.anchored:
            W = self.anchor + self.A @ self.B                       # [N,H]
            return (h @ W.t() + self.bias) / self.tau
        return self.proj(h) / self.tau

    def route_p(self, logits: torch.Tensor) -> torch.Tensor:
        """Eq. (8′b): abstain gate p_t ∈ (0,1) from standardized top-1."""
        top1 = logits.max(dim=-1).values
        s = (top1 - logits.mean(-1)) / (logits.std(-1) + 1e-6)
        return torch.sigmoid((s - self.null_logit) / self.tau_a)

    def forward_p(self, h: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        logits = self.logits(h)
        k = min(self.top_k, logits.shape[-1])
        vals, ids = torch.topk(logits, k=k, dim=-1)
        p = self.route_p(logits) if self.anchored else None
        return ids, torch.softmax(vals, dim=-1), p

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """h: [..., H] → (ids [..., k], weights [..., k]); the abstain gate
        (anchored mode) is left in self.last_route_p for the caller."""
        ids, w, p = self.forward_p(h)
        self.last_route_p = p
        return ids, w

    @torch.no_grad()
    def entropy(self, h: torch.Tensor) -> torch.Tensor:
        """Router diagnostic: entropy of the top-k weights (collapse check)."""
        _, w = self.forward(h)
        return -(w * (w.clamp_min(1e-9)).log()).sum(-1)
