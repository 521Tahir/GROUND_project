"""v3.6 Visual-evidence assertion brake (METHODOLOGY §III-H, Eq. 20–21).

Evidence.  LAR's lexical anchor W_anchor[c] (mean LM-head row over concept
c's name tokens) doubles as a logit lens on the VISUAL tokens: at prefill,
for decoder layers L ∈ E (deployed: 24, 27) and every image position v,
    s_v[c]  = <norm(h_v^L), W_anchor[c]>,
    z_v[c]  = (s_v[c] − mean_c s_v) / std_c s_v,            (20)
    e[c]    = mean_L  mean_{top-8 v} z_v[c].
e is computed once per image (one [Tv, N] product per layer) and cached; no
extra forward pass. Measured on POPE (lar2_s0, n=200): AUC 0.79–0.80 on every
split vs 0.58 for the κ-signature signal (scripts/diag/diag_lens_evidence.py).

Brake.  At each decode step, for the top-K candidate tokens t that begin the
name of a PHYSICAL concept (descendant of physical entity / object / whole /
artifact / organism / matter; hubs in MENTION_STOPLIST excluded), let
    ê(t) = max { e[c] : first_tok(c) = t }                    (21a)
    logit[t] −= γ · clamp(τ − ê(t), 0, 2)                     (21b)
so an object name the image does not evidence is suppressed in proportion to
the evidence deficit; evidenced names and non-object tokens are untouched.
Single pass; cost is one small gather per step.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set

import torch
from transformers import LogitsProcessor

PHYSICAL_ROOTS = ("physical entity", "physical object", "object", "whole",
                  "artifact", "organism", "matter", "animal", "food", "plant",
                  "person", "vehicle", "furniture", "container", "structure")


# Roots that are themselves claimable categories ("Is there an animal / a person /
# food in the image?"): existence claims about them are exactly where the
# hierarchy lift (§1′) is the mechanism. Excluded from the caption brake
# (a caption never asserts "physical entity"), included for claims (v4.1.9).
CLAIMABLE_ROOTS = ("animal", "food", "plant", "person", "vehicle", "furniture",
                   "container", "structure")


def physical_mask(tbox, min_name_chars: int = 3,
                  stoplist: Optional[Iterable[str]] = None,
                  claimable_roots: bool = False) -> torch.Tensor:
    """Bool [N]: concepts the brake may act on (claimable_roots=False) or that
    an existence claim may be about (claimable_roots=True)."""
    names = tbox.concepts
    c2i = {c: i for i, c in enumerate(names)}
    roots = {c2i[r] for r in PHYSICAL_ROOTS if r in c2i}
    keep = {c2i[r] for r in CLAIMABLE_ROOTS if r in c2i} if claimable_roots else set()
    anc = tbox.sub_closure()                       # concept -> ancestor ids
    stop = set(stoplist or ())
    m = torch.zeros(len(names), dtype=torch.bool)
    for c in range(len(names)):
        if c in keep:
            m[c] = True; continue
        if c in roots:
            continue                               # roots themselves are not objects
        if len(names[c]) < min_name_chars or names[c] in stop:
            continue
        if roots & anc.get(c, set()):
            m[c] = True
    return m


def first_token_index(first_tok: Sequence[int], mask: torch.Tensor) -> Dict[int, torch.Tensor]:
    """token id -> LongTensor of concept ids (masked) whose name starts with it."""
    buckets: Dict[int, List[int]] = {}
    for c, t in enumerate(first_tok):
        if t >= 0 and bool(mask[c]):
            buckets.setdefault(int(t), []).append(c)
    return {t: torch.tensor(cs, dtype=torch.long) for t, cs in buckets.items()}


@torch.no_grad()
def lens_evidence(hs_by_layer: Sequence[torch.Tensor], vis_mask: torch.Tensor,
                  norm: torch.nn.Module, anchor: torch.Tensor,
                  top: int = 8, chunk: int = 512) -> torch.Tensor:
    """e [N] per Eq. (20). hs_by_layer: list of [T,H] (batch element 0);
    vis_mask [T] bool; anchor [N,H] fp32 on the same device."""
    outs = []
    for hs in hs_by_layer:
        hv = norm(hs[vis_mask]).float()            # [Tv,H]
        if hv.shape[0] == 0:
            continue
        k = min(top, hv.shape[0])
        # chunk over visual tokens to bound the [Tv,N] intermediate
        tops = []
        for i in range(0, hv.shape[0], chunk):
            lg = hv[i:i + chunk] @ anchor.T        # [t,N]
            z = (lg - lg.mean(-1, keepdim=True)) / (lg.std(-1, keepdim=True) + 1e-6)
            tops.append(z)
        z = torch.cat(tops, 0)                     # [Tv,N]
        outs.append(z.topk(k, dim=0).values.mean(0))
    if not outs:
        return None
    return torch.stack(outs, 0).mean(0)            # [N]


class EvidenceBrake(LogitsProcessor):
    """Eq. (21). Reads gm._ctx['vis_evidence'] (set at prefill); no-op when
    absent (text-only prompts, legacy checkpoints)."""

    def __init__(self, gm, tau: float, gamma: float, topk: int = 20):
        self.gm, self.tau, self.gamma, self.topk = gm, float(tau), float(gamma), int(topk)
        self.n_braked = 0

    def __call__(self, input_ids, scores):
        ev = self.gm._ctx.get("vis_evidence")
        idx = getattr(self.gm, "_evidence_index", None)
        if ev is None or not idx or self.gamma <= 0:
            return scores
        cand = scores[0].topk(min(self.topk, scores.shape[-1])).indices.tolist()
        for t in cand:
            cs = idx.get(t)
            if cs is None:
                continue
            e_hat = float(ev[cs.to(ev.device)].max())
            deficit = min(max(self.tau - e_hat, 0.0), 2.0)
            if deficit > 0:
                scores[0, t] = scores[0, t] - self.gamma * deficit
                self.n_braked += 1
        return scores
