"""Soundness certificate & CCR — METHODOLOGY v2.0.0 §7 (Proposition 1).

Precondition (checked once after stage 1): the compiled geometry EXACTLY
satisfies the T-Box — geometric fidelity, ground/geometry/fidelity.py.
Given that, a projected point x̃ inside B(C) with margin m certifies:
  a:C consistent; a:D entailed ∀ C⊑D (closure); a:D' refuted ∀ D' ⊥ C.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Set

import torch

from ..geometry import boxes
from ..geometry.manifold import ProductManifoldOntology


class Certificate:
    def __init__(self, manifold: ProductManifoldOntology, margin: float = 0.05):
        self.m = manifold
        self.margin = float(margin)

    @torch.no_grad()
    def certify_point(self, x: torch.Tensor, concept_id: int) -> bool:
        """Margin condition for a single (point, asserted-concept) pair."""
        cid = torch.tensor([concept_id], device=x.device)
        cen, off = self.m.cen[cid].float(), self.m.off[cid].float()
        return bool(boxes.margin_membership(x.float(), cen[0], off[0],
                                            self.margin).item())

    @torch.no_grad()
    def certify_generation(self, points: Sequence[torch.Tensor],
                           concept_ids: Sequence[int]) -> bool:
        """A generation is certified iff EVERY concept assertion satisfies
        the margin condition (Eq. 19 numerator condition)."""
        if len(points) == 0:
            return False
        return all(self.certify_point(x, c)
                   for x, c in zip(points, concept_ids))


def ccr(certified_flags: Sequence[bool]) -> float:
    """CCR = certified generations / all generations."""
    n = len(certified_flags)
    return sum(bool(f) for f in certified_flags) / max(n, 1)


def entailed_and_refuted(concept_id: int, sub_closure: Dict[int, Set[int]],
                         disj: Dict[int, Set[int]]):
    """For reporting/tests: the assertions Proposition 1 licenses."""
    entailed = sub_closure.get(concept_id, set())
    refuted: Set[int] = set()
    for anc in entailed | {concept_id}:
        refuted |= disj.get(anc, set())
    return entailed, refuted
