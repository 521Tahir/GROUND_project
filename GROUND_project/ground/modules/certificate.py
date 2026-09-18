"""Local exact soundness certificate & CCR — METHODOLOGY v3.7 §7 (Prop. 1).

Proposition 1 licenses, for a projected point x̃ asserted as concept C:
  a:C consistent; a:D entailed ∀ C ⊑* D; a:D' refuted ∀ D' ⊥ C (closure) —
but only when the relevant T-Box relations hold EXACTLY in the geometry.
Global fidelity (ground/geometry/fidelity.py) is < 1 in practice, so the
v2 certificate — margin membership in B(C) alone — did not establish the
proposition's precondition (Suggestion.txt §7). The v3.7 certificate checks
the precondition LOCALLY, at the point, for the closure that matters:

  (i)   sat(C): C is satisfiable under the T-Box (no D, E ⊒* C with D ⊥ E);
  (ii)  margin(x̃, C) ≥ m                          (Eq. 19, unchanged);
  (iii) x̃ ∈ B(D) for every D with C ⊑* D          (entailments realised);
  (iv)  x̃ ∉ B(E) for every E ⊥ D, D ∈ {C} ∪ anc(C) (refutations realised).

Without a T-Box the object degrades to the v2 margin-only test (kept for
unit tests of the geometry alone); the evaluation passes the T-Box.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

import torch

from ..geometry import boxes
from ..geometry.manifold import ProductManifoldOntology


class Certificate:
    def __init__(self, manifold: ProductManifoldOntology, margin: float = 0.05,
                 tbox=None):
        self.m = manifold
        self.margin = float(margin)
        self.local = tbox is not None
        self._anc: Dict[int, Set[int]] = {}
        self._disj: Dict[int, Set[int]] = {}
        self._sat: Dict[int, bool] = {}
        self._cache: Dict[int, tuple] = {}
        if self.local:
            self._anc = tbox.sub_closure()
            for a, b in tbox.disj_closed():
                self._disj.setdefault(a, set()).add(b)
                self._disj.setdefault(b, set()).add(a)
            self.n_concepts = len(tbox.concepts)

    # -- closure ---------------------------------------------------------
    def entailed(self, c: int) -> Set[int]:
        return self._anc.get(c, set())

    def refuted(self, c: int) -> Set[int]:
        out: Set[int] = set()
        for d in self.entailed(c) | {c}:
            out |= self._disj.get(d, set())
        return out - {c}

    def satisfiable(self, c: int) -> bool:
        """EL check: C is unsatisfiable iff two of its (reflexive) ancestors
        are declared disjoint."""
        if c not in self._sat:
            up = self.entailed(c) | {c}
            self._sat[c] = not any(
                (self._disj.get(d, set()) & up) for d in up)
        return self._sat[c]

    def _ids(self, c: int):
        if c not in self._cache:
            dev = self.m.cen.device
            ent = torch.tensor(sorted(self.entailed(c)), dtype=torch.long, device=dev)
            ref = torch.tensor(sorted(self.refuted(c)), dtype=torch.long, device=dev)
            self._cache[c] = (ent, ref)
        return self._cache[c]

    # -- certification ---------------------------------------------------
    @torch.no_grad()
    def certify_point(self, x: torch.Tensor, concept_id: int) -> bool:
        """Local exact certificate for one (point, asserted-concept) pair."""
        x = x.float().to(self.m.cen.device)
        cid = torch.tensor([concept_id], device=x.device)
        cen, off = self.m.cen[cid].float(), self.m.off[cid].float()
        if not bool(boxes.margin_membership(x, cen[0], off[0], self.margin)):
            return False
        if not self.local:
            return True
        if not self.satisfiable(concept_id):
            return False
        ent, ref = self._ids(concept_id)
        if ent.numel():
            inside = boxes.margin_membership(
                x.unsqueeze(0), self.m.cen[ent].float(), self.m.off[ent].float(), 0.0)
            if not bool(inside.all()):
                return False                     # an entailment is not realised
        if ref.numel():
            inside = boxes.margin_membership(
                x.unsqueeze(0), self.m.cen[ref].float(), self.m.off[ref].float(), 0.0)
            if bool(inside.any()):
                return False                     # a refuted concept is realised
        return True

    @torch.no_grad()
    def certify_generation(self, points: Sequence[torch.Tensor],
                           concept_ids: Sequence[int]) -> bool:
        """A generation is certified iff EVERY assertion is certified."""
        if len(points) == 0:
            return False
        return all(self.certify_point(x, c) for x, c in zip(points, concept_ids))


def ccr(certified_flags: Sequence[bool]) -> float:
    """CCR_generation = certified generations / all generations."""
    n = len(certified_flags)
    return sum(bool(f) for f in certified_flags) / max(n, 1)


def ccr_assertion(per_assertion_flags: Sequence[Sequence[bool]]) -> float:
    """CCR_assertion = certified assertions / all assertions (pooled over
    generations). With k assertions per generation and per-assertion pass
    probability p, CCR_generation ≈ p^k while CCR_assertion ≈ p — the
    assertion-level number is the informative one (Suggestion.txt §7)."""
    tot = sum(len(f) for f in per_assertion_flags)
    ok = sum(sum(bool(v) for v in f) for f in per_assertion_flags)
    return ok / max(tot, 1)


def entailed_and_refuted(concept_id: int, sub_closure: Dict[int, Set[int]],
                         disj: Dict[int, Set[int]]):
    """For reporting/tests: the assertions Proposition 1 licenses."""
    entailed = sub_closure.get(concept_id, set())
    refuted: Set[int] = set()
    for anc in entailed | {concept_id}:
        refuted |= disj.get(anc, set())
    return entailed, refuted
