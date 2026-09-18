"""Implicit closed disjointness (v4.1.1).

Disj* = {(a, b) : A ⊥ B declared, a ⊑* A, b ⊑* B} has 67 M pairs on T-Box v2.1
(578 k on the broken v2.0), so it can no longer be materialised per process.
The oracle answers the same questions from the 3.7 k declared pairs and each
concept's reflexive ancestor set:

    up(c)          = {c} ∪ {D : c ⊑* D}
    part(c)        = up(c) ∩ P,   P = concepts that occur in a declared pair
    disjoint(a, b) ⇔ ∃ A ∈ part(a), B ∈ part(b) : (A, B) declared
    refuted(c)     = ∪ { below(B) : (A, B) declared, A ∈ up(c) }  (below = descendants ∪ self)

Batched (κ, Eq. 14): D ∈ {0,1}^{N×K} marks part(c) over the K participants and
Adj ∈ {0,1}^{K×K} the declared pairs; disjoint(a, b) = [ (D[a] Adj) · D[b] > 0 ].
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple

import torch


class DisjointOracle:
    def __init__(self, tbox, device=None):
        self.n = len(tbox.concepts)
        self.declared: Set[Tuple[int, int]] = {(min(int(a), int(b)), max(int(a), int(b)))
                                              for a, b in tbox.disj if int(a) != int(b)}
        anc = tbox.sub_closure()
        self.up: Dict[int, Set[int]] = {c: set(anc.get(c, ())) | {c} for c in range(self.n)}
        self.part_ids: List[int] = sorted({x for p in self.declared for x in p})
        self.k = {c: i for i, c in enumerate(self.part_ids)}
        self.K = len(self.part_ids)
        self.partners: Dict[int, Set[int]] = defaultdict(set)      # A -> {B : A ⊥ B declared}
        for a, b in self.declared:
            self.partners[a].add(b); self.partners[b].add(a)
        self.part: Dict[int, List[int]] = {c: [x for x in self.up[c] if x in self.k]
                                           for c in range(self.n)}
        self._below: Optional[Dict[int, Set[int]]] = None
        self._cache: Dict[Tuple[int, int], bool] = {}
        self._D = None; self._Adj = None; self._device = None
        if device is not None:
            self.to(device)

    # -- scalar queries -------------------------------------------------
    def is_disjoint(self, a: int, b: int) -> bool:
        if a == b:
            return False
        key = (a, b) if a < b else (b, a)
        v = self._cache.get(key)
        if v is None:
            pa = self.part.get(a, ()); pb = self.part.get(b, ())
            v = any(B in self.partners[A] for A in pa for B in pb) if pa and pb else False
            self._cache[key] = v
        return v

    def disjoint_with(self, c: int, candidates: Iterable[int]) -> List[int]:
        return [d for d in candidates if self.is_disjoint(c, d)]

    def get(self, c: int, default=None):
        """dict-compat for callers that iterate a small candidate set: returns
        an object whose membership test is is_disjoint(c, ·)."""
        return _Members(self, c)

    def below(self, c: int) -> Set[int]:
        if self._below is None:
            below: Dict[int, Set[int]] = defaultdict(set)
            for a, ups in self.up.items():
                for b in ups:
                    below[b].add(a)
            self._below = below
        return self._below.get(c, set())

    def refuted(self, c: int) -> Set[int]:
        out: Set[int] = set()
        for A in self.up[c]:
            for B in self.partners.get(A, ()):
                out |= self.below(B)
        return out - {c}

    def satisfiable(self, c: int) -> bool:
        up = self.up[c]
        return not any(self.partners.get(A, set()) & up for A in up)

    # -- batched (κ) ------------------------------------------------------
    def to(self, device):
        if self._D is None:
            D = torch.zeros(self.n, self.K, dtype=torch.float16)
            for c, ps in self.part.items():
                for x in ps:
                    D[c, self.k[x]] = 1.0
            Adj = torch.zeros(self.K, self.K, dtype=torch.float16)
            for a, b in self.declared:
                Adj[self.k[a], self.k[b]] = 1.0; Adj[self.k[b], self.k[a]] = 1.0
            self._D, self._Adj = D, Adj
        self._D = self._D.to(device); self._Adj = self._Adj.to(device); self._device = device
        return self

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """1.0 where (a,b) ∈ Disj*, same shape as a."""
        if self._D is None or self._D.device != a.device:
            self.to(a.device)
        Da = self._D[a.reshape(-1)]                         # [B,K]
        Db = self._D[b.reshape(-1)]
        hit = ((Da @ self._Adj) * Db).sum(-1) > 0
        hit = hit & (a.reshape(-1) != b.reshape(-1))
        return hit.float().reshape(a.shape)

    def sample_pairs(self, n: int, gen: Optional[torch.Generator] = None,
                     device=None) -> torch.Tensor:
        """n closed-disjoint pairs: a declared (A,B) then random descendants."""
        decl = list(self.declared)
        idx = torch.randint(0, len(decl), (n,), generator=gen).tolist()
        out = []
        for i in idx:
            A, B = decl[i]
            ba = list(self.below(A)); bb = list(self.below(B))
            a = ba[torch.randint(0, len(ba), (1,), generator=gen).item()]
            b = bb[torch.randint(0, len(bb), (1,), generator=gen).item()]
            out.append((a, b))
        return torch.tensor(out, dtype=torch.long, device=device)

    def __len__(self):
        return len(self.declared)


class _Members:
    __slots__ = ("o", "c")

    def __init__(self, o: DisjointOracle, c: int):
        self.o, self.c = o, c

    def __contains__(self, d) -> bool:
        return self.o.is_disjoint(self.c, int(d))

    def __iter__(self):
        raise TypeError("closed disjoint set is implicit; use disjoint_with(c, candidates)")

    def __and__(self, other):
        return {d for d in other if self.o.is_disjoint(self.c, int(d))}

    def __rand__(self, other):
        return self.__and__(other)

    def __bool__(self):
        return bool(self.o.part.get(self.c))
