"""Independent EL⊥ reasoner (v4.0, ADR-005 gate (e)).

A rule-based saturation over the normalised axioms — deliberately a different
algorithm from `TBox.sub_closure` / `TBox.disj_closed` (DFS closures), so the
certificate's entailed / refuted sets can be checked against an independent
derivation. Completion rules for EL⊥ with atomic concepts (existentials are
kept only through their role-successor subsumption, which is all the
certificate consumes):

  R1  A ⊑ B, B ⊑ C            ⊢ A ⊑ C
  R2  A ⊑ B, A ⊑ C, B ⊓ C ⊑ ⊥ ⊢ A ⊑ ⊥
  R3  A ⊑ ⊥                   ⊢ A ⊑ X   for every X   (bottom is universal)
  R4  A ⊑ B, B ⊓ C ⊑ ⊥        ⊢ A ⊓ C ⊑ ⊥
  R5  A ⊑ ∃r.B, B ⊑ ⊥         ⊢ A ⊑ ⊥

Pure Python; ~1 s on the deployed 30k-concept / 32k-axiom T-Box.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

BOTTOM = -1


class ELReasoner:
    def __init__(self, n_concepts: int, sub: Iterable[Tuple[int, int]],
                 disj: Iterable[Tuple[int, int]],
                 role_ax: Iterable[Tuple[int, int, int]] = ()):
        self.n = int(n_concepts)
        self.sup: Dict[int, Set[int]] = defaultdict(set)     # A -> {B : A ⊑ B} (reflexive)
        self.declared_disj: Set[Tuple[int, int]] = set()
        self.role_succ: Dict[int, Set[int]] = defaultdict(set)  # A -> {B : A ⊑ ∃r.B}
        for a, b in sub:
            self.sup[int(a)].add(int(b))
        for a, b in disj:
            a, b = int(a), int(b)
            self.declared_disj.add((min(a, b), max(a, b)))
        for a, r, b in role_ax:
            self.role_succ[int(a)].add(int(b))
        for c in range(self.n):
            self.sup[c].add(c)
        self.unsat: Set[int] = set()
        self._saturate()

    # -- saturation ---------------------------------------------------
    def _saturate(self):
        changed = True
        while changed:
            changed = False
            # R1: transitive closure step
            for a in list(self.sup):
                new = set()
                for b in self.sup[a]:
                    new |= self.sup.get(b, set())
                if not new <= self.sup[a]:
                    self.sup[a] |= new; changed = True
            # R2 / R4: disjointness → unsatisfiable
            for a in list(self.sup):
                if a in self.unsat:
                    continue
                ups = self.sup[a]
                for (x, y) in self.declared_disj:
                    if x in ups and y in ups:
                        self.unsat.add(a); changed = True; break
            # R5: existential into unsatisfiable filler
            for a, succ in self.role_succ.items():
                if a not in self.unsat and any(b in self.unsat for b in succ):
                    self.unsat.add(a); changed = True
            # R3: ⊥ ⊑ everything — propagate unsat to all subclasses
            for a in list(self.sup):
                if a not in self.unsat and any(b in self.unsat for b in self.sup[a]):
                    self.unsat.add(a); changed = True

    # -- queries -------------------------------------------------------
    def satisfiable(self, c: int) -> bool:
        return c not in self.unsat

    def entailed(self, c: int) -> Set[int]:
        """{D : C ⊑ D} minus C itself (proper ancestors); ∅ if C ⊑ ⊥."""
        if c in self.unsat:
            return set()
        return self.sup.get(c, set()) - {c}

    def refuted(self, c: int) -> Set[int]:
        """{E : C ⊓ E ⊑ ⊥ derivable} for satisfiable C: E is refuted iff some
        ancestor of C is declared disjoint with some ancestor of E, i.e. E lies
        below a concept declared disjoint with an ancestor of C (R4 through
        the saturated closure)."""
        if c in self.unsat:
            return set()
        if not hasattr(self, "_below"):
            below: Dict[int, Set[int]] = defaultdict(set)     # B -> {A : A ⊑ B}
            for a, ups in self.sup.items():
                for b in ups:
                    below[b].add(a)
            self._below = below
            by = defaultdict(set)                                # A -> {Y : A ⊥ Y declared}
            for x, y in self.declared_disj:
                by[x].add(y); by[y].add(x)
            self._disj_by = by
        out: Set[int] = set()
        for a in self.sup.get(c, set()):
            for y in self._disj_by.get(a, ()):
                out |= self._below.get(y, set())
        return out - {c}          # unsatisfiable concepts are vacuously refuted


def from_tbox(tb) -> "ELReasoner":
    return ELReasoner(len(tb.concepts), [tuple(x) for x in tb.sub],
                      [tuple(x) for x in tb.disj], [tuple(x) for x in tb.role_ax])
