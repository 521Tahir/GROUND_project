"""T-Box store — METHODOLOGY v2.0.0 §2.

Axiom forms: C ⊑ D, C ⊓ D ⊑ ⊥, C ⊑ ∃r.D, domain/range. Includes:
  - transitive subsumption closure (dict-of-sets, computed once)
  - disjointness closure (declared pairs propagated down both subtrees)
  - stratified 20% holdout: WHOLE disjointness families and role signatures,
    never a random per-axiom scatter (leaks via transitive closure)
  - depth-3 subtree partition for per-subtree curvature groups
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch


@dataclass
class TBox:
    concepts: List[str]
    roles: List[str]
    sub: List[Tuple[int, int]]                 # C ⊑ D
    disj: List[Tuple[int, int]]                # C ⊓ D ⊑ ⊥ (declared)
    role_ax: List[Tuple[int, int, int]]        # C ⊑ ∃r.D
    subtree_of: List[int] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def c2i(self) -> Dict[str, int]:
        if not hasattr(self, "_c2i"):
            self._c2i = {c: i for i, c in enumerate(self.concepts)}
        return self._c2i

    def relabel(self, new_of_old: List[int]) -> "TBox":
        """Concept ids re-mapped (old id → new id); names, roles, meta kept.
        Used by the shuffled-ontology control (v4.2.0): after the geometry
        rows are permuted, the axioms are relabelled with the same map so the
        control is a *consistently* shuffled ontology (structure ↔ names
        decoupled) rather than a real logic over a permuted geometry."""
        m = list(new_of_old)
        n = len(self.concepts)
        sub_of = [0] * n
        for old, new in enumerate(m):
            sub_of[new] = self.subtree_of[old] if self.subtree_of else 0
        return TBox(list(self.concepts), list(self.roles),
                    [(m[a], m[b]) for a, b in self.sub],
                    [(m[a], m[b]) for a, b in self.disj],
                    [(m[a], r, m[b]) for a, r, b in self.role_ax],
                    sub_of if self.subtree_of else [], dict(self.meta))

    def tensors(self) -> Dict[str, torch.Tensor]:
        def t(x, w):
            return (torch.tensor(x, dtype=torch.long) if x
                    else torch.empty(0, w, dtype=torch.long))
        return {"sub": t(self.sub, 2), "disj": t(self.disj, 2),
                "role": t(self.role_ax, 3)}

    # -- closures ------------------------------------------------------
    def sub_closure(self) -> Dict[int, Set[int]]:
        """concept → all ancestors (transitive ⊑)."""
        parents: Dict[int, Set[int]] = {}
        for h, t in self.sub:
            parents.setdefault(h, set()).add(t)
        memo: Dict[int, Set[int]] = {}

        def up(c: int, guard: Set[int]) -> Set[int]:
            if c in memo:
                return memo[c]
            if c in guard:          # cycle guard (flag in meta, drop cycles)
                return set()
            out: Set[int] = set()
            for p in parents.get(c, ()):  # noqa
                out.add(p)
                out |= up(p, guard | {c})
            memo[c] = out
            return out

        return {c: up(c, set()) for c in range(len(self.concepts))}

    def descendants(self) -> Dict[int, Set[int]]:
        clo = self.sub_closure()
        desc: Dict[int, Set[int]] = {}
        for c, anc in clo.items():
            for a in anc:
                desc.setdefault(a, set()).add(c)
        return desc

    def disj_closed(self) -> List[Tuple[int, int]]:
        """Disjointness propagated down: Disjoint(A,B) ⊢ Disjoint(a,b) for
        a ⊑* A, b ⊑* B. Returned as a deduplicated pair list."""
        desc = self.descendants()
        out: Set[Tuple[int, int]] = set()
        for a, b in self.disj:
            da = desc.get(a, set()) | {a}
            db = desc.get(b, set()) | {b}
            for x in da:
                for y in db:
                    if x != y:
                        out.add((min(x, y), max(x, y)))
        return sorted(out)

    # -- EL structural consistency ------------------------------------
    def validate(self) -> Dict[str, int]:
        """Structural EL check: a pair both ⊑*-related and ⊥-related is
        inconsistent; drop the offending disjointness axioms. Returns counts."""
        clo = self.sub_closure()
        bad = []
        for i, (a, b) in enumerate(self.disj):
            if b in clo.get(a, set()) or a in clo.get(b, set()) or a == b:
                bad.append(i)
        for i in reversed(bad):
            del self.disj[i]
        self.meta["dropped_inconsistent_disj"] = len(bad)
        # v2.1.1: a declared A ⊥ B is also inconsistent when some concept
        # inherits from BOTH (multi-parent WordNet nodes: sky, grass, building
        # became unsatisfiable on T-Box v2.1). Drop such axioms — an
        # unsatisfiable concept refutes every certificate and every claim.
        below = {}
        for c, ups in clo.items():
            for u in ups:
                below.setdefault(u, set()).add(c)
        bad2 = []
        for i, (a, b) in enumerate(self.disj):
            if (below.get(a, set()) | {a}) & (below.get(b, set()) | {b}):
                bad2.append(i)
        for i in reversed(bad2):
            del self.disj[i]
        self.meta["dropped_unsat_disj"] = len(bad2)
        return {"dropped_disj": len(bad), "dropped_unsat_disj": len(bad2),
                "sub": len(self.sub), "disj": len(self.disj),
                "role": len(self.role_ax)}

    # -- holdout -------------------------------------------------------
    def split_holdout(self, frac: float = 0.2, seed: int = 0
                      ) -> Tuple["TBox", "TBox"]:
        """Stratified holdout of WHOLE disjointness families (grouped by the
        declared ancestor pair) and whole role signatures (grouped by role),
        plus a subtree-stratified share of subsumption edges."""
        rng = random.Random(seed)
        # disjointness families = declared pairs; hold out whole pairs
        disj_ids = list(range(len(self.disj)))
        rng.shuffle(disj_ids)
        n_hold = int(len(disj_ids) * frac)
        hold_d = set(disj_ids[:n_hold])
        # role signatures: group by role id
        by_role: Dict[int, List[int]] = {}
        for i, (_, r, _) in enumerate(self.role_ax):
            by_role.setdefault(r, []).append(i)
        hold_r: Set[int] = set()
        for r, idxs in by_role.items():
            rng.shuffle(idxs)
            hold_r |= set(idxs[: int(len(idxs) * frac)])
        # subsumption: stratify by subtree of the child, but NEVER hold out a
        # child's last remaining parent edge (v2.1): a random holdout
        # disconnected leaves such as zebra ⊑ ungulate / car ⊑ wheeled
        # vehicle, leaving them with no ancestry at all.
        by_tree: Dict[int, List[int]] = {}
        n_par: Dict[int, int] = {}
        has_child: Set[int] = set()
        for i, (h, p) in enumerate(self.sub):
            tree = self.subtree_of[h] if self.subtree_of else 0
            by_tree.setdefault(tree, []).append(i)
            n_par[h] = n_par.get(h, 0) + 1
            has_child.add(p)
        # only LEAF children with ≥2 parents are eligible: holding out an
        # internal edge (wheeled vehicle ⊑ vehicle) keeps every child connected
        # but cuts a whole subtree off its sortal root
        hold_s: Set[int] = set()
        # pass 1: leaf children with ≥2 parents; pass 2 (only if pass 1 held
        # nothing): any child with ≥2 parents; pass 3 (pure trees, tests):
        # single-parent LEAVES — disconnecting a leaf is the least harmful cut
        # v2.2 (tree T-Box, no multi-parent edges): pass 3 holds out single-
        # parent LEAF edges at a quarter of the fraction and never a concept in
        # the visual vocabulary (concepts are ranked by VG frequency; the first
        # 5,000 are protected) — a leaf holdout disconnects the leaf, and the
        # benchmarks' object concepts must keep their ancestry.
        # (toy/test T-Boxes are not VG-ranked: nothing is protected there, so the
        # holdout still exercises pass 3 on pure trees)
        protect_n = int(self.meta.get("protect_top", 5000 if len(self.concepts) > 5000 else 0))
        protect = set(range(min(len(self.concepts), protect_n)))
        # v2.3: the benchmark vocabulary and category anchors (build meta) are
        # protected in EVERY pass — the T-Box is multi-parent again, so pass 1
        # would otherwise hold out benchmark-object edges (dining table ⊑ furniture)
        protect |= {self.c2i[n] for n in self.meta.get("protect_names", []) if n in self.c2i}
        for mode in ("leaf_multi", "multi", "leaf_single"):
            for tr, idxs in by_tree.items():
                rng.shuffle(idxs)
                quota = int(len(idxs) * (frac / 4 if mode == "leaf_single" else frac))
                taken = len(hold_s & set(idxs))
                for i in idxs:
                    if taken >= quota:
                        break
                    h = self.sub[i][0]
                    ok = h not in protect and (
                        (mode == "leaf_multi" and n_par[h] > 1 and h not in has_child) or
                        (mode == "multi" and n_par[h] > 1) or
                        (mode == "leaf_single" and h not in has_child))
                    if ok:
                        hold_s.add(i); n_par[h] -= 1; taken += 1
            if hold_s:
                break

        def pick(lst, held, keep):
            return [x for i, x in enumerate(lst) if (i in held) != keep]

        train = TBox(self.concepts, self.roles,
                     pick(self.sub, hold_s, keep=True),
                     pick(self.disj, hold_d, keep=True),
                     pick(self.role_ax, hold_r, keep=True),
                     self.subtree_of,
                     {**self.meta, "split": "train"})
        held = TBox(self.concepts, self.roles,
                    pick(self.sub, hold_s, keep=False),
                    pick(self.disj, hold_d, keep=False),
                    pick(self.role_ax, hold_r, keep=False),
                    self.subtree_of,
                    {**self.meta, "split": "held"})
        return train, held

    # -- io ------------------------------------------------------------
    def save(self, path):
        Path(path).write_text(json.dumps({
            "concepts": self.concepts, "roles": self.roles,
            "sub": self.sub, "disj": self.disj, "role_ax": self.role_ax,
            "subtree_of": self.subtree_of, "meta": self.meta}))

    @classmethod
    def load(cls, path) -> "TBox":
        d = json.loads(Path(path).read_text())
        return cls(d["concepts"], d["roles"],
                   [tuple(x) for x in d["sub"]],
                   [tuple(x) for x in d["disj"]],
                   [tuple(x) for x in d["role_ax"]],
                   d.get("subtree_of", []), d.get("meta", {}))
