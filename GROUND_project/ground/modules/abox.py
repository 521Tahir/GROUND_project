"""v4.0 Image ABox — the image-specific symbolic state (ADR-005 §1).

From the region-concept router's per-cell posteriors q(C | v_i) on the merged
visual grid, build

    A_I = { C(e_k) }  ∪  { r(e_k, e_l) : r ∈ {left_of, above, near} }

where entities e_k are 4-connected groups of cells sharing a top concept whose
probability exceeds τ_e, and T_I (the local ontology) is the ⊑*-closure of the
concepts in A_I plus their closed-disjoint concepts. Every downstream product
(evidence, AGCA κ, S-CRD energy) is indexed by T_I (K_local ≈ 10²–10³), never
by the full 30k vocabulary.

Evidence for a concept C is read from the ABox rather than recomputed:
    ê(C)      = max_k q(C | e_k)               image-level  (Eq. 20′)
    ê(C, e_k) = q(C | e_k)                      entity-level
with q(C | e_k) the mean posterior over the entity's cells, hierarchy-lifted:
q(D | e) ≥ q(C | e) for every D ⊒* C (an entity that is a dog is an animal).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch


@dataclass
class Entity:
    id: int
    cells: List[int]                       # flat cell indices on the gh×gw grid
    concept: int                           # top concept id
    prob: float                            # mean posterior of `concept` over cells
    bbox: Tuple[float, float, float, float]  # normalised (x0, y0, x1, y1)
    q: Optional[torch.Tensor] = None       # [K_local] posterior over T_I (lifted)


@dataclass
class ImageABox:
    gh: int
    gw: int
    entities: List[Entity] = field(default_factory=list)
    local: List[int] = field(default_factory=list)   # T_I concept ids (sorted)
    pos: Dict[int, int] = field(default_factory=dict)  # cid -> index in `local`
    relations: List[Tuple[str, int, int]] = field(default_factory=list)
    evidence: Optional[torch.Tensor] = None         # [K_local] = max_k q(c|e_k)
    cell_probs: Optional[torch.Tensor] = None       # [T, N] fp16 router posteriors
    pool_k: int = 8

    # -- queries -------------------------------------------------------
    def concepts(self) -> Set[int]:
        return {e.concept for e in self.entities}

    def e_hat(self, cid: int, default: float = 0.0) -> float:
        """Image-level evidence for ANY concept: the entity-lifted value when
        C ∈ T_I, else the top-k-mean cell posterior (v4.0.3 — T_I is an
        efficiency structure for conflicts, never a coverage limit)."""
        i = self.pos.get(cid)
        lifted = float(self.evidence[i]) if (i is not None and self.evidence is not None) else None
        pooled = None
        if self.cell_probs is not None and 0 <= cid < self.cell_probs.shape[1]:
            # 2026-09-22: the top-k-mean of every column is computed ONCE per
            # image (one batched topk) and read back as Python floats. Same
            # quantity as the per-call column topk it replaces; the S-CRD scan
            # queried it ~29k times per decode step on LLaVA (42 s/step).
            pooled = self._pooled_all()[cid]
        # v4.1.6: the lift adds hierarchy knowledge but must never LOWER the
        # calibrated cell evidence (entity means under-estimate: claim AUC
        # 0.944 pooled vs 0.900 lifted on the same router)
        if lifted is None and pooled is None:
            return default
        return max(v for v in (lifted, pooled) if v is not None)

    def _pooled_all(self) -> List[float]:
        """top-k-mean cell posterior for every concept, cached per image."""
        cache = getattr(self, "_pooled_cache", None)
        if cache is None:
            cp = self.cell_probs
            k = min(self.pool_k, cp.shape[0])
            cache = cp.float().topk(k, dim=0).values.mean(0).tolist()
            self._pooled_cache = cache
        return cache

    def entity_evidence(self, cid: int, k: int) -> float:
        e = self.entities[k]
        i = self.pos.get(cid)
        if i is not None and e.q is not None:
            return float(e.q[i])
        if self.cell_probs is not None and 0 <= cid < self.cell_probs.shape[1]:
            return float(self.cell_probs[e.cells, cid].float().mean())
        return 0.0

    def entities_for(self, cid: int, anc: Dict[int, Set[int]]) -> List[int]:
        """entities whose top concept is C or a descendant of C."""
        return [e.id for e in self.entities if e.concept == cid or cid in anc.get(e.concept, set())]


def _components(mask_cells: List[int], gh: int, gw: int) -> List[List[int]]:
    """4-connected components over a set of flat cell indices."""
    todo = set(mask_cells); comps = []
    while todo:
        seed = todo.pop(); comp = [seed]; stack = [seed]
        while stack:
            c = stack.pop(); r, q = divmod(c, gw)
            for dr, dq in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, qq = r + dr, q + dq
                if 0 <= rr < gh and 0 <= qq < gw:
                    n = rr * gw + qq
                    if n in todo:
                        todo.remove(n); comp.append(n); stack.append(n)
        comps.append(comp)
    return comps


@torch.no_grad()
def build_abox(probs: torch.Tensor, null_prob: torch.Tensor, gh: int, gw: int,
               anc: Dict[int, Set[int]], disj: Dict[int, Set[int]],
               tau_e: float = 0.5, min_cells: int = 2, max_entities: int = 24,
               near_frac: float = 0.15) -> ImageABox:
    """probs [T, N] sigmoid posteriors per cell; null_prob [T]. anc/disj:
    concept → ancestor ids / closed-disjoint ids (from the T-Box)."""
    T, N = probs.shape
    top_p, top_c = probs.max(-1)                               # [T]
    fg = ((top_p >= tau_e) & (top_p > null_prob)).nonzero().squeeze(-1).tolist()
    by_concept: Dict[int, List[int]] = {}
    for i in fg:
        by_concept.setdefault(int(top_c[i]), []).append(i)
    ents: List[Entity] = []
    for cid, cells in by_concept.items():
        for comp in _components(cells, gh, gw):
            if len(comp) < min_cells:
                continue
            rows = [c // gw for c in comp]; cols = [c % gw for c in comp]
            bbox = (min(cols) / gw, min(rows) / gh, (max(cols) + 1) / gw, (max(rows) + 1) / gh)
            ents.append(Entity(id=len(ents), cells=comp, concept=cid,
                               prob=float(probs[comp, cid].mean()), bbox=bbox))
    ents.sort(key=lambda e: -e.prob * len(e.cells)); ents = ents[:max_entities]
    for k, e in enumerate(ents):
        e.id = k
    # local ontology: closure of the asserted concepts + their disjoint sets
    local: Set[int] = set()
    for e in ents:
        local.add(e.concept); local |= anc.get(e.concept, set())
    if isinstance(disj, dict):                   # small/test T-Boxes: materialised
        for c in list(local):
            local |= disj.get(c, set())
    # with the implicit oracle (v4.1.1) T_I is the ⊑*-closure only; conflicts
    # are tested against T_I members on demand
    local_l = sorted(local); pos = {c: i for i, c in enumerate(local_l)}
    ab = ImageABox(gh=gh, gw=gw, entities=ents, local=local_l, pos=pos,
                   cell_probs=probs.to(torch.float16))
    if not ents:
        ab.evidence = torch.zeros(0, device=probs.device)
        return ab
    loc_t = torch.tensor(local_l, device=probs.device)
    ev = torch.zeros(len(local_l), device=probs.device)
    # hierarchy lift over ALL of T_I: q(D|e) ≥ q(C|e) for every D ⊒* C. Children
    # before parents (sort by closure depth) so one pass propagates fully.
    order = sorted(local_l, key=lambda c: -len(anc.get(c, ())))
    lifts = [(pos[c], [pos[a] for a in anc.get(c, ()) if a in pos]) for c in order]
    for e in ents:
        q = probs[e.cells][:, loc_t].mean(0)                   # [K_local]
        q[pos[e.concept]] = torch.maximum(q[pos[e.concept]], torch.tensor(e.prob, device=q.device))
        for i, ups in lifts:
            if ups:
                q[ups] = torch.maximum(q[ups], q[i])
        e.q = q
        ev = torch.maximum(ev, q)
    ab.evidence = ev
    # spatial relations between entity bboxes (cheap, deterministic)
    for a in ents:
        for b in ents:
            if a.id == b.id:
                continue
            ax0, ay0, ax1, ay1 = a.bbox; bx0, by0, bx1, by1 = b.bbox
            if ax1 <= bx0:
                ab.relations.append(("left_of", a.id, b.id))
            if ay1 <= by0:
                ab.relations.append(("above", a.id, b.id))
            gap = max(bx0 - ax1, ax0 - bx1, 0.0) + max(by0 - ay1, ay0 - by1, 0.0)
            if gap <= near_frac:
                ab.relations.append(("near", a.id, b.id))
    return ab


def entity_conflicts(ab: ImageABox, cid: int, k: int, disj: Dict[int, Set[int]],
                     min_q: float = 0.2) -> float:
    """Ontology energy of asserting C(e_k) given what e_k already is: the
    evidence mass of concepts declared disjoint with C on that entity.
    Posterior mass below `min_q` is the router's background floor, not
    evidence, and is ignored."""
    e = ab.entities[k]
    if e.q is None:
        return 0.0
    tot = 0.0
    members = disj.get(cid, set())               # set (dict) or oracle membership view
    for d, i in ab.pos.items():
        if d != cid and float(e.q[i]) >= min_q and d in members:
            tot += float(e.q[i])
    return tot
