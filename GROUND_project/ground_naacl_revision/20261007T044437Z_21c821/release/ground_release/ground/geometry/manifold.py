"""Product-manifold ontology representation — METHODOLOGY v2.0.0 §3.

M = R^{d_E} × D^{d_H}_{c_s}, per-subtree learnable curvature.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import boxes, hyperbolic as hyp


class ProductManifoldOntology(nn.Module):
    """Learnable regions for N concepts + role bumps + per-subtree curvature.

    Parameters
    ----------
    n_concepts, n_roles : sizes.
    d_e, d_h : factor dimensions (default 128 per CLAUDE.md §3).
    n_subtrees : number of curvature groups S (default 32).
    subtree_of : LongTensor [N] mapping each concept to its curvature subtree
        (concepts outside the taxonomy partition map to group 0).
    """

    def __init__(self, n_concepts: int, n_roles: int, d_e: int = 128,
                 d_h: int = 128, n_subtrees: int = 32,
                 subtree_of: Optional[torch.Tensor] = None,
                 tau_box: float = 0.1, cone_k: float = 0.1,
                 v_min: float = 1e-6):
        super().__init__()
        self.n_concepts, self.n_roles = n_concepts, n_roles
        self.d_e, self.d_h = d_e, d_h
        self.tau_box, self.cone_k, self.v_min = tau_box, cone_k, v_min

        self.cen = nn.Parameter(torch.randn(n_concepts, d_e) * 0.1)
        # off is parameterized through softplus to stay non-negative
        self.off_raw = nn.Parameter(torch.full((n_concepts, d_e), -1.0))
        # hyperbolic points, init near origin
        self.u = nn.Parameter(torch.randn(n_concepts, d_h) * 0.01)
        self.role_bump = nn.Parameter(torch.zeros(max(n_roles, 1), d_e))
        # per-subtree curvature c_s = softplus(gamma_s), init -> c = 1.0
        gamma0 = torch.log(torch.expm1(torch.tensor(1.0)))
        self.gamma = nn.Parameter(torch.full((n_subtrees,), float(gamma0)))
        if subtree_of is None:
            subtree_of = torch.zeros(n_concepts, dtype=torch.long)
        self.register_buffer("subtree_of", subtree_of)

    # -- accessors ---------------------------------------------------------
    @property
    def off(self) -> torch.Tensor:
        return F.softplus(self.off_raw)

    def curvature(self, concept_ids: torch.Tensor) -> torch.Tensor:
        """c for each concept id — [*, 1] for broadcasting over coords."""
        c = F.softplus(self.gamma)[self.subtree_of[concept_ids]]
        return c.unsqueeze(-1)

    def points(self, concept_ids: torch.Tensor):
        """(cen, off, u_projected, c) gathered for the given ids."""
        c = self.curvature(concept_ids)
        return (self.cen[concept_ids], self.off[concept_ids],
                hyp.project_ball(self.u[concept_ids], c), c)

    # -- axiom losses ------------------------------------------------------
    def subsumption(self, heads: torch.Tensor, tails: torch.Tensor) -> torch.Tensor:
        """C ⊑ D pairs → per-pair box-containment loss (Eq. 3)."""
        return boxes.subsumption_loss(self.cen[heads], self.off[heads],
                                      self.cen[tails], self.off[tails])

    def disjointness(self, heads: torch.Tensor, tails: torch.Tensor) -> torch.Tensor:
        """C ⊓ D ⊑ ⊥ pairs → log-volume loss (Eq. 4)."""
        return boxes.disjointness_loss(self.cen[heads], self.off[heads],
                                       self.cen[tails], self.off[tails],
                                       tau=self.tau_box, v_min=self.v_min)

    def role(self, heads: torch.Tensor, roles: torch.Tensor,
             tails: torch.Tensor) -> torch.Tensor:
        """C ⊑ ∃r.D → translated containment (Eq. 5)."""
        return boxes.role_loss(self.cen[heads], self.off[heads],
                               self.role_bump[roles],
                               self.cen[tails], self.off[tails])

    def cone(self, heads: torch.Tensor, tails: torch.Tensor) -> torch.Tensor:
        """C ⊑ D on the hyperbolic factor (Eq. 7). Cross-subtree pairs are
        transferred to the tail's curvature before the angle computation."""
        c_h, c_t = self.curvature(heads), self.curvature(tails)
        u_h = hyp.project_ball(self.u[heads], c_h)
        u_t = hyp.project_ball(self.u[tails], c_t)
        same = (self.subtree_of[heads] == self.subtree_of[tails]).unsqueeze(-1)
        u_h = torch.where(same, u_h, hyp.transfer_curvature(u_h, c_h, c_t))
        return hyp.cone_loss(u_h, u_t, c_t, K=self.cone_k)

    def negative(self, a: torch.Tensor, b: torch.Tensor,
                 margin: float = 1.0) -> torch.Tensor:
        """L_neg over non-axiom pairs: push boxes apart / keep them from
        inflating to cover the space. Penalizes overlap volume of pairs with
        no axiom relation, plus an offset-size regularizer."""
        neg_overlap = boxes.disjointness_loss(
            self.cen[a], self.off[a], self.cen[b], self.off[b],
            tau=self.tau_box, v_min=self.v_min)
        size_reg = F.relu(self.off[a].sum(-1) - margin * self.d_e) \
            + F.relu(self.off[b].sum(-1) - margin * self.d_e)
        return neg_overlap + 0.1 * size_reg
