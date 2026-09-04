"""Euclidean box geometry — METHODOLOGY v2.0.0 §3.1–3.4.

All functions operate on (cen, off) box parameterizations with off >= 0 and
support arbitrary leading batch dimensions. Everything is bf16-safe: the
disjointness loss uses the log-volume form (Eq. 4), NOT the v1 product form,
which cannot reach zero and underflows at d_E >= 64 in reduced precision
(see tests/test_losses.py::test_v1_product_form_underflows for the proof).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def softplus_t(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Temperature softplus: tau * softplus(x / tau)."""
    return tau * F.softplus(x / tau)


def corners(cen: torch.Tensor, off: torch.Tensor):
    return cen - off, cen + off


def box_energy(x: torch.Tensor, cen: torch.Tensor, off: torch.Tensor,
               tau: float = 0.1) -> torch.Tensor:
    """Eq. (2): E_box(x, C) = sum_i softplus_tau(|x_i - cen_i| - off_i).

    x: [..., d]; cen/off broadcastable to x. Returns [...]. Lower = stronger
    membership; 0 in the strict interior up to the softplus floor.
    """
    return softplus_t(x.sub(cen).abs().sub(off), tau).sum(-1)


def subsumption_loss(cen_c, off_c, cen_d, off_d) -> torch.Tensor:
    """Eq. (3): containment B(C) ⊆ B(D). Zero iff contained. Returns [...]."""
    l_c, u_c = corners(cen_c, off_c)
    l_d, u_d = corners(cen_d, off_d)
    return (F.relu(l_d - l_c) + F.relu(u_c - u_d)).sum(-1)


def disjointness_loss(cen_c, off_c, cen_d, off_d,
                      tau: float = 0.1, v_min: float = 1e-6,
                      sep_weight: float = 1.0) -> torch.Tensor:
    """Eq. (4) — log-volume disjointness (corrected from v1) plus a
    separation hinge (METHODOLOGY 2.0.2).

    ℓ_⊥ = softplus( Σ_i log softplus_τ(min(U_C,U_D) − max(L_C,L_D)) − log V_min )
          + sep_weight · softplus_τ( min_i overlap_i )

    The log-volume term alone drives the intersection VOLUME below V_min but
    cannot produce an EMPTY intersection: in high dimension every pair of
    small random boxes overlaps on every axis with negligible volume, which
    satisfies the volume term while failing exact disjointness — and exact
    emptiness is the precondition of Proposition 1. The hinge pushes the
    minimum-overlap dimension to strict separation (overlap < 0 on ≥1 axis).

    Computed in fp32 internally; gradients flow back to the input dtype.
    """
    l_c, u_c = corners(cen_c, off_c)
    l_d, u_d = corners(cen_d, off_d)
    overlap = (torch.minimum(u_c, u_d) - torch.maximum(l_c, l_d)).float()
    log_terms = torch.log(softplus_t(overlap, tau).clamp_min(1e-30))
    log_vol = log_terms.sum(-1)
    vol_term = F.softplus(log_vol - torch.log(torch.tensor(v_min)))
    sep_term = softplus_t(overlap.min(-1).values, tau)
    return (vol_term + sep_weight * sep_term).to(cen_c.dtype)


def disjointness_loss_v1_product(cen_c, off_c, cen_d, off_d,
                                 tau: float = 0.1) -> torch.Tensor:
    """The SUPERSEDED v1 form, kept only for tests/E08 geometry ablation.

    Product over dimensions of strictly positive softplus overlaps: never
    reaches zero and underflows in high dimension — silently disabling the
    constraint. Do not use in training.
    """
    l_c, u_c = corners(cen_c, off_c)
    l_d, u_d = corners(cen_d, off_d)
    overlap = torch.minimum(u_c, u_d) - torch.maximum(l_c, l_d)
    return softplus_t(overlap, tau).prod(-1)


def role_loss(cen_c, off_c, bump_r, cen_d, off_d) -> torch.Tensor:
    """Eq. (5): ℓ_role(C, r, D) = ℓ_⊑(B(C) ⊕ b_r, B(D)).

    ⊕ translates the centre by the learned role bump and preserves extent.
    """
    return subsumption_loss(cen_c + bump_r, off_c, cen_d, off_d)


def boxes_strictly_disjoint(cen_c, off_c, cen_d, off_d) -> torch.Tensor:
    """Exact (non-fuzzy) emptiness of intersection — used by fidelity and the
    certificate precondition, NOT by training. Returns bool [...]."""
    l_c, u_c = corners(cen_c, off_c)
    l_d, u_d = corners(cen_d, off_d)
    overlap = torch.minimum(u_c, u_d) - torch.maximum(l_c, l_d)
    return (overlap <= 0).any(-1)


def box_contains(cen_c, off_c, cen_d, off_d, atol: float = 0.0) -> torch.Tensor:
    """Exact containment B(C) ⊆ B(D) — fidelity check. Returns bool [...]."""
    l_c, u_c = corners(cen_c, off_c)
    l_d, u_d = corners(cen_d, off_d)
    return ((l_c >= l_d - atol) & (u_c <= u_d + atol)).all(-1)


def margin_membership(x: torch.Tensor, cen: torch.Tensor, off: torch.Tensor,
                      m: float) -> torch.Tensor:
    """Certificate condition (Prop. 1): L_C + m <= x <= U_C - m, all dims.

    Returns bool [...]. Vacuously false when any off_i <= m (box thinner than
    the margin)."""
    low, up = corners(cen, off)
    return ((x >= low + m) & (x <= up - m)).all(-1)
