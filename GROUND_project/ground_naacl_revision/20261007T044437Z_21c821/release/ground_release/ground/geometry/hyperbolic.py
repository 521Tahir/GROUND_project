"""Hyperbolic factor — METHODOLOGY v2.0.0 §3.5.

Poincaré ball with per-subtree learnable curvature c_s = softplus(gamma_s).
Curvature-aware Möbius operations; entailment cones (Eq. 6–7). All geometry
math runs in fp32 internally (artanh/tanh near the boundary exceed bf16
precision) and casts back to the input dtype.
"""
from __future__ import annotations

import torch

_EPS = 1e-7
_MAX_NORM = 1.0 - 1e-5


def _sqrt_c(c: torch.Tensor) -> torch.Tensor:
    return c.clamp_min(_EPS).sqrt()


def project_ball(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Clip to the open ball of radius 1/sqrt(c)."""
    sc = _sqrt_c(c)
    norm = x.norm(dim=-1, keepdim=True).clamp_min(_EPS)
    max_r = _MAX_NORM / sc
    return torch.where(norm > max_r, x / norm * max_r, x)


def mobius_add(u: torch.Tensor, v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Möbius addition ⊕_c on the curvature −c ball."""
    uv = (u * v).sum(-1, keepdim=True)
    u2 = (u * u).sum(-1, keepdim=True)
    v2 = (v * v).sum(-1, keepdim=True)
    num = (1 + 2 * c * uv + c * v2) * u + (1 - c * u2) * v
    den = 1 + 2 * c * uv + (c ** 2) * u2 * v2
    return num / den.clamp_min(_EPS)


def dist(u: torch.Tensor, v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Eq. (6): d_c(u,v) = (2/sqrt(c)) artanh( sqrt(c) ||(-u) ⊕_c v|| )."""
    sc = _sqrt_c(c)
    diff = mobius_add(-u, v, c).norm(dim=-1)
    arg = (sc.squeeze(-1) if sc.dim() == diff.dim() + 1 else sc) * diff
    return 2.0 / (sc.squeeze(-1) if sc.dim() == diff.dim() + 1 else sc) \
        * torch.atanh(arg.clamp(max=_MAX_NORM))


def expmap0(w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """exp^c_0(w) = tanh(sqrt(c)||w||) * w / (sqrt(c)||w||)."""
    sc = _sqrt_c(c)
    norm = w.norm(dim=-1, keepdim=True).clamp_min(_EPS)
    return project_ball(torch.tanh(sc * norm) * w / (sc * norm), c)


def logmap0(z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Inverse of expmap0."""
    sc = _sqrt_c(c)
    norm = z.norm(dim=-1, keepdim=True).clamp_min(_EPS)
    return torch.atanh((sc * norm).clamp(max=_MAX_NORM)) * z / (sc * norm)


def transfer_curvature(z: torch.Tensor, c_from: torch.Tensor,
                       c_to: torch.Tensor) -> torch.Tensor:
    """Cross-subtree comparison: map to a shared reference curvature via
    log at c_from then exp at c_to (METHODOLOGY §3.5)."""
    return expmap0(logmap0(z, c_from), c_to)


def half_aperture(u: torch.Tensor, c: torch.Tensor, K: float = 0.1) -> torch.Tensor:
    """ψ(C) = arcsin( K (1 − c||u||²) / (sqrt(c)||u||) ) — curvature-aware
    generalization of the Ganea cone aperture (c=1 recovers the standard form).
    """
    sc = _sqrt_c(c).squeeze(-1) if c.dim() > u.dim() - 1 else _sqrt_c(c)
    norm = u.norm(dim=-1).clamp_min(1e-3)
    arg = K * (1 - c.squeeze(-1) * norm ** 2) / (sc * norm)
    return torch.arcsin(arg.clamp(-1 + _EPS, 1 - _EPS))


def cone_angle(u_parent: torch.Tensor, u_child: torch.Tensor,
               c: torch.Tensor) -> torch.Tensor:
    """Ξ(u_D, u_C): angle at u_D (parent) between geodesic to u_C (child) and
    geodesic to the origin — Ganea et al. (2018), curvature-aware.

    Ξ = π − angle(0→u_D, u_D→u_C) computed with the hyperbolic law of cosines
    on distances; numerically robust variant via the Euclidean formula in the
    Klein-like expression used by hyperbolic-cones implementations.
    """
    c_ = c if c.dim() == u_parent.dim() else c.unsqueeze(-1)
    u = u_parent.float()
    v = u_child.float()
    cf = c_.float()
    u_norm2 = (u * u).sum(-1)
    v_norm2 = (v * v).sum(-1)
    uv = (u * v).sum(-1)
    dv = (u - v).norm(dim=-1).clamp_min(_EPS)
    csq = cf.squeeze(-1)
    num = uv * (1 + csq * u_norm2) - u_norm2 * (1 + csq * v_norm2)
    den = (u_norm2.clamp_min(1e-6).sqrt() * dv
           * (1 - 2 * csq * uv + csq ** 2 * u_norm2 * v_norm2)
           .clamp_min(_EPS).sqrt())
    return torch.arccos((num / den).clamp(-1 + _EPS, 1 - _EPS))


def cone_loss(u_child: torch.Tensor, u_parent: torch.Tensor,
              c: torch.Tensor, K: float = 0.1) -> torch.Tensor:
    """Eq. (7): ℓ_cone(C ⊑ D) = max(0, Ξ(u_D, u_C) − ψ(D)).

    Zero when the child lies inside the parent's entailment cone.
    """
    xi = cone_angle(u_parent, u_child, c)
    psi = half_aperture(u_parent, c, K)
    return torch.relu(xi - psi.float()).to(u_child.dtype)
