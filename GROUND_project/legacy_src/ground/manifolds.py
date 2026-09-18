from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F

_EPS = 1e-6


def safe_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = _EPS) -> torch.Tensor:
    return torch.clamp(torch.linalg.norm(x, dim=dim, keepdim=keepdim), min=eps)


def project_ball(z: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    norm = safe_norm(z, dim=-1, keepdim=True)
    max_norm = 1.0 - eps
    scale = torch.clamp(max_norm / norm, max=1.0)
    return z * scale


def expmap0(w: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    norm = safe_norm(w, dim=-1, keepdim=True, eps=eps)
    z = torch.tanh(norm) * w / norm
    return project_ball(z)


def logmap0(z: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    z = project_ball(z)
    norm = safe_norm(z, dim=-1, keepdim=True, eps=eps)
    return torch.atanh(torch.clamp(norm, max=1.0 - eps)) * z / norm


def poincare_distance(u: torch.Tensor, v: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    u = project_ball(u)
    v = project_ball(v)
    diff2 = torch.sum((u - v) ** 2, dim=-1)
    u2 = torch.sum(u * u, dim=-1).clamp(max=1.0 - eps)
    v2 = torch.sum(v * v, dim=-1).clamp(max=1.0 - eps)
    denom = ((1.0 - u2) * (1.0 - v2)).clamp_min(eps)
    arg = 1.0 + 2.0 * diff2 / denom
    return torch.acosh(torch.clamp(arg, min=1.0 + eps))


def mobius_add(u: torch.Tensor, v: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    uv = torch.sum(u * v, dim=-1, keepdim=True)
    u2 = torch.sum(u * u, dim=-1, keepdim=True)
    v2 = torch.sum(v * v, dim=-1, keepdim=True)
    numerator = (1.0 + 2.0 * uv + v2) * u + (1.0 - u2) * v
    denominator = (1.0 + 2.0 * uv + u2 * v2).clamp_min(eps)
    return project_ball(numerator / denominator)


def cone_aperture(z: torch.Tensor, K: float = 0.1, eps: float = _EPS) -> torch.Tensor:
    z = project_ball(z)
    norm = safe_norm(z, dim=-1, keepdim=False, eps=eps)
    arg = K * (1.0 - norm**2) / norm
    return torch.asin(torch.clamp(arg, min=eps, max=1.0 - eps))


def euclidean_angle(u: torch.Tensor, v: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    dot = torch.sum(u * v, dim=-1)
    denom = safe_norm(u, dim=-1) * safe_norm(v, dim=-1)
    cos = torch.clamp(dot / denom, min=-1.0 + eps, max=1.0 - eps)
    return torch.acos(cos)


def cone_violation(child: torch.Tensor, parent: torch.Tensor, K: float = 0.1, margin: float = 0.0) -> torch.Tensor:
    """Approximate hyperbolic entailment-cone nesting penalty.

    Child vectors should lie within the angular cone of the parent. This is a
    differentiable approximation appropriate for training the product manifold.
    """
    angle = euclidean_angle(parent, child)
    aperture = cone_aperture(parent, K=K)
    return F.relu(angle - aperture + margin)


def box_bounds(center: torch.Tensor, raw_offset: torch.Tensor, min_offset: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    offset = F.softplus(raw_offset) + min_offset
    return center - offset, center + offset, offset


def box_membership_energy(x: torch.Tensor, center: torch.Tensor, raw_offset: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """Smooth box membership energy.

    Supports broadcasting. If x has shape [..., d] and center/raw_offset have
    shape [N, d], output shape is [..., N].
    """
    offset = F.softplus(raw_offset) + 1e-4
    margin = torch.abs(x.unsqueeze(-2) - center) - offset
    return F.softplus(margin / tau).sum(dim=-1) * tau


def box_subsumption_loss(
    child_center: torch.Tensor,
    child_raw_offset: torch.Tensor,
    parent_center: torch.Tensor,
    parent_raw_offset: torch.Tensor,
) -> torch.Tensor:
    lc, uc, _ = box_bounds(child_center, child_raw_offset)
    lp, up, _ = box_bounds(parent_center, parent_raw_offset)
    return (F.relu(lp - lc) + F.relu(uc - up)).sum(dim=-1)


def box_disjointness_loss(
    a_center: torch.Tensor,
    a_raw_offset: torch.Tensor,
    b_center: torch.Tensor,
    b_raw_offset: torch.Tensor,
    tau: float = 0.5,
) -> torch.Tensor:
    la, ua, _ = box_bounds(a_center, a_raw_offset)
    lb, ub, _ = box_bounds(b_center, b_raw_offset)
    overlap_margin = torch.minimum(ua, ub) - torch.maximum(la, lb)
    # Positive when boxes overlap along all dimensions. Soft product is numerically
    # stabilized with a mean; zero/negative overlap is rewarded.
    return F.softplus(overlap_margin / tau).mean(dim=-1) * tau


def normalized_box_overlap(
    a_center: torch.Tensor,
    a_raw_offset: torch.Tensor,
    b_center: torch.Tensor,
    b_raw_offset: torch.Tensor,
    eps: float = _EPS,
) -> torch.Tensor:
    la, ua, _ = box_bounds(a_center, a_raw_offset)
    lb, ub, _ = box_bounds(b_center, b_raw_offset)
    inter = torch.clamp(torch.minimum(ua, ub) - torch.maximum(la, lb), min=0.0)
    va = torch.clamp(ua - la, min=eps)
    vb = torch.clamp(ub - lb, min=eps)
    union = va + vb - inter
    return (inter / torch.clamp(union, min=eps)).mean(dim=-1)
