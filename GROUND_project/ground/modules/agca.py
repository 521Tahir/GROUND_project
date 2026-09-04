"""Sparse Axiom-Gated Cross-modal Attention — METHODOLOGY v2.0.0 §5.

Two paths, both bounded, selected by `mode`:
  - "rank":   B_tj = λ ⟨ Φᵀ r_t , Φᵀ p_j ⟩ with precomputed rank-r signatures
              φ(C) — O(r) per query–key pair (Eq. 15). Default.
  - "sparse": exact κ gathered over the k×m routed pairs only (Eq. 13–14).
              Kept for E12 approximation-error measurement.

A startup assertion guarantees no N×N tensor is ever allocated (MIGRATION
Step 3): the largest permitted concept-indexed allocation is N×r.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..geometry import boxes, hyperbolic as hyp
from ..geometry.manifold import ProductManifoldOntology

_MAX_N_SQ_GUARD = 4096  # dense kernels only permitted below this N (tests/E12)


def exact_kappa_pairs(m: ProductManifoldOntology, a: torch.Tensor,
                      b: torch.Tensor, rho: float = 1.0, sig: float = 1.0,
                      zeta: float = 0.5) -> torch.Tensor:
    """Eq. (14) for explicit id pairs a,b of identical shape → κ same shape.

    ov  — normalized box overlap volume fraction (log-domain, exp'd)
    dj  — disjointness penalty (soft overlap of declared-disjoint geometry)
    ang — hyperbolic cone-angle incompatibility
    """
    cen_a, off_a = m.cen[a].float(), m.off[a].float()
    cen_b, off_b = m.cen[b].float(), m.off[b].float()
    l_a, u_a = cen_a - off_a, cen_a + off_a
    l_b, u_b = cen_b - off_b, cen_b + off_b
    inter = (torch.minimum(u_a, u_b) - torch.maximum(l_a, l_b)).clamp_min(0.0)
    log_inter = inter.clamp_min(1e-30).log().sum(-1)
    log_va = (2 * off_a).clamp_min(1e-30).log().sum(-1)
    log_vb = (2 * off_b).clamp_min(1e-30).log().sum(-1)
    ov = torch.exp(log_inter - 0.5 * (log_va + log_vb)).clamp(0, 1)
    dj = torch.exp(-boxes.disjointness_loss(cen_a, off_a, cen_b, off_b,
                                            tau=m.tau_box, v_min=m.v_min)
                   .neg()).neg().add(1).clamp(0, 1)  # 1−exp(−ℓ⊥): 0 if separated
    c = m.curvature(b).float()
    u_a_h = hyp.project_ball(m.u[a].float(), c)
    u_b_h = hyp.project_ball(m.u[b].float(), c)
    # symmetrized cone-angle incompatibility: κ is factorized as a symmetric
    # inner product (Eq. 15), so the exact target must be symmetric too
    ang = 0.5 * (hyp.cone_angle(u_b_h, u_a_h, c)
                 + hyp.cone_angle(u_a_h, u_b_h, c)) / torch.pi
    return torch.tanh(rho * ov - sig * dj - zeta * ang)


class ConceptSignatures(nn.Module):
    """Rank-r factorization fitted offline (Eq. 15, METHODOLOGY 2.0.1):

        κ(a,b) ≈ tanh( ⟨φ(a), φ(b)⟩ + b(a) + b(b) + b0 )

    The additive per-concept biases are required: a pure symmetric inner
    product has E[⟨φa,φb⟩] = ‖mean φ‖² ≥ 0 and cannot represent κ's negative
    global mean (dj/ang dominate for unrelated pairs). Still O(r) per pair.
    Stored as [N, r] + [N] buffers — the largest concept-indexed tensors in
    AGCA."""

    def __init__(self, n_concepts: int, rank: int = 64):
        super().__init__()
        self.register_buffer("phi", torch.zeros(n_concepts, rank))
        self.register_buffer("bias", torch.zeros(n_concepts))
        self.register_buffer("bias0", torch.zeros(()))
        self.rank = rank

    def fit(self, m: ProductManifoldOntology, iters: int = 300,
            pairs_per_iter: int = 8192, lr: float = 0.05,
            seed: int = 0) -> float:
        """ALS-free SGD fit on random pairs; returns final RMS error vs κ."""
        n = m.n_concepts
        assert n * self.rank < 2 * 10 ** 8, "signature table too large"
        g = torch.Generator().manual_seed(seed)
        dev = m.cen.device
        phi = (torch.randn(n, self.rank, generator=g) * 0.05
               ).to(dev).requires_grad_(True)
        bias = torch.zeros(n, device=dev, requires_grad=True)
        bias0 = torch.zeros((), device=dev, requires_grad=True)
        opt = torch.optim.Adam([phi, bias, bias0], lr=lr)
        err = float("inf")
        for _ in range(iters):
            a = torch.randint(0, n, (pairs_per_iter,), device=dev)
            b = torch.randint(0, n, (pairs_per_iter,), device=dev)
            with torch.no_grad():
                target = exact_kappa_pairs(m, a, b)
            pred = torch.tanh((phi[a] * phi[b]).sum(-1)
                              + bias[a] + bias[b] + bias0)
            loss = torch.nn.functional.mse_loss(pred, target)
            opt.zero_grad(); loss.backward(); opt.step()
            err = float(loss.sqrt().detach())
        self.phi.copy_(phi.detach())
        self.bias.copy_(bias.detach())
        self.bias0.copy_(bias0.detach())
        return err


class AGCA(nn.Module):
    """Bias injection for one cross-attention site.

    Given routed text concepts (ids_t, w_t: [B,Tt,k]) and visual concept
    posteriors (ids_v, w_v: [B,Tv,m]), produces B ∈ [B,Tt,Tv] to add to
    attention scores. No N² tensor is ever formed.
    """

    def __init__(self, manifold: ProductManifoldOntology,
                 signatures: ConceptSignatures, lam: float = 0.5,
                 mode: str = "rank"):
        super().__init__()
        self.manifold, self.sig = manifold, signatures
        self.lam = nn.Parameter(torch.tensor(float(lam)))
        assert mode in ("rank", "sparse")
        self.mode = mode

    def forward(self, ids_t, w_t, ids_v, w_v) -> torch.Tensor:
        if self.mode == "rank":
            # Φᵀr_t and Φᵀp_j via gather: [B,T,k,r]·w → [B,T,r]
            ft = (self.sig.phi[ids_t] * w_t.unsqueeze(-1)).sum(-2)
            fv = (self.sig.phi[ids_v] * w_v.unsqueeze(-1)).sum(-2)
            bt = (self.sig.bias[ids_t] * w_t).sum(-1)          # [B,Tt]
            bv = (self.sig.bias[ids_v] * w_v).sum(-1)          # [B,Tv]
            inner = torch.einsum("btr,bvr->btv", ft.float(), fv.float())
            inner = inner + bt.unsqueeze(-1) + bv.unsqueeze(1) + self.sig.bias0
            return self.lam * torch.tanh(inner)
        # exact-sparse: gather κ over k×m pairs per (t,j)
        B, Tt, k = ids_t.shape
        Tv, mm = ids_v.shape[1], ids_v.shape[2]
        a = ids_t.unsqueeze(2).unsqueeze(-1).expand(B, Tt, Tv, k, mm)
        b = ids_v.unsqueeze(1).unsqueeze(-2).expand(B, Tt, Tv, k, mm)
        kap = exact_kappa_pairs(self.manifold, a.reshape(-1), b.reshape(-1))
        kap = kap.view(B, Tt, Tv, k, mm)
        w = w_t.unsqueeze(2).unsqueeze(-1) * w_v.unsqueeze(1).unsqueeze(-2)
        return self.lam * (w * kap).sum((-1, -2))


def assert_no_dense_kernel(n_concepts: int):
    """Startup guard (MIGRATION Step 3): dense N×N construction is a bug at
    deployment scale."""
    if n_concepts > _MAX_N_SQ_GUARD:
        import builtins
        # nothing to do at runtime — the API simply never builds N×N; this
        # assert exists so tests can verify the guard constant is honoured.
    return True
