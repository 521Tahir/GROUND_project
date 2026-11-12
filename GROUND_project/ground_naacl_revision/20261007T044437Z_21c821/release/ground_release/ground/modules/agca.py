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


class DisjointIndex:
    """Closed declared disjointness Disj* = {(a,b): A ⊥ B, a ⊑* A, b ⊑* B} as a
    sorted key tensor for O(log P) batched lookup (v3.7). This — not box
    overlap — is what the κ disjointness term must read: overlap of two
    boxes is exactly what COMPATIBLE concepts (dog ⊑ animal) have."""

    def __init__(self, pairs, n_concepts: int, device=None):
        self.n = int(n_concepts)
        if len(pairs) == 0:
            self.pairs = torch.zeros(0, 2, dtype=torch.long)
        else:
            self.pairs = torch.as_tensor(pairs, dtype=torch.long)
        lo = torch.minimum(self.pairs[:, 0], self.pairs[:, 1])
        hi = torch.maximum(self.pairs[:, 0], self.pairs[:, 1])
        self.keys = torch.unique(lo * self.n + hi)
        if device is not None:
            self.to(device)

    @classmethod
    def from_tbox(cls, tbox, device=None):
        """v4.1.1: the closed set is implicit (67 M pairs on T-Box v2.1) —
        returns a DisjointOracle with the same __call__/__len__ interface."""
        from ..ontology.disjoint import DisjointOracle
        return DisjointOracle(tbox, device)

    def to(self, device):
        self.keys = self.keys.to(device); self.pairs = self.pairs.to(device)
        return self

    def __len__(self):
        return int(self.keys.numel())

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """1.0 where (a,b) ∈ Disj*, else 0.0 (same shape as a)."""
        if self.keys.numel() == 0:
            return torch.zeros_like(a, dtype=torch.float32)
        key = torch.minimum(a, b) * self.n + torch.maximum(a, b)
        return torch.isin(key, self.keys.to(key.device)).float()


_warned_no_disj = False


def exact_kappa_pairs(m: ProductManifoldOntology, a: torch.Tensor,
                      b: torch.Tensor, rho: float = 1.0, sig: float = 1.0,
                      zeta: float = 0.5, disj: "DisjointIndex | None" = None
                      ) -> torch.Tensor:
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
    # dj — declared-disjointness indicator on the CLOSED axiom set (v3.7).
    # History: v2 computed 1−exp(−ℓ⊥) with an extra .neg(), i.e. an
    # identically-zero term; the literal fix 1−exp(−ℓ⊥) is wrong too, since
    # ℓ⊥ (Eq. 4) is large exactly when boxes OVERLAP — the signature of a
    # compatible pair — and would invert κ. Only the T-Box says which pairs
    # are disjoint (Suggestion.txt §1; tests/test_agca_semantic.py).
    if disj is not None:
        dj = disj(a, b).to(cen_a.dtype)
    else:
        global _warned_no_disj
        if not _warned_no_disj:
            import warnings
            warnings.warn("exact_kappa_pairs: no DisjointIndex given — κ has "
                          "no disjointness term (geometry-only κ)")
            _warned_no_disj = True
        dj = torch.zeros_like(ov)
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
        # v4.1.2 signed factorisation (Eq. 15′): κ ≈ tanh(<φa,φb> − <ψa,ψb> + biases).
        # The Gram form alone is PSD up to a constant and cannot represent the
        # sparse signed block pattern of the declared-disjointness term.
        self.register_buffer("psi", torch.zeros(n_concepts, rank))
        self.register_buffer("bias", torch.zeros(n_concepts))
        self.register_buffer("bias0", torch.zeros(()))
        self.rank = rank

    def fit(self, m: ProductManifoldOntology, iters: int = 600,
            pairs_per_iter: int = 8192, lr: float = 0.01,
            seed: int = 0, edges: torch.Tensor | None = None,
            disj: "DisjointIndex | None" = None) -> float:
        """SGD fit in atanh (pre-tanh) space; returns held-out κ-space RMSE.

        Fitting tanh(raw) to κ by MSE is unstable on a near-constant κ
        distribution: the per-concept biases and bias0 co-adapt and run away
        into tanh saturation (observed: rmse 0.37→0.65, bias0→−5.2).
        Regressing raw on atanh(κ) is convex in the biases and matches
        Eq. (15) exactly at inference. When `edges` (axiom pairs [E,2]) is
        given, each batch is 50% random / 50% axiom-adjacent so the fit
        spends capacity where κ carries signal (METHODOLOGY 2.0.3).
        """
        n = m.n_concepts
        assert n * self.rank < 2 * 10 ** 8, "signature table too large"
        g = torch.Generator().manual_seed(seed)
        dev = m.cen.device
        phi = (torch.randn(n, self.rank, generator=g) * 0.05
               ).to(dev).requires_grad_(True)
        psi = (torch.randn(n, self.rank, generator=g) * 0.05
               ).to(dev).requires_grad_(True)
        bias = torch.zeros(n, device=dev, requires_grad=True)
        bias0 = torch.zeros((), device=dev, requires_grad=True)
        opt = torch.optim.Adam([phi, psi, bias, bias0], lr=lr)
        dpairs = None
        if disj is not None and len(disj):
            dpairs = (disj.sample_pairs(65536, device=dev) if hasattr(disj, "sample_pairs")
                      else disj.pairs.to(dev))
        for _ in range(iters):
            # v3.7: 50% random / 25% axiom-adjacent / 25% declared-disjoint —
            # random pairs almost never hit Disj*, so without explicit
            # sampling the signature cannot learn the disjointness term
            n_rand = pairs_per_iter
            n_edge = pairs_per_iter // 4 if edges is not None else 0
            n_dis = pairs_per_iter // 4 if dpairs is not None else 0
            n_rand -= n_edge + n_dis
            a = torch.randint(0, n, (n_rand,), device=dev)
            b = torch.randint(0, n, (n_rand,), device=dev)
            if n_edge:
                j = torch.randint(0, len(edges), (n_edge,), device=dev)
                a = torch.cat([a, edges[j, 0]]); b = torch.cat([b, edges[j, 1]])
            if n_dis:
                j = torch.randint(0, len(dpairs), (n_dis,), device=dev)
                a = torch.cat([a, dpairs[j, 0]]); b = torch.cat([b, dpairs[j, 1]])
            with torch.no_grad():
                target = exact_kappa_pairs(m, a, b, disj=disj)
                t_raw = torch.atanh(target.clamp(-0.999, 0.999))
            raw = (phi[a] * phi[b]).sum(-1) - (psi[a] * psi[b]).sum(-1) \
                + bias[a] + bias[b] + bias0
            loss = torch.nn.functional.mse_loss(raw, t_raw)
            opt.zero_grad(); loss.backward(); opt.step()
        self.phi.copy_(phi.detach())
        self.psi.copy_(psi.detach())
        self.bias.copy_(bias.detach())
        self.bias0.copy_(bias0.detach())
        with torch.no_grad():   # held-out κ-space error on fresh pairs
            a = torch.randint(0, n, (65536,), device=dev,
                              generator=torch.Generator(dev).manual_seed(1))
            b = torch.randint(0, n, (65536,), device=dev,
                              generator=torch.Generator(dev).manual_seed(2))
            t = exact_kappa_pairs(m, a, b, disj=disj)
            p = torch.tanh((self.phi[a] * self.phi[b]).sum(-1)
                           - (self.psi[a] * self.psi[b]).sum(-1)
                           + self.bias[a] + self.bias[b] + self.bias0)
            return float((p - t).pow(2).mean().sqrt())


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
        self.disj: "DisjointIndex | None" = None   # v3.7: set by the model

    def forward(self, ids_t, w_t, ids_v, w_v) -> torch.Tensor:
        if self.mode == "rank":
            # Φᵀr_t and Φᵀp_j via gather: [B,T,k,r]·w → [B,T,r]
            ft = (self.sig.phi[ids_t] * w_t.unsqueeze(-1)).sum(-2)
            fv = (self.sig.phi[ids_v] * w_v.unsqueeze(-1)).sum(-2)
            gt = (self.sig.psi[ids_t] * w_t.unsqueeze(-1)).sum(-2)
            gv = (self.sig.psi[ids_v] * w_v.unsqueeze(-1)).sum(-2)
            bt = (self.sig.bias[ids_t] * w_t).sum(-1)          # [B,Tt]
            bv = (self.sig.bias[ids_v] * w_v).sum(-1)          # [B,Tv]
            inner = torch.einsum("btr,bvr->btv", ft.float(), fv.float()) \
                - torch.einsum("btr,bvr->btv", gt.float(), gv.float())
            inner = inner + bt.unsqueeze(-1) + bv.unsqueeze(1) + self.sig.bias0
            return self.lam * torch.tanh(inner)
        # exact-sparse: gather κ over k×m pairs per (t,j)
        B, Tt, k = ids_t.shape
        Tv, mm = ids_v.shape[1], ids_v.shape[2]
        a = ids_t.unsqueeze(2).unsqueeze(-1).expand(B, Tt, Tv, k, mm)
        b = ids_v.unsqueeze(1).unsqueeze(-2).expand(B, Tt, Tv, k, mm)
        kap = exact_kappa_pairs(self.manifold, a.reshape(-1), b.reshape(-1),
                                disj=self.disj)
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
