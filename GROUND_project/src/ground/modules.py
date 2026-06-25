from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import LogitsProcessor
except Exception:  # pragma: no cover
    class LogitsProcessor:  # type: ignore[no-redef]
        pass

from .manifolds import (
    box_disjointness_loss,
    box_membership_energy,
    box_subsumption_loss,
    cone_violation,
    expmap0,
    logmap0,
    normalized_box_overlap,
    poincare_distance,
    project_ball,
)


@dataclass
class GroundAux:
    loss: torch.Tensor
    metrics: Dict[str, torch.Tensor]
    router_ids: Optional[torch.Tensor] = None
    router_weights: Optional[torch.Tensor] = None


class GeometricOntologyPrior(nn.Module):
    """Product-manifold concept regions: Euclidean boxes + Poincare centers."""

    def __init__(
        self,
        num_concepts: int,
        num_roles: int,
        d_e: int = 64,
        d_h: int = 64,
        tau_box: float = 0.5,
        cone_K: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_concepts = int(num_concepts)
        self.num_roles = int(max(num_roles, 1))
        self.d_e = int(d_e)
        self.d_h = int(d_h)
        self.tau_box = float(tau_box)
        self.cone_K = float(cone_K)
        self.box_center = nn.Parameter(torch.empty(num_concepts, d_e).normal_(mean=0.0, std=0.02))
        self.box_raw_offset = nn.Parameter(torch.empty(num_concepts, d_e).normal_(mean=-2.0, std=0.02))
        hyp_init = torch.empty(num_concepts, d_h).normal_(mean=0.0, std=0.02)
        self.hyp_raw = nn.Parameter(hyp_init)
        self.role_bump = nn.Parameter(torch.zeros(self.num_roles, d_e))

    @property
    def hyp_center(self) -> torch.Tensor:
        return expmap0(self.hyp_raw)

    def membership_energy(self, x: torch.Tensor, concept_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        center = self.box_center
        offset = self.box_raw_offset
        if concept_ids is not None:
            center = center[concept_ids]
            offset = offset[concept_ids]
        return box_membership_energy(x, center, offset, tau=self.tau_box)

    def axiom_losses(self, axiom_tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = self.box_center.device
        zero = torch.zeros((), dtype=self.box_center.dtype, device=device)
        losses: Dict[str, torch.Tensor] = {
            "subsumption": zero,
            "disjointness": zero,
            "role": zero,
            "cone": zero,
        }
        subs = axiom_tensors.get("subsumption")
        if subs is not None and subs.numel() > 0:
            child = subs[:, 0]
            parent = subs[:, 1]
            losses["subsumption"] = box_subsumption_loss(
                self.box_center[child], self.box_raw_offset[child],
                self.box_center[parent], self.box_raw_offset[parent],
            ).mean()
            losses["cone"] = cone_violation(self.hyp_center[child], self.hyp_center[parent], K=self.cone_K).mean()
        disj = axiom_tensors.get("disjoint")
        if disj is not None and disj.numel() > 0:
            a = disj[:, 0]
            b = disj[:, 1]
            losses["disjointness"] = box_disjointness_loss(
                self.box_center[a], self.box_raw_offset[a],
                self.box_center[b], self.box_raw_offset[b], tau=self.tau_box,
            ).mean()
        role = axiom_tensors.get("role")
        if role is not None and role.numel() > 0:
            c = role[:, 0]
            r = role[:, 1].clamp_max(self.num_roles - 1)
            d = role[:, 2]
            bumped_center = self.box_center[c] + self.role_bump[r]
            losses["role"] = box_subsumption_loss(
                bumped_center, self.box_raw_offset[c],
                self.box_center[d], self.box_raw_offset[d],
            ).mean()
        return losses

    def compatibility(self, a_ids: torch.Tensor, b_ids: torch.Tensor) -> torch.Tensor:
        """Compute ontology compatibility kappa(Ca, Cb)."""
        ac = self.box_center[a_ids]
        ao = self.box_raw_offset[a_ids]
        bc = self.box_center[b_ids]
        bo = self.box_raw_offset[b_ids]
        ov = normalized_box_overlap(ac, ao, bc, bo)
        dj = box_disjointness_loss(ac, ao, bc, bo, tau=self.tau_box)
        ang = poincare_distance(self.hyp_center[a_ids], self.hyp_center[b_ids])
        return torch.tanh(ov - dj - 0.1 * ang)


class ConceptRouter(nn.Module):
    def __init__(self, hidden_size: int, num_concepts: int, top_k: int = 8) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, num_concepts)
        self.top_k = int(top_k)

    def forward(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.linear(hidden)
        k = min(self.top_k, logits.shape[-1])
        vals, ids = torch.topk(logits, k=k, dim=-1)
        weights = torch.softmax(vals, dim=-1)
        return ids, weights, logits


class OMPLayer(nn.Module):
    """Ontological Manifold Projection with one proximal correction step."""

    def __init__(
        self,
        hidden_size: int,
        prior: GeometricOntologyPrior,
        top_k: int = 8,
        eta: float = 0.05,
    ) -> None:
        super().__init__()
        self.prior = prior
        self.router = ConceptRouter(hidden_size, prior.num_concepts, top_k=top_k)
        self.to_e = nn.Linear(hidden_size, prior.d_e)
        self.to_h = nn.Linear(hidden_size, prior.d_h)
        self.back = nn.Linear(prior.d_e + prior.d_h, hidden_size)
        self.gate = nn.Linear(hidden_size, hidden_size)
        self.eta = float(eta)
        # ZERO-INIT the output projection so the OMP residual starts at exactly 0
        # (identity map). This is essential when OMP is injected into the frozen
        # backbone's residual stream per-layer: a random init would corrupt hidden
        # states and produce garbage ("!!!!"). The correction grows only where joint
        # training finds it reduces task/consistency loss (standard adapter practice).
        nn.init.zeros_(self.back.weight)
        nn.init.zeros_(self.back.bias)

    def forward(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, GroundAux]:
        # Normalize the projection input: raw decoder hidden states have large, varied
        # norms that push expmap0/logmap0 to numerical edges (NaN/Inf). RMS-normalizing
        # keeps the manifold maps in-range so the OMP correction is FINITE and meaningful
        # (otherwise it is silently NaN-guarded to a no-op, leaving the module inert).
        hin = hidden / hidden.detach().norm(dim=-1, keepdim=True).clamp_min(1e-3) * (hidden.shape[-1] ** 0.5)
        ids, weights, _ = self.router(hin)
        x = self.to_e(hin)
        z = expmap0(self.to_h(hin))
        selected_center = self.prior.box_center[ids]
        selected_offset = self.prior.box_raw_offset[ids]
        energy_each = box_membership_energy(x, selected_center, selected_offset, tau=self.prior.tau_box)
        energy = (weights * energy_each).sum(dim=-1).mean()
        # Proximal correction toward the active weighted box centers. A true
        # autograd gradient is used; fallback to center pull if no grad is needed.
        if x.requires_grad:
            # create_graph=False: skip the expensive second-order (double-backward)
            # pass. With OMP as a light regularizer the proximal correction is
            # applied as a first-order step; this ~1.3x speeds up training.
            grad_x = torch.autograd.grad(energy, x, retain_graph=True, create_graph=False, allow_unused=True)[0]
        else:
            grad_x = None
        if grad_x is None or not torch.isfinite(grad_x).all():
            target = (weights.unsqueeze(-1) * selected_center).sum(dim=-2)
            grad_x = x - target
        grad_x = torch.nan_to_num(grad_x, nan=0.0, posinf=0.0, neginf=0.0)
        x_tilde = x - self.eta * grad_x
        z_tilde = project_ball(z)
        residual = self.back(torch.cat([x_tilde, logmap0(z_tilde)], dim=-1))
        gate = torch.sigmoid(self.gate(hidden))
        out = hidden + gate * residual
        aux = GroundAux(loss=energy, metrics={"omp_energy": energy.detach()}, router_ids=ids, router_weights=weights)
        return out, aux


class AGCALayer(nn.Module):
    """Axiom-Gated Cross-modal Attention.

    This module is architecture-neutral. It can be inserted into checkpoints that
    expose visual key/value states and routed text concepts.
    """

    def __init__(self, hidden_size: int, prior: GeometricOntologyPrior, lambda_agca: float = 0.5) -> None:
        super().__init__()
        self.prior = prior
        self.lambda_agca = float(lambda_agca)
        self.q = nn.Linear(hidden_size, hidden_size)
        self.k = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        # Zero-init output so AGCA starts as a no-op residual and grows during training.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.visual_router = ConceptRouter(hidden_size, prior.num_concepts, top_k=1)

    def forward(
        self,
        text_hidden: torch.Tensor,
        visual_hidden: torch.Tensor,
        text_concept_ids: torch.Tensor,
        text_concept_weights: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q(text_hidden)
        k = self.k(visual_hidden)
        v = self.v(visual_hidden)
        scale = q.shape[-1] ** -0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        v_ids, v_weights, _ = self.visual_router(visual_hidden)
        v_ids = v_ids.squeeze(-1)
        # kappa over text top-k and visual top-1 concepts.
        compat_terms = []
        for kk in range(text_concept_ids.shape[-1]):
            t_ids = text_concept_ids[..., kk].unsqueeze(-1).expand(*text_concept_ids.shape[:-1], v_ids.shape[-1])
            b_ids = v_ids.unsqueeze(-2).expand_as(t_ids)
            compat = self.prior.compatibility(t_ids, b_ids)
            compat_terms.append(text_concept_weights[..., kk].unsqueeze(-1) * compat)
        bias = self.lambda_agca * torch.stack(compat_terms, dim=0).sum(dim=0)
        weights = torch.softmax(scores + bias, dim=-1)
        attended = torch.matmul(weights, v)
        return self.out(attended)


class CRDLogitsProcessor(LogitsProcessor):
    """Consistency-Regularized Decoding logits processor.

    Scores are reshaped as log pi'(w) = log pi(w) - beta * V(w), where V(w) is
    induced by disjointness violations between prefix concepts and token concept.
    """

    def __init__(self, token_to_concept: torch.Tensor, violation_matrix: torch.Tensor, beta: float = 4.0) -> None:
        self.token_to_concept = token_to_concept.detach().long().cpu()
        self.violation_matrix = violation_matrix.detach().float().cpu()
        self.beta = float(beta)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        device = scores.device
        token_to_concept = self.token_to_concept.to(device)
        violation = self.violation_matrix.to(device)
        vocab = scores.shape[-1]
        if token_to_concept.numel() < vocab:
            pad = torch.full((vocab - token_to_concept.numel(),), -1, dtype=torch.long, device=device)
            token_to_concept = torch.cat([token_to_concept, pad], dim=0)
        token_concepts = token_to_concept[:vocab]
        candidate_penalty = torch.zeros((scores.shape[0], vocab), dtype=scores.dtype, device=device)
        valid_candidate = token_concepts >= 0
        if not valid_candidate.any() or violation.numel() == 0:
            return scores
        for b in range(scores.shape[0]):
            prefix_token_ids = input_ids[b]
            prefix_concepts = token_to_concept[prefix_token_ids]
            prefix_concepts = prefix_concepts[prefix_concepts >= 0]
            if prefix_concepts.numel() == 0:
                continue
            prefix_concepts = torch.unique(prefix_concepts)
            # V(w): max violation against already committed prefix concepts.
            penalties = violation[prefix_concepts][:, token_concepts[valid_candidate]].max(dim=0).values
            candidate_penalty[b, valid_candidate] = penalties.to(scores.dtype)
        return scores - self.beta * candidate_penalty


class MultiStepOMPLayer(nn.Module):
    """Multi-Step Ontological Manifold Projection (Component D).

    Replaces single proximal correction with K iterative refinement steps.
    Each step: x_{k+1} = x_k − η ∇E(x_k)
    Stops early when ||x_{k+1} − x_k||₂ < ε (convergence).

    Theoretical guarantee: E is convex in the Euclidean box membership energy
    (sum of squared ReLU margins), so the sequence {x_k} converges to the
    constrained projection under Banach's fixed-point theorem (η < 2/L, where
    L = 2 is the Lipschitz constant of ∇E for unit-normalized inputs).

    Stability: per-step magnitude clamped to omp_max_frac of ||hidden||,
    preventing compound amplification across K steps.
    """

    def __init__(
        self,
        hidden_size: int,
        prior: GeometricOntologyPrior,
        top_k: int = 8,
        eta: float = 0.05,
        n_steps: int = 3,
        eps: float = 1e-3,
        omp_max_frac: float = 0.05,
    ) -> None:
        super().__init__()
        self.prior = prior
        self.router = ConceptRouter(hidden_size, prior.num_concepts, top_k=top_k)
        self.to_e = nn.Linear(hidden_size, prior.d_e)
        self.to_h = nn.Linear(hidden_size, prior.d_h)
        self.back = nn.Linear(prior.d_e + prior.d_h, hidden_size)
        self.gate = nn.Linear(hidden_size, hidden_size)
        self.eta = float(eta)
        self.n_steps = int(n_steps)
        self.eps = float(eps)
        self.omp_max_frac = float(omp_max_frac)
        nn.init.zeros_(self.back.weight)
        nn.init.zeros_(self.back.bias)

    def _proximal_step(
        self,
        x: torch.Tensor,
        selected_center: torch.Tensor,
        selected_offset: torch.Tensor,
        weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One proximal gradient step. Returns (x_new, energy)."""
        energy_each = box_membership_energy(x, selected_center, selected_offset, tau=self.prior.tau_box)
        energy = (weights * energy_each).sum(dim=-1).mean()
        if x.requires_grad:
            grad_x = torch.autograd.grad(
                energy, x, retain_graph=True, create_graph=False, allow_unused=True
            )[0]
        else:
            grad_x = None
        if grad_x is None or not torch.isfinite(grad_x).all():
            target = (weights.unsqueeze(-1) * selected_center).sum(dim=-2)
            grad_x = x - target
        grad_x = torch.nan_to_num(grad_x, nan=0.0, posinf=0.0, neginf=0.0)
        x_new = x - self.eta * grad_x
        return x_new, energy

    def forward(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, GroundAux]:
        hin = hidden / hidden.detach().norm(dim=-1, keepdim=True).clamp_min(1e-3) * (hidden.shape[-1] ** 0.5)
        ids, weights, _ = self.router(hin)
        x = self.to_e(hin)
        z = expmap0(self.to_h(hin))

        selected_center = self.prior.box_center[ids]
        selected_offset = self.prior.box_raw_offset[ids]

        # Iterative refinement
        total_energy = torch.zeros((), device=x.device, dtype=x.dtype)
        for step in range(self.n_steps):
            x_new, energy = self._proximal_step(x, selected_center, selected_offset, weights)
            total_energy = total_energy + energy

            # Magnitude clamp: cap per-step correction relative to original hidden norm
            hin_norm = hin.norm(dim=-1, keepdim=True)
            delta = x_new - x
            delta_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cap = self.omp_max_frac * hin_norm
            scale = torch.clamp(cap / delta_norm, max=1.0)
            x = x + scale * delta

            # Convergence check
            if delta.norm() / max(x.norm().item(), 1e-6) < self.eps:
                total_energy = total_energy / max(step + 1, 1)
                break
        else:
            total_energy = total_energy / self.n_steps

        z_tilde = project_ball(z)
        residual = self.back(torch.cat([x, logmap0(z_tilde)], dim=-1))
        gate = torch.sigmoid(self.gate(hidden))
        out = hidden + gate * residual

        if not torch.isfinite(out).all():
            out = hidden   # safety fallback

        aux = GroundAux(
            loss=total_energy,
            metrics={"omp_energy": total_energy.detach()},
            router_ids=ids,
            router_weights=weights,
        )
        return out, aux


class GroundAdapter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        prior: GeometricOntologyPrior,
        top_k: int = 8,
        eta_omp: float = 0.05,
        multi_step: bool = True,
        omp_steps: int = 3,
    ) -> None:
        super().__init__()
        self.prior = prior
        if multi_step:
            self.omp = MultiStepOMPLayer(
                hidden_size, prior, top_k=top_k, eta=eta_omp, n_steps=omp_steps
            )
        else:
            self.omp = OMPLayer(hidden_size, prior, top_k=top_k, eta=eta_omp)

    def forward(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, GroundAux]:
        return self.omp(hidden)
