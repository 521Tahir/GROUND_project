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
        zero = torch.zeros((), device=device)  # float32 for stability
        losses: Dict[str, torch.Tensor] = {
            "subsumption": zero,
            "disjointness": zero,
            "role": zero,
            "cone": zero,
        }
        # Force float32 — geometry ops overflow in bfloat16
        bc = self.box_center.float()
        bo = self.box_raw_offset.float()
        hc = self.hyp_center.float()
        rb = self.role_bump.float()
        subs = axiom_tensors.get("subsumption")
        if subs is not None and subs.numel() > 0:
            child = subs[:, 0]
            parent = subs[:, 1]
            losses["subsumption"] = box_subsumption_loss(
                bc[child], bo[child], bc[parent], bo[parent],
            ).mean()
            losses["cone"] = cone_violation(hc[child], hc[parent], K=self.cone_K).mean()
        disj = axiom_tensors.get("disjoint")
        if disj is not None and disj.numel() > 0:
            a = disj[:, 0]
            b = disj[:, 1]
            losses["disjointness"] = box_disjointness_loss(
                bc[a], bo[a], bc[b], bo[b], tau=self.tau_box,
            ).mean()
        role = axiom_tensors.get("role")
        if role is not None and role.numel() > 0:
            c = role[:, 0]
            r = role[:, 1].clamp_max(self.num_roles - 1)
            d = role[:, 2]
            bumped_center = bc[c] + rb[r]
            losses["role"] = box_subsumption_loss(
                bumped_center, bo[c], bc[d], bo[d],
            ).mean()
        return losses

    def compatibility(self, a_ids: torch.Tensor, b_ids: torch.Tensor) -> torch.Tensor:
        """Compute ontology compatibility kappa(Ca, Cb).

        Forces float32 for geometry ops — bfloat16 overflows in Poincare distance
        and softplus near extreme values, producing NaN gradients.
        """
        orig_dtype = self.box_center.dtype
        ac = self.box_center[a_ids].float()
        ao = self.box_raw_offset[a_ids].float()
        bc = self.box_center[b_ids].float()
        bo = self.box_raw_offset[b_ids].float()
        hc_a = self.hyp_center[a_ids].float()
        hc_b = self.hyp_center[b_ids].float()
        ov = normalized_box_overlap(ac, ao, bc, bo)
        dj = box_disjointness_loss(ac, ao, bc, bo, tau=self.tau_box)
        ang = poincare_distance(hc_a, hc_b)
        return torch.tanh(ov - dj - 0.1 * ang).to(orig_dtype)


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
        # Small-random init: non-zero so gradients flow through this path from step 1.
        # The gate (sigmoid(self.gate(hidden))) keeps the residual small initially.
        # Zero-init caused the dead-module problem: zero output → zero gradient → modules
        # never learned. (If loading a checkpoint with zeros, the fix script re-inits.)
        nn.init.normal_(self.back.weight, std=0.002)
        nn.init.zeros_(self.back.bias)

    def forward(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, GroundAux]:
        orig_dtype = hidden.dtype
        hin = hidden / hidden.detach().norm(dim=-1, keepdim=True).clamp_min(1e-3) * (hidden.shape[-1] ** 0.5)
        ids, weights, _ = self.router(hin)
        x = self.to_e(hin)
        z = expmap0(self.to_h(hin))
        # Geometry ops in float32 — bfloat16 overflows in softplus → NaN grad
        x_f32 = x.float()
        selected_center = self.prior.box_center[ids].float()
        selected_offset = self.prior.box_raw_offset[ids].float()
        weights_f32 = weights.float()
        energy_each = box_membership_energy(x_f32, selected_center, selected_offset, tau=self.prior.tau_box)
        energy = (weights_f32 * energy_each).sum(dim=-1).mean()
        if x_f32.requires_grad:
            grad_x = torch.autograd.grad(energy, x_f32, retain_graph=True, create_graph=False, allow_unused=True)[0]
        else:
            grad_x = None
        if grad_x is None or not torch.isfinite(grad_x).all():
            target = (weights_f32.unsqueeze(-1) * selected_center).sum(dim=-2)
            grad_x = x_f32 - target
        grad_x = torch.nan_to_num(grad_x, nan=0.0, posinf=0.0, neginf=0.0)
        x_tilde = x_f32 - self.eta * grad_x
        z_tilde = project_ball(z.float())
        cat_in = torch.cat([x_tilde, logmap0(z_tilde)], dim=-1).to(self.back.weight.dtype)
        residual = self.back(cat_in).to(orig_dtype)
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
        nn.init.normal_(self.out.weight, std=0.002)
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


class OMPLogitsProcessor(LogitsProcessor):
    """Apply adapter logit correction during base_model.generate().

    During model.forward() (POPE / forward-eval path), the correction
    adapter_logit_scale * lm_head(corrected - hidden) fires automatically.
    During base_model.generate() (all VQA datasets), it does not.

    This processor reads model._last_hook_hidden stored by the last OMP hook,
    re-runs the adapter (+ AGCA when full sequence is available), computes the
    logit delta, and adds it to scores — replicating the forward() correction.
    """

    def __init__(self, model: Any) -> None:
        self._model = model

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        m = self._model
        last_hs = getattr(m, '_last_hook_hidden', None)
        if last_hs is None:
            return scores
        scale = float(m.adapter_logit_scale)
        if abs(scale) < 1e-9:
            return scores
        device = scores.device
        dtype = scores.dtype
        h = last_hs.to(device=device, dtype=torch.float32)
        seq_len = h.shape[1]
        try:
            with torch.no_grad():
                corrected, aux = m.adapter(h)
                # Apply AGCA during prefill (seq_len > 1) when the full sequence
                # is present. Decode steps (seq_len == 1) skip AGCA since there
                # are no visual tokens in the single-token hidden state.
                if seq_len > 1 and m.agca is not None and input_ids is not None:
                    try:
                        agca_delta = m._apply_agca(h, aux, input_ids)
                        if torch.isfinite(agca_delta).all():
                            corrected = corrected + (
                                torch.tanh(m.agca_gate).to(corrected.dtype)
                                * agca_delta.to(corrected.dtype)
                            )
                    except Exception:
                        pass
                # Project delta through lm_head for last token position only
                delta = (corrected - h)[:, -1:, :]
                head = (
                    m.base_model.get_output_embeddings()
                    if hasattr(m.base_model, 'get_output_embeddings')
                    else getattr(m.base_model, 'lm_head', None)
                )
                if head is None:
                    return scores
                head_dtype = next(head.parameters()).dtype if list(head.parameters()) else dtype
                delta_logits = head(delta.to(head_dtype))  # (batch, 1, vocab)
        except Exception:
            return scores
        return scores + scale * delta_logits[:, 0, :].to(dtype)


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
        nn.init.normal_(self.back.weight, std=0.002)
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
        orig_dtype = hidden.dtype
        # Router and linear projections run in their native dtype
        hin = hidden / hidden.detach().norm(dim=-1, keepdim=True).clamp_min(1e-3) * (hidden.shape[-1] ** 0.5)
        ids, weights, _ = self.router(hin)
        x = self.to_e(hin)
        z = expmap0(self.to_h(hin))

        # Geometry ops need float32 — bfloat16 softplus/expmap overflows → NaN grad
        x_f32 = x.float()
        z_f32 = z.float()
        weights_f32 = weights.float()
        selected_center = self.prior.box_center[ids].float()
        selected_offset = self.prior.box_raw_offset[ids].float()

        # Iterative refinement in float32
        total_energy = torch.zeros((), device=x.device, dtype=torch.float32)
        hin_norm = hin.detach().float().norm(dim=-1, keepdim=True)
        for step in range(self.n_steps):
            x_new, energy = self._proximal_step(x_f32, selected_center, selected_offset, weights_f32)
            total_energy = total_energy + energy

            delta = x_new - x_f32
            delta_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cap = self.omp_max_frac * hin_norm
            scale = torch.clamp(cap / delta_norm, max=1.0)
            x_f32 = x_f32 + scale * delta

            if delta.norm() / max(x_f32.norm().item(), 1e-6) < self.eps:
                total_energy = total_energy / max(step + 1, 1)
                break
        else:
            total_energy = total_energy / self.n_steps

        z_tilde = project_ball(z_f32)
        h_fac = logmap0(z_tilde)
        # Geometry ablation switch (Table 6 axes 5-7): mask one factor of the
        # product manifold. None (default) = product; "euclidean" = boxes only;
        # "hyperbolic" = cones only. Set via `omp.geometry_mask = ...`.
        gm = getattr(self, "geometry_mask", None)
        if gm == "euclidean":
            h_fac = torch.zeros_like(h_fac)
        elif gm == "hyperbolic":
            x_f32 = torch.zeros_like(x_f32)
        cat_in = torch.cat([x_f32, h_fac], dim=-1).to(self.back.weight.dtype)
        residual = self.back(cat_in).to(orig_dtype)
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


class AGCALayerV2(nn.Module):
    """AGCA v2 — supports additive, multiplicative, and masking ontology gating.

    Method 1 (multiplicative):
        attn_weights = softmax(QK/sqrt(d)) * compat_matrix
        This re-weights attention proportional to ontology compatibility κ.

    Method 2 (masking):
        attn_weights = softmax(QK/sqrt(d))
        incompatible visual regions are masked with -inf before softmax.

    The original "additive" mode (AGCALayer) is method=0.

    Parameters
    ----------
    method : int
        0 = additive (original),  1 = multiplicative,  2 = masking
    disjoint_threshold : float
        In masking mode, visual positions with compatibility < -threshold are hard-masked.
    """

    def __init__(
        self,
        hidden_size: int,
        prior: "GeometricOntologyPrior",
        lambda_agca: float = 0.5,
        method: int = 1,
        disjoint_threshold: float = 0.2,
    ) -> None:
        super().__init__()
        self.prior = prior
        self.lambda_agca = float(lambda_agca)
        self.method = int(method)
        self.disjoint_threshold = float(disjoint_threshold)

        self.q = nn.Linear(hidden_size, hidden_size)
        self.k = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        nn.init.normal_(self.out.weight, std=0.002)
        nn.init.zeros_(self.out.bias)
        self.visual_router = ConceptRouter(hidden_size, prior.num_concepts, top_k=1)

    def _compat_bias(
        self,
        text_concept_ids: torch.Tensor,    # [B, K]
        text_concept_weights: torch.Tensor, # [B, K]
        v_ids: torch.Tensor,               # [B, Nv, 1] or [B, Nv]
    ) -> torch.Tensor:
        """Compute [B, Nt, Nv] compatibility bias matrix."""
        # v_ids: [B, Nv, 1] → [B, Nv]
        v_ids_2d = v_ids.squeeze(-1) if v_ids.dim() == 3 else v_ids
        B, K = text_concept_ids.shape
        Nv = v_ids_2d.shape[1] if v_ids_2d.dim() == 2 else 1

        # [B, K, Nv] compatibility — use text_concept_weights dtype
        w_dtype = text_concept_weights.dtype
        bias = torch.zeros(B, K, Nv, device=text_concept_ids.device, dtype=w_dtype)
        for k in range(K):
            t_ids = text_concept_ids[:, k]              # [B]
            for b in range(B):
                b_ids = v_ids_2d[b] if v_ids_2d.dim() == 2 else v_ids_2d
                t_exp = t_ids[b:b+1].expand(b_ids.shape)
                compat = self.prior.compatibility(t_exp, b_ids).to(w_dtype)  # [Nv]
                bias[b, k, :compat.shape[0]] = compat * text_concept_weights[b, k]

        return bias.sum(dim=1)  # [B, Nv] → expanded to [B, Nt, Nv] in forward

    def forward(
        self,
        text_hidden: torch.Tensor,           # [B, Nt, H]
        visual_hidden: torch.Tensor,          # [B, Nv, H]
        text_concept_ids: torch.Tensor,       # [B, K]
        text_concept_weights: torch.Tensor,   # [B, K]
    ) -> torch.Tensor:
        # Cast inputs to module weight dtype to avoid bfloat16/float32 mismatches
        orig_dtype = text_hidden.dtype
        w_dtype = self.q.weight.dtype
        text_hidden = text_hidden.to(w_dtype)
        visual_hidden = visual_hidden.to(w_dtype)
        text_concept_weights = text_concept_weights.to(w_dtype)
        q = self.q(text_hidden)               # [B, Nt, H]
        k = self.k(visual_hidden)             # [B, Nv, H]
        v = self.v(visual_hidden)             # [B, Nv, H]
        scale = q.shape[-1] ** -0.5

        raw_scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [B, Nt, Nv]

        v_ids, _, _ = self.visual_router(visual_hidden)   # [B, Nv, 1]

        if self.method == 0:
            # Original additive bias
            compat = self._compat_bias(text_concept_ids, text_concept_weights, v_ids)
            bias = self.lambda_agca * compat.unsqueeze(1).expand_as(raw_scores)
            weights = torch.softmax(raw_scores + bias, dim=-1)

        elif self.method == 1:
            # Multiplicative: attn * compat (re-weight, then re-normalise)
            weights_pre = torch.softmax(raw_scores, dim=-1)         # [B, Nt, Nv]
            compat = self._compat_bias(text_concept_ids, text_concept_weights, v_ids)
            # compat in [-1,1]; shift to [0,2] for multiplicative gate
            compat_gate = (1.0 + self.lambda_agca * compat.unsqueeze(1))
            weights = weights_pre * compat_gate.clamp(min=0.0)
            # Re-normalise to stay in probability simplex
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        else:
            # Masking: hard-suppress visually incompatible positions before softmax
            compat = self._compat_bias(text_concept_ids, text_concept_weights, v_ids)
            # [B, Nv] → [B, Nt, Nv]
            incompatible = (compat < -self.disjoint_threshold).unsqueeze(1).expand_as(raw_scores)
            masked_scores = raw_scores.masked_fill(incompatible, -1e9)
            weights = torch.softmax(masked_scores, dim=-1)

        attended = torch.matmul(weights, v)
        return self.out(attended).to(orig_dtype)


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
