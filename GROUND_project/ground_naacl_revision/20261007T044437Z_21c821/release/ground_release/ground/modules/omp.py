"""Ontological Manifold Projection — METHODOLOGY v2.0.0 §4, Eq. (8)–(12).

One Riemannian proximal-descent step on the active-axiom energy, gated back
into the decoder residual stream. The active set A_t contains only axioms
incident to the routed concepts — O(k·ā), independent of |ontology|.

Gate telemetry (load-bearing per §4): running mean of g_t is tracked and must
be logged every run. g→0 means the ontology contributes nothing; g→1 means
OMP may be overriding perception.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..geometry import boxes, hyperbolic as hyp
from ..geometry.manifold import ProductManifoldOntology
from .router import ConceptRouter


class AxiomIndex:
    """Per-concept adjacency over the training T-Box, for O(k·ā) gathering.

    Built once from id tensors {'sub':[n,2],'disj':[n,2],'role':[n,3]}.
    """

    def __init__(self, axioms: Dict[str, torch.Tensor], n_concepts: int,
                 max_per_concept: int = 32):
        self.max_per = max_per_concept
        # For each concept: lists of (kind, other, role) — kind 0=sub-child,
        # 1=sub-parent, 2=disj, 3=role-head
        adj = [[] for _ in range(n_concepts)]
        for h, t in axioms.get("sub", torch.empty(0, 2, dtype=torch.long)).tolist():
            adj[h].append((0, t, 0))
            adj[t].append((1, h, 0))
        for h, t in axioms.get("disj", torch.empty(0, 2, dtype=torch.long)).tolist():
            adj[h].append((2, t, 0))
            adj[t].append((2, h, 0))
        for h, r, t in axioms.get("role", torch.empty(0, 3, dtype=torch.long)).tolist():
            adj[h].append((3, t, r))
        kind = torch.zeros(n_concepts, max_per_concept, dtype=torch.long)
        other = torch.zeros(n_concepts, max_per_concept, dtype=torch.long)
        role = torch.zeros(n_concepts, max_per_concept, dtype=torch.long)
        mask = torch.zeros(n_concepts, max_per_concept, dtype=torch.bool)
        for c, lst in enumerate(adj):
            for j, (k_, o, r_) in enumerate(lst[:max_per_concept]):
                kind[c, j], other[c, j], role[c, j], mask[c, j] = k_, o, r_, True
        self.kind, self.other, self.role, self.mask = kind, other, role, mask
        self.mean_degree = float(mask.float().sum(-1).mean())

    def to(self, device):
        for name in ("kind", "other", "role", "mask"):
            setattr(self, name, getattr(self, name).to(device))
        return self


class OMP(nn.Module):
    """Eq. (9)–(12). Operates on decoder hidden states [B, T, H]."""

    def __init__(self, hidden_size: int, manifold: ProductManifoldOntology,
                 axiom_index: AxiomIndex, top_k: int = 8, eta_init: float = 0.05,
                 caoc: bool = False, caoc_mode: str = "conf",
                 soc_kappa_init: float = 1.0,
                 router_anchor: Optional[torch.Tensor] = None,
                 router_rank: int = 64, steer: str = "writeback"):
        super().__init__()
        self.manifold = manifold
        # v4.0 POES: "pullback" steers h along −∇_h E_O (no learned write-back);
        # "writeback" is the v2/v3 gated W_b path (kept for the ablation row)
        assert steer in ("writeback", "pullback")
        self.steer = steer
        self.text_only = True          # v4.1.4: never steer visual positions
        self._ctx_vis_mask = None
        self.index = axiom_index
        # v3.3: anchored+abstaining router when an LM-head anchor is given
        self.router = ConceptRouter(hidden_size, manifold.n_concepts, top_k,
                                    anchor=router_anchor, rank=router_rank)
        # Selective Ontological Correction — the write-back is modulated per
        # token by how *decisively* the router grounds that token.
        #
        # v3.0 "conf": down-scale by (top-1 weight)^gamma. Found to be a near
        #   no-op: the renormalized top-1 weight saturates ~1 on most tokens
        #   so the gamma gradient vanishes and gamma never leaves its init;
        #   GROUND+CAOC collapsed onto GROUND-TL (DEFICIT_ANALYSIS D6).
        # v3.1 "margin"/"entropy": scale by a *non-saturating* decisiveness
        #   discriminator d in [0,1] (routing margin w0-w1, or 1-normalized
        #   entropy), mean-centred per sequence and exponentiated so it can
        #   BOTH amplify (high-d object/attribute tokens, where hallucination
        #   originates) and suppress (low-d diffuse reasoning tokens):
        #       s = clamp(exp(kappa * (d - mean_t d)), 0.2, 5.0).
        #   Unlike v3.0 this pushes correction ABOVE the uniform-gate level on
        #   grounded tokens, which is required to beat the merged-backbone
        #   hallucination ceiling that the down-only form could not.
        self.caoc = caoc
        self.caoc_mode = (caoc_mode if caoc else "conf")
        self.caoc_gamma = nn.Parameter(torch.tensor(1.0))            # v3.0
        self.soc_kappa = nn.Parameter(torch.tensor(float(soc_kappa_init)))  # v3.1
        d_e, d_h = manifold.d_e, manifold.d_h
        self.w_e = nn.Linear(hidden_size, d_e)
        # 2.0.10/2.0.11: match the Euclidean projection to the compiled box
        # coordinate field. Unbounded w_e sat ~30x outside the boxes (slack
        # -15.5); tanh*scale saturated to the hypercube corners (slack -3.07
        # ~= -scale exactly). LayerNorm keeps pre-activations in a trainable
        # regime; gamma/beta init from the manifold's own statistics puts
        # the projection INSIDE the box population from step 0.
        self.x_norm = nn.LayerNorm(d_e)
        with torch.no_grad():
            self.x_norm.weight.fill_(float(manifold.cen.std()))
            self.x_norm.bias.copy_(manifold.cen.mean(dim=0).float())
        self.use_xnorm = True   # pre-2.0.11 checkpoints bypass (vintage)
        self.w_h = nn.Linear(hidden_size, d_h)
        self.w_b = nn.Linear(d_e + d_h, hidden_size)
        self.w_g = nn.Linear(hidden_size, hidden_size)
        self.log_eta = nn.Parameter(torch.log(torch.tensor(eta_init)))
        nn.init.normal_(self.w_b.weight, std=0.02)
        nn.init.zeros_(self.w_b.bias)
        # gate telemetry
        self.register_buffer("gate_running_mean", torch.tensor(0.0))
        self.register_buffer("gate_updates", torch.tensor(0.0))

    # ------------------------------------------------------------------
    def _energy(self, x: torch.Tensor, z: torch.Tensor, ids: torch.Tensor,
                w: torch.Tensor) -> torch.Tensor:
        """Eq. (10): routed membership + active-axiom penalties at ξ=(x,z).

        x: [B,T,dE] fp32; z: [B,T,dH]; ids/w: [B,T,k].
        """
        m = self.manifold
        cen, off = m.cen[ids].float(), m.off[ids].float()          # [B,T,k,dE]
        e_mem = (w * boxes.box_energy(x.unsqueeze(-2), cen, off,
                                      tau=m.tau_box)).sum(-1)
        # active axioms of the routed concepts (top-1..k gathered)
        kind = self.index.kind[ids]        # [B,T,k,P]
        other = self.index.other[ids]
        mask = self.index.mask[ids]
        oc, oo = m.cen[other].float(), m.off[other].float()        # [B,T,k,P,dE]
        x_ = x.unsqueeze(-2).unsqueeze(-2)                          # [B,T,1,1,dE]
        # subsumption (as child): point should also be in the parent box
        e_sub = boxes.box_energy(x_, oc, oo, tau=m.tau_box)
        # disjointness: point should NOT be in the other box → hinge on energy
        e_dis = torch.relu(0.5 - boxes.box_energy(x_, oc, oo, tau=m.tau_box))
        e_ax = torch.where(kind == 1, torch.zeros_like(e_sub),
                           torch.where(kind == 2, e_dis, e_sub))
        e_ax = (e_ax * mask.float() * w.unsqueeze(-1)).sum((-1, -2))
        # hyperbolic: pull toward routed concepts' cones (top-1 only, cheap)
        c1 = ids[..., 0]
        cc = m.curvature(c1)
        u_c = hyp.project_ball(m.u[c1].float(), cc.float())
        e_cone = hyp.cone_loss(z, u_c, cc.float(), K=m.cone_k)
        return e_mem + e_ax + 0.1 * e_cone

    def project(self, h32: torch.Tensor, ids: torch.Tensor):
        """ξ = P(h): Euclidean box coordinates x and Poincaré point z."""
        x = self.x_norm(self.w_e(h32)) if self.use_xnorm else self.w_e(h32)
        c1 = self.manifold.curvature(ids[..., 0]).float()
        z = hyp.expmap0(self.w_h(h32), c1)
        return x, z, c1

    def forward_identity(self, h: torch.Tensor):
        """η = 0 inference fast path (2026-09-21, METHODOLOGY 4.2.3): with the
        steering step exactly zero the pullback correction is identically zero
        (corr = −0·‖h‖·dirn), so h_out ≡ h and the corrected point is P(h). Skip
        the autograd pass through P and E_O and return exactly what forward()
        returns for η = 0 — same ids/weights/route_p/x_corr/z_corr. Never used
        in training or when η ≠ 0 (guarded by the wrapper)."""
        h32 = h.float()
        ids, w = self.router(h32)
        route_p = getattr(self.router, "last_route_p", None)
        with torch.no_grad():
            x_t, z_t, _ = self.project(h32, ids)
        zero = torch.zeros((), device=h.device)
        aux = {"ids": ids, "weights": w, "x_corr": x_t, "z_corr": z_t,
               "gate_mean": zero, "energy": zero, "pullback_norm": zero}
        if route_p is not None:
            aux["route_p"] = route_p
            aux["route_p_mean"] = route_p.detach().mean()
        return h, aux

    def _forward_pullback(self, h, h32, ids, w, route_p, vg_disagree=None):
        """v4.0 POES — Pullback Ontological Energy Steering (METHODOLOGY §4′):

            g_t   = ∇_{h_t} E_O(P(h_t) | A)          (autograd through P)
            h'_t  = h_t − η_t ‖h_t‖ · g_t / (‖g_t‖ + ε),   η_t = η₀ · p_t · g_vis

        The correction DIRECTION is the pullback of the ontology energy through
        the projection: there is no learned matrix that could reinterpret the
        manifold correction as free capacity, so permuting the T-Box permutes
        the energy and hence the direction (tests/test_poes.py). ‖h_t‖-relative
        step keeps η₀ scale-free across layers."""
        with torch.enable_grad():
            h_g = h32.detach().requires_grad_(True)
            x, z, c1 = self.project(h_g, ids)
            energy = self._energy(x, z, ids, w.float()).sum()
            (g_h,) = torch.autograd.grad(energy, h_g, create_graph=self.training)
        eta = self.log_eta.exp().float()
        step = eta * h32.detach().norm(dim=-1, keepdim=True)
        dirn = g_h / (g_h.norm(dim=-1, keepdim=True) + 1e-6)
        corr = -step * dirn
        if route_p is not None:                        # abstain gate g_unc
            corr = corr * route_p.unsqueeze(-1).to(corr.dtype)
        # v4.1.4: POES steers TEXT positions only. Visual tokens are the
        # evidence the ABox reads (Eq. 20′); steering them at layers 20–27
        # degraded the lens (claim AUC 0.944 → 0.896 on the same router).
        vm = getattr(self, "_ctx_vis_mask", None)
        if vm is not None and vm.shape[:2] == corr.shape[:2] and self.text_only:
            corr = corr.masked_fill(vm.unsqueeze(-1), 0.0)
        g_vis = self._ctx_gate if hasattr(self, "_ctx_gate") else None
        if g_vis is not None and g_vis.shape[:2] == corr.shape[:2]:
            corr = corr * g_vis.unsqueeze(-1).to(corr.dtype)   # visual evidence gate
        h_out = h + corr.to(h.dtype)
        # corrected manifold point = projection of the STEERED state
        x_t, z_t, _ = self.project(h_out.float(), ids)
        aux = {"ids": ids, "weights": w, "x_corr": x_t, "z_corr": z_t,
               "gate_mean": step.detach().mean(), "energy": energy.detach(),
               "pullback_norm": g_h.detach().norm(dim=-1).mean()}
        if route_p is not None:
            aux["route_p"] = route_p
            aux["route_p_mean"] = route_p.detach().mean()
        return h_out, aux

    def _forward_pullback_off(self, h, h32, ids, w, route_p):
        """E4 train-OFF: identity update with a differentiable projection (membership loss trains P)."""
        x_t, z_t, c1 = self.project(h32, ids)
        with torch.no_grad():
            energy = self._energy(x_t.detach(), z_t.detach(), ids, w.float()).sum()
        zero = torch.zeros((), device=h.device)
        aux = {"ids": ids, "weights": w, "x_corr": x_t, "z_corr": z_t,
               "gate_mean": zero, "energy": energy.detach(), "pullback_norm": zero}
        if route_p is not None:
            aux["route_p"] = route_p
            aux["route_p_mean"] = route_p.detach().mean()
        return h, aux

    def forward(self, h: torch.Tensor, vg_disagree: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """h: [B,T,H] → (h_out, aux). aux carries router ids/weights, the
        corrected manifold point (for CRD/certificate), and gate stats.

        vg_disagree ([B,T] in [0,1], v3.2 VGC mode): per-token text↔vision
        ontological disagreement supplied by the wrapper (it owns vis_router +
        signatures). High where the token names a concept the image does not
        support — i.e. where object hallucination originates."""
        h32 = h.float()          # decoder streams arrive bf16; OMP is fp32
        ids, w = self.router(h32)
        route_p = getattr(self.router, "last_route_p", None)   # v3.3 LAR gate
        if self.steer == "pullback":
            if getattr(self, "train_poes_off", False) and self.training:
                # E4 (NAACL revision, 2026-10-07): POES train-OFF arm — the projection P is trained
                # (membership hinge on x_corr = P(h)) but NO steering step is applied during training;
                # log_eta receives no gradient. Inference may still apply a step (GROUND_POES_ETA).
                return self._forward_pullback_off(h, h32, ids, w, route_p)
            return self._forward_pullback(h, h32, ids, w, route_p, vg_disagree)
        x = self.x_norm(self.w_e(h32)) if self.use_xnorm \
            else self.w_e(h32)
        c1 = self.manifold.curvature(ids[..., 0]).float()
        z = hyp.expmap0(self.w_h(h32), c1)

        # Eq. (11): one Riemannian proximal-descent step
        with torch.enable_grad():
            x_g = x.detach().requires_grad_(True)
            z_g = z.detach().requires_grad_(True)
            energy = self._energy(x_g, z_g, ids, w.float()).sum()
            gx, gz = torch.autograd.grad(energy, (x_g, z_g), create_graph=self.training)
        eta = self.log_eta.exp().float()
        x_t = x - eta * gx
        # Riemannian rescale on the ball: conformal factor λ = 2/(1−c||z||²)
        lam = 2.0 / (1.0 - c1 * (z * z).sum(-1, keepdim=True)).clamp_min(1e-4)
        z_t = hyp.project_ball(z - eta * gz / lam.pow(2), c1)

        # Eq. (12): gated write-back.
        # CAOC (v3.0, METHODOLOGY §4.4): scale the correction per position by
        # the router's top-1 concept confidence, so ontology-grounded tokens
        # (object/attribute names — where hallucination originates) are
        # strongly corrected while low-confidence reasoning tokens pass
        # through almost unconstrained. This decouples "constrain generation"
        # from "suppress reasoning", the tension that forced modules-only vs
        # finetuned configs apart. conf∈[0,1] is the top-1 router weight;
        # a learnable sharpness γ (softplus) lets training set selectivity.
        feats = torch.cat([x_t, hyp.logmap0(z_t, c1)], dim=-1)
        gate = torch.sigmoid(self.w_g(h32))
        corr = gate * self.w_b(feats)
        soc_scale = None
        if self.caoc:
            if self.caoc_mode == "conf":                       # v3.0 (legacy)
                conf = w[..., 0].clamp(0.0, 1.0).unsqueeze(-1)  # [B,T,1]
                gamma = torch.nn.functional.softplus(self.caoc_gamma)
                scale = conf.pow(gamma)
            else:                                              # v3.1 SOC / v3.2 VGC
                if self.caoc_mode == "vgdis":
                    # v3.2 VGC: discriminator is text↔vision disagreement,
                    # supplied by the wrapper. Independent of the (task-LoRA-
                    # shifted) text states that make router self-confidence
                    # uninformative. When absent (text-only / no image) the
                    # correction is left un-modulated (identity).
                    if vg_disagree is None:
                        scale = torch.ones_like(corr[..., :1])
                    else:
                        d = vg_disagree.float().clamp(0.0, 1.0)
                        d_ref = d.mean(dim=-1, keepdim=True).detach()
                        kappa = torch.nn.functional.softplus(self.soc_kappa)
                        scale = torch.exp(kappa * (d - d_ref)).clamp(0.2, 5.0
                                                                     ).unsqueeze(-1)
                        soc_scale = scale
                else:
                    if self.caoc_mode == "entropy":
                        p = w.float().clamp_min(1e-9)
                        H = -(p * p.log()).sum(-1)             # [B,T]
                        d = 1.0 - H / math.log(max(2, w.shape[-1]))
                    else:                                      # "margin"
                        d = ((w[..., 0] - w[..., 1]) if w.shape[-1] > 1
                             else w[..., 0]).float().clamp(0.0, 1.0)
                    # mean-centre over tokens (detached reference keeps the
                    # per-sequence correction budget ~fixed; kappa only
                    # *redistributes* correction toward decisive tokens)
                    d_ref = d.mean(dim=-1, keepdim=True).detach()
                    kappa = torch.nn.functional.softplus(self.soc_kappa)
                    scale = torch.exp(kappa * (d - d_ref)).clamp(0.2, 5.0
                                                                 ).unsqueeze(-1)
                    soc_scale = scale
            corr = corr * scale.to(corr.dtype)
        if route_p is not None:
            # v3.3 LAR: router-native abstain — tokens that name no concept
            # receive (almost) no ontological correction.
            corr = corr * route_p.unsqueeze(-1).to(corr.dtype)
        h_out = h + corr.to(h.dtype)

        if self.training:
            with torch.no_grad():
                gm = gate.mean()
                n = self.gate_updates + 1
                self.gate_running_mean.mul_((n - 1) / n).add_(gm / n)
                self.gate_updates.fill_(n)
        aux = {"ids": ids, "weights": w, "x_corr": x_t, "z_corr": z_t,
               "gate_mean": gate.detach().mean(), "energy": energy.detach()}
        if soc_scale is not None:
            aux["soc_scale_mean"] = soc_scale.detach().mean()
            aux["soc_scale_std"] = soc_scale.detach().std()
        if route_p is not None:
            aux["route_p"] = route_p
            aux["route_p_mean"] = route_p.detach().mean()
        return h_out, aux
