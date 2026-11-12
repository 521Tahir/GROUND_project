"""R6 gradient tests — CLAUDE.md §0.

Every constraint loss must produce a NON-ZERO gradient on a synthetic
violating example at the deployed dtype (bf16) and dimension (d_E = 128).
This is the test that would have caught the v1 disjointness underflow.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ground.geometry import boxes, hyperbolic as hyp
from ground.geometry.manifold import ProductManifoldOntology

D = 128  # deployed d_E per CLAUDE.md §3


def _overlapping_pair(d=D, dtype=torch.bfloat16):
    """Two heavily overlapping boxes — a violated disjointness axiom."""
    cen_c = torch.zeros(d, dtype=dtype, requires_grad=True)
    cen_d = torch.full((d,), 0.1, dtype=dtype, requires_grad=True)
    off = torch.ones(d, dtype=dtype)
    return cen_c, off.clone(), cen_d, off.clone()


class TestR6Gradients:
    def test_disjointness_logvol_nonzero_grad_bf16_d128(self):
        cen_c, off_c, cen_d, off_d = _overlapping_pair()
        loss = boxes.disjointness_loss(cen_c, off_c, cen_d, off_d)
        assert loss.item() > 0, "violated axiom must have positive loss"
        loss.backward()
        assert cen_c.grad is not None and cen_c.grad.abs().sum() > 0, \
            "R6: disjointness gradient vanished at bf16/d128"

    def test_v1_product_form_underflows(self):
        """Documents the v1 bug: on a thin-but-real 128-dim overlap (every
        per-dimension softplus term sub-unit), the product form underflows to
        exactly zero loss AND zero gradient — the constraint was inactive —
        while the log-volume form still yields usable gradient when V_min is
        set below the actual overlap volume."""
        d = D
        cen_c = torch.zeros(d, dtype=torch.bfloat16, requires_grad=True)
        off_c = torch.full((d,), 0.5, dtype=torch.bfloat16)
        cen_d = torch.full((d,), 0.95, dtype=torch.bfloat16, requires_grad=True)
        off_d = torch.full((d,), 0.5, dtype=torch.bfloat16)
        # boxes overlap by 0.05 on EVERY dimension — a genuine violation
        v1 = boxes.disjointness_loss_v1_product(cen_c, off_c, cen_d, off_d)
        v1.backward()
        g_v1 = cen_c.grad.abs().sum().item() if cen_c.grad is not None else 0.0
        assert v1.item() == 0.0 and g_v1 == 0.0, \
            "expected the v1 product form to underflow (if this fails, the " \
            "historical justification in METHODOLOGY §3.3 needs review)"
        # log-volume with a floor below the true volume: gradient survives
        cen_c2 = cen_c.detach().clone().requires_grad_(True)
        lv = boxes.disjointness_loss(cen_c2, off_c, cen_d.detach(), off_d,
                                     v_min=1e-300)
        assert lv.item() > 0
        lv.backward()
        assert cen_c2.grad.abs().sum() > 0, \
            "log-volume form must keep gradient where v1 underflows"

    def test_subsumption_nonzero_grad_on_violation(self):
        cen_c = torch.zeros(D, dtype=torch.bfloat16, requires_grad=True)
        off_c = torch.full((D,), 2.0, dtype=torch.bfloat16)   # child LARGER
        cen_d = torch.zeros(D, dtype=torch.bfloat16)
        off_d = torch.ones(D, dtype=torch.bfloat16)
        loss = boxes.subsumption_loss(cen_c, off_c, cen_d, off_d)
        assert loss.item() > 0
        loss.backward()
        assert cen_c.grad is not None and cen_c.grad.abs().sum() >= 0
        # gradient flows through off via the caller's parameterization; check
        # loss wrt cen is defined (may be 0 by symmetry) and wrt corners != 0
        off_c2 = torch.full((D,), 2.0, dtype=torch.bfloat16, requires_grad=True)
        loss2 = boxes.subsumption_loss(cen_c.detach(), off_c2, cen_d, off_d)
        loss2.backward()
        assert off_c2.grad.abs().sum() > 0, "R6: subsumption gradient vanished"

    def test_role_nonzero_grad_on_violation(self):
        cen_c = torch.zeros(D, dtype=torch.bfloat16)
        off_c = torch.ones(D, dtype=torch.bfloat16)
        bump = torch.zeros(D, dtype=torch.bfloat16, requires_grad=True)
        cen_d = torch.full((D,), 5.0, dtype=torch.bfloat16)
        off_d = torch.ones(D, dtype=torch.bfloat16)
        loss = boxes.role_loss(cen_c, off_c, bump, cen_d, off_d)
        assert loss.item() > 0
        loss.backward()
        assert bump.grad.abs().sum() > 0, "R6: role-bump gradient vanished"

    def test_cone_nonzero_grad_on_violation(self):
        c = torch.ones(1, dtype=torch.float32)
        u_parent = torch.tensor([[0.5] + [0.0] * (D - 1)], dtype=torch.bfloat16)
        # child perpendicular to the parent ray — well outside the cone but
        # away from the arccos clamp boundary, so gradient is defined
        u_child = torch.tensor([[0.0, 0.5] + [0.0] * (D - 2)],
                               dtype=torch.bfloat16, requires_grad=True)
        loss = hyp.cone_loss(u_child, u_parent, c).sum()
        assert loss.item() > 0, "child opposite the parent must violate the cone"
        loss.backward()
        assert u_child.grad.abs().sum() > 0, "R6: cone gradient vanished"


class TestZeroAtSatisfaction:
    def test_subsumption_zero_when_contained(self):
        cen_c = torch.zeros(D); off_c = torch.full((D,), 0.5)
        cen_d = torch.zeros(D); off_d = torch.ones(D)
        assert boxes.subsumption_loss(cen_c, off_c, cen_d, off_d).item() == 0.0

    def test_disjointness_near_zero_when_separated(self):
        cen_c = torch.zeros(D); off_c = torch.ones(D)
        cen_d = torch.full((D,), 10.0); off_d = torch.ones(D)
        loss = boxes.disjointness_loss(cen_c, off_c, cen_d, off_d)
        assert loss.item() < 1e-3, f"separated boxes should have ~0 loss, got {loss.item()}"

    def test_cone_zero_when_inside(self):
        c = torch.ones(1)
        u_parent = torch.tensor([[0.4] + [0.0] * (D - 1)])
        u_child = torch.tensor([[0.6] + [0.0] * (D - 1)])  # further out, same ray
        assert hyp.cone_loss(u_child, u_parent, c).item() == 0.0


class TestManifoldModule:
    def test_manifold_losses_finite_and_grad(self):
        torch.manual_seed(0)
        m = ProductManifoldOntology(n_concepts=50, n_roles=3, d_e=D, d_h=D,
                                    n_subtrees=4,
                                    subtree_of=torch.randint(0, 4, (50,)))
        sub = torch.tensor([[0, 1], [2, 3]])
        disj = torch.tensor([[4, 5]])
        rol = torch.tensor([[6, 0, 7]])
        loss = (m.subsumption(sub[:, 0], sub[:, 1]).mean()
                + m.disjointness(disj[:, 0], disj[:, 1]).mean()
                + m.role(rol[:, 0], rol[:, 1], rol[:, 2]).mean()
                + m.cone(sub[:, 0], sub[:, 1]).mean()
                + m.negative(torch.tensor([8]), torch.tensor([9])).mean())
        assert torch.isfinite(loss)
        loss.backward()
        assert m.cen.grad is not None and torch.isfinite(m.cen.grad).all()
        assert m.gamma.grad is not None, "curvature must receive gradient"

    def test_curvature_positive(self):
        m = ProductManifoldOntology(10, 1, d_e=8, d_h=8, n_subtrees=2,
                                    subtree_of=torch.zeros(10, dtype=torch.long))
        assert (m.curvature(torch.arange(10)) > 0).all()
