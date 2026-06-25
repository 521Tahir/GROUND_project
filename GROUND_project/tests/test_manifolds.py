from __future__ import annotations

import torch

from ground.manifolds import expmap0, logmap0, poincare_distance, project_ball
from ground.modules import GeometricOntologyPrior
from ground.ontology import OntologyAxiom, OntologyStore


def test_exp_log_roundtrip_shape() -> None:
    x = torch.randn(4, 8) * 0.01
    z = expmap0(x)
    y = logmap0(z)
    assert z.shape == x.shape
    assert y.shape == x.shape
    assert torch.all(torch.linalg.norm(z, dim=-1) < 1.0)


def test_axiom_loss_backward() -> None:
    store = OntologyStore(
        concepts=["entity", "cat", "animal"],
        roles=["is_a"],
        axioms=[OntologyAxiom(kind="subsumption", head="cat", tail="animal")],
    )
    prior = GeometricOntologyPrior(num_concepts=3, num_roles=1, d_e=4, d_h=4)
    losses = prior.axiom_losses(store.axiom_tensors())
    total = sum(losses.values())
    total.backward()
    assert prior.box_center.grad is not None
