#!/usr/bin/env python
from __future__ import annotations

try:
    import setproctitle; setproctitle.setproctitle("Tahir_ground-Code")
except Exception:
    pass

import torch

from ground.modules import CRDLogitsProcessor, GeometricOntologyPrior, GroundAdapter
from ground.ontology import OntologyAxiom, OntologyStore


def main() -> None:
    store = OntologyStore(
        concepts=["entity", "cat", "vehicle", "animal"],
        roles=["is_a"],
        axioms=[
            OntologyAxiom(kind="subsumption", head="cat", tail="animal"),
            OntologyAxiom(kind="subsumption", head="animal", tail="entity"),
            OntologyAxiom(kind="disjoint", head="cat", tail="vehicle"),
        ],
    )
    prior = GeometricOntologyPrior(num_concepts=len(store.concepts), num_roles=len(store.roles), d_e=8, d_h=8)
    losses = prior.axiom_losses(store.axiom_tensors())
    loss = sum(losses.values())
    loss.backward()
    adapter = GroundAdapter(hidden_size=16, prior=prior, top_k=2)
    hidden = torch.randn(2, 4, 16, requires_grad=True)
    out, aux = adapter(hidden)
    assert out.shape == hidden.shape
    (out.mean() + aux.loss).backward()
    token_map = torch.tensor([-1, 1, 2, 3], dtype=torch.long)
    proc = CRDLogitsProcessor(token_map, store.violation_matrix(), beta=4.0)
    scores = torch.zeros(1, 4)
    new_scores = proc(torch.tensor([[1]]), scores)
    assert new_scores[0, 2] < new_scores[0, 3], "vehicle token should be penalized after cat prefix"
    print("Smoke test passed")


if __name__ == "__main__":
    main()
