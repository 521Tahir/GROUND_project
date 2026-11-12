"""Independent EL⊥ reasoner agrees with the certificate's closures and
derives unsatisfiability the DFS closure never computes."""
from ground.modules.certificate import Certificate
from ground.ontology.el_reasoner import ELReasoner
from ground.ontology.store import TBox


def _tbox():
    names = ["thing", "animal", "vehicle", "dog", "car", "toydog", "weird"]
    sub = [(1, 0), (2, 0), (3, 1), (4, 2), (5, 3), (6, 1), (6, 2)]   # weird ⊑ animal ⊓ vehicle
    disj = [(1, 2)]
    return TBox(names, [], sub, disj, [], [0] * 7, {})


def test_entailed_refuted_and_unsat():
    tb = _tbox(); r = ELReasoner(7, tb.sub, tb.disj)
    assert r.entailed(5) == {3, 1, 0}
    assert r.refuted(5) == {2, 4, 6}               # not vehicles/cars; weird (⊑ ⊥) vacuously
    assert r.refuted(0) == set()
    assert not r.satisfiable(6) and r.satisfiable(5)


def test_agrees_with_certificate_closures():
    tb = _tbox(); r = ELReasoner(7, tb.sub, tb.disj)
    import torch
    from ground.geometry.manifold import ProductManifoldOntology
    m = ProductManifoldOntology(7, 2, d_e=8, d_h=8, n_subtrees=1, subtree_of=torch.zeros(7, dtype=torch.long))
    cert = Certificate(m, 0.05, tbox=tb)
    for c in range(7):
        if not r.satisfiable(c):
            assert not cert.satisfiable(c)
            continue
        assert cert.entailed(c) == r.entailed(c), c
        assert cert.refuted(c) == r.refuted(c), c
