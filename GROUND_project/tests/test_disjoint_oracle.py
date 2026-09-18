"""v4.1.1 implicit closed disjointness: the oracle must agree with the
materialised closure (scalar and batched), with the EL reasoner's refuted
sets, and never call a concept disjoint with itself or its ancestors."""
import torch

from ground.ontology.disjoint import DisjointOracle
from ground.ontology.el_reasoner import ELReasoner
from ground.ontology.store import TBox


def _tbox():
    names = ["thing", "animal", "vehicle", "dog", "car", "toydog", "bus", "puppy", "furniture", "chair"]
    sub = [(1, 0), (2, 0), (3, 1), (4, 2), (5, 3), (6, 4), (7, 5), (8, 0), (9, 8)]
    disj = [(1, 2), (2, 8)]
    return TBox(names, [], sub, disj, [], [0] * 10, {})


def test_oracle_matches_materialised_closure():
    tb = _tbox(); o = DisjointOracle(tb)
    closed = {tuple(p) for p in tb.disj_closed()}
    n = len(tb.concepts)
    for a in range(n):
        for b in range(n):
            exp = (min(a, b), max(a, b)) in closed
            assert o.is_disjoint(a, b) == exp, (a, b)
    A = torch.tensor([[a for a in range(n)] for _ in range(n)]).reshape(-1)
    B = torch.tensor([[b for _ in range(n)] for b in range(n)]).reshape(-1)
    got = o(A, B)
    for a, b, g in zip(A.tolist(), B.tolist(), got.tolist()):
        assert bool(g) == ((min(a, b), max(a, b)) in closed), (a, b)


def test_oracle_refuted_and_satisfiable_match_reasoner():
    tb = _tbox(); o = DisjointOracle(tb); r = ELReasoner(10, tb.sub, tb.disj)
    for c in range(10):
        assert o.satisfiable(c) == r.satisfiable(c)
        assert o.refuted(c) == r.refuted(c), c
    assert o.refuted(7) == {2, 4, 6}                      # puppy ⊥ vehicle subtree
    assert o.disjoint_with(9, range(10)) == [2, 4, 6]     # chair ⊥ vehicles only


def test_membership_view_and_sampling():
    tb = _tbox(); o = DisjointOracle(tb)
    m = o.get(3)
    assert 4 in m and 6 in m and 1 not in m and 3 not in m
    assert (m & {1, 4, 6, 8}) == {4, 6}
    pairs = o.sample_pairs(50, gen=torch.Generator().manual_seed(0))
    assert pairs.shape == (50, 2)
    assert all(o.is_disjoint(int(a), int(b)) for a, b in pairs.tolist())
