"""v4.2.0 shuffled-ontology control: geometry rows and axioms are permuted
with the same map, so the control is a consistently shuffled ontology (the
graph is intact, its attachment to concept names is destroyed)."""
import torch

from ground.geometry.manifold import ProductManifoldOntology
from ground.ontology.store import TBox


def test_relabel_keeps_graph_and_moves_names():
    names = ["thing", "animal", "vehicle", "dog", "car"]
    tb = TBox(names, [], [(1, 0), (2, 0), (3, 1), (4, 2)], [(1, 2)], [], [0, 0, 1, 0, 1], {})
    perm = [4, 3, 2, 1, 0]                      # old id a → new id 4 - a
    tb2 = tb.relabel(perm)
    assert tb2.concepts == names                 # names stay in place
    anc = tb.sub_closure(); anc2 = tb2.sub_closure()
    # graph isomorphic: ancestors of old a == relabelled ancestors of new perm[a]
    for a in range(5):
        assert anc2.get(perm[a], set()) == {perm[x] for x in anc.get(a, set())}
    assert anc2.get(3, set()) != anc.get(3, set())   # but "dog" now has car's axioms
    assert tb2.subtree_of == [1, 0, 1, 0, 0]


def test_shuffled_control_is_consistent_between_geometry_and_logic():
    """After the control, the geometry realises the RELABELLED axioms exactly
    as well as it realised the real ones: membership of every (child, parent)
    pair is invariant under the joint permutation."""
    from ground.geometry import boxes
    n = 6
    tb = TBox([f"c{i}" for i in range(n)], [], [(1, 0), (2, 0), (3, 1), (4, 1), (5, 2)], [], [], [0] * n, {})
    m = ProductManifoldOntology(n, 2, d_e=4, d_h=4, n_subtrees=1, subtree_of=torch.zeros(n, dtype=torch.long))
    with torch.no_grad():
        m.cen.normal_(); m.off_raw.normal_()
    def inside(tbx):
        out = []
        for a, b in tbx.sub:
            out.append(bool(boxes.margin_membership(m.cen[a].float().unsqueeze(0), m.cen[b].float(), m.off[b].float(), 0.0)))
        return out
    before = inside(tb)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        for p in (m.cen, m.off_raw, m.u):
            p.copy_(p[perm])
    inv = torch.empty_like(perm); inv[perm] = torch.arange(n)
    after = inside(tb.relabel(inv.tolist()))
    assert before == after
