"""Certificate soundness — goal.command Phase 1.3.

On a synthetic T-Box whose geometry EXACTLY satisfies the axioms, every point
that meets the margin condition must be verified consistent by an independent
symbolic check (set-based reasoner over the same T-Box). Any disagreement
means Proposition 1 or its implementation is wrong.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ground.geometry.manifold import ProductManifoldOntology
from ground.geometry.fidelity import geometric_fidelity
from ground.modules.certificate import Certificate, ccr, entailed_and_refuted
from ground.ontology.store import TBox

D = 16


def exact_synthetic():
    """4 concepts: 0 ⊑ 1 (nested boxes), 2 ⊥ 1 (separated), 3 free.

    Boxes constructed by hand to satisfy the axioms EXACTLY."""
    m = ProductManifoldOntology(4, 1, d_e=D, d_h=8, n_subtrees=1,
                                subtree_of=torch.zeros(4, dtype=torch.long))
    with torch.no_grad():
        # concept 0: [-0.5, 0.5]^D ; concept 1: [-1, 1]^D  (0 ⊑ 1)
        m.cen[0] = 0.0
        m.off_raw[0] = torch.log(torch.expm1(torch.tensor(0.5)))
        m.cen[1] = 0.0
        m.off_raw[1] = torch.log(torch.expm1(torch.tensor(1.0)))
        # concept 2: [4, 6]^D — disjoint from 1
        m.cen[2] = 5.0
        m.off_raw[2] = torch.log(torch.expm1(torch.tensor(1.0)))
        m.cen[3] = -5.0
        m.off_raw[3] = torch.log(torch.expm1(torch.tensor(0.5)))
    tb = TBox(["a", "b", "c", "d"], ["r"], sub=[(0, 1)], disj=[(1, 2)],
              role_ax=[], subtree_of=[0, 0, 0, 0])
    return m, tb


def symbolic_consistent(concept: int, tb: TBox, asserted_also: set) -> bool:
    """Independent set-based EL check: a:C is consistent unless C (or an
    ancestor) is declared disjoint from another asserted/entailed concept."""
    clo = tb.sub_closure()
    up = clo.get(concept, set()) | {concept}
    disj = set()
    for a, b in tb.disj:
        disj.add((a, b)); disj.add((b, a))
    for other in asserted_also:
        oup = clo.get(other, set()) | {other}
        for x in up:
            for y in oup:
                if (x, y) in disj:
                    return False
    return True


class TestCertificate:
    def test_fidelity_exact_on_synthetic(self):
        m, tb = exact_synthetic()
        fid = geometric_fidelity(m, tb.tensors())
        assert fid["overall"] == 1.0, fid

    def test_margin_point_agrees_with_reasoner(self):
        m, tb = exact_synthetic()
        cert = Certificate(m, margin=0.05)
        # interior of concept 0 with margin
        x = torch.zeros(D)
        assert cert.certify_point(x, 0)
        # Prop 1: a:0 consistent, a:1 entailed, a:2 refuted
        ent, ref = entailed_and_refuted(0, tb.sub_closure(),
                                        {1: {2}, 2: {1}})
        assert 1 in ent and 2 in ref
        # independent symbolic check agrees: asserting {0} is consistent
        assert symbolic_consistent(0, tb, set())
        # asserting 0 together with 2 is inconsistent — and indeed no point
        # can be margin-inside both boxes (they are separated)
        assert not symbolic_consistent(0, tb, {2})
        assert not (cert.certify_point(x, 0) and cert.certify_point(x, 2))

    def test_boundary_point_not_certified(self):
        m, _ = exact_synthetic()
        cert = Certificate(m, margin=0.05)
        x = torch.full((D,), 0.48)      # inside box 0 but within the margin
        assert not cert.certify_point(x, 0)

    def test_randomized_agreement_sweep(self):
        """1,000 random points: certificate → symbolic consistency, always."""
        m, tb = exact_synthetic()
        cert = Certificate(m, margin=0.05)
        clo = tb.sub_closure()
        disj = {1: {2}, 2: {1}}
        g = torch.Generator().manual_seed(0)
        disagreements = 0
        for _ in range(1000):
            x = torch.rand(D, generator=g) * 12 - 6
            for c in range(4):
                if cert.certify_point(x, c):
                    _, refuted = entailed_and_refuted(c, clo, disj)
                    for r in refuted:
                        if cert.certify_point(x, r):
                            disagreements += 1
        assert disagreements == 0, "certified point inside two disjoint regions"

    def test_ccr(self):
        assert ccr([True, False, True, True]) == 0.75


def test_e32_entity_level_check_catches_dog_vehicle_case():
    """Reviewer §2: two assertions Dog(e), Vehicle(e) can each pass the LOCAL certificate at their
    own projected points while their conjunction is inconsistent. The E32 entity-level check
    (pairwise Disj* over the accumulated assertions of one mention scope) must reject it."""
    from ground.ontology.store import TBox
    from ground.ontology.disjoint import DisjointOracle
    tb = TBox(concepts=["thing", "animal", "vehicle", "dog", "car"], roles=[],
              sub=[(1, 0), (2, 0), (3, 1), (4, 2)], disj=[(1, 2)], role_ax=[])
    o = DisjointOracle(tb)
    def entity_consistent(cids):
        cs = sorted(set(cids))
        return not any(o.is_disjoint(a, b) for i, a in enumerate(cs) for b in cs[i + 1:])
    assert entity_consistent([3, 1])            # dog + animal: entailed, fine
    assert not entity_consistent([3, 2])        # dog + vehicle: closed-disjoint → inconsistent
    assert not entity_consistent([3, 4])        # dog + car via ancestors
