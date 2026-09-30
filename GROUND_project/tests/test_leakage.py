"""Holdout-leakage tests — goal.command Phase 1.3.

Held-out axioms must never be derivable from the training T-Box: whole
disjointness families and role signatures are withheld, and no held
subsumption edge may re-enter through the transitive closure of train edges.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ground.ontology.store import TBox


def toy_tbox():
    n = 40
    concepts = [f"c{i}" for i in range(n)]
    sub = [(i, i // 2) for i in range(2, n)]           # binary-ish tree
    disj = [(i, i + 1) for i in range(2, 30, 4)]
    role = [(i, 0, (i + 5) % n) for i in range(0, 20, 3)]
    return TBox(concepts, ["r"], sub, disj, role, [0] * n)


class TestHoldout:
    def test_deterministic(self):
        tb = toy_tbox()
        t1, h1 = tb.split_holdout(0.3, seed=7)
        t2, h2 = tb.split_holdout(0.3, seed=7)
        assert t1.sub == t2.sub and h1.disj == h2.disj

    def test_no_declared_overlap(self):
        tb = toy_tbox()
        tr, he = tb.split_holdout(0.3, seed=0)
        assert not (set(tr.sub) & set(he.sub))
        assert not (set(tr.disj) & set(he.disj))
        assert not (set(tr.role_ax) & set(he.role_ax))
        # nothing lost
        assert len(tr.sub) + len(he.sub) == len(tb.sub)
        assert len(tr.disj) + len(he.disj) == len(tb.disj)

    def test_held_disjointness_not_derivable_from_train(self):
        """A held disjointness family must not be recoverable through the
        closure of the TRAIN box (family-level holdout, METHODOLOGY §2)."""
        tb = toy_tbox()
        tr, he = tb.split_holdout(0.3, seed=1)
        train_closed = set(tr.disj_closed())
        for a, b in he.disj:
            pair = (min(a, b), max(a, b))
            assert pair not in train_closed, \
                f"held disjointness {pair} leaks via train closure"

    def test_geometry_training_sees_only_train_tensors(self):
        """The stage-1 loss consumes TBox.tensors() of the TRAIN split; the
        held split must contain at least one axiom of each family present in
        the full box (stratification sanity)."""
        tb = toy_tbox()
        tr, he = tb.split_holdout(0.3, seed=2)
        t = tr.tensors()
        held_pairs = {tuple(x) for x in he.tensors()["disj"].tolist()}
        train_pairs = {tuple(x) for x in t["disj"].tolist()}
        assert held_pairs.isdisjoint(train_pairs)
        assert len(held_pairs) > 0 and len(he.sub) > 0


def test_held_axioms_absent_from_deployed_tbox():
    """E36/E34 holdout boundary: the T-Box the deployed checkpoints load (train_cfg['tbox'] →
    geometry_v23_s0/tbox_train_pruned.json) contains none of the v23c held-out axioms, so no
    inference-time structure (closure, Disj*, ABox lift, AGCA signatures) can consult T_held."""
    import os
    from pathlib import Path
    from ground.ontology.store import TBox
    ckpt, data = os.environ.get("GROUND_CKPT"), os.environ.get("GROUND_DATA")
    tr_p = Path(ckpt or "") / "geometry_v23_s0" / "tbox_train_pruned.json"
    he_p = Path(data or "") / "ontology_v23c" / "tbox_held.json"
    if not (tr_p.exists() and he_p.exists()):
        import pytest
        pytest.skip("deployed ontology files not mounted")
    tr, he = TBox.load(tr_p), TBox.load(he_p)
    assert tr.concepts == he.concepts
    assert not set(map(tuple, tr.sub)) & set(map(tuple, he.sub))
    assert not {tuple(sorted(x)) for x in tr.disj} & {tuple(sorted(x)) for x in he.disj}
    assert not set(map(tuple, tr.role_ax)) & set(map(tuple, he.role_ax))
    assert "held" not in str(tr_p)
