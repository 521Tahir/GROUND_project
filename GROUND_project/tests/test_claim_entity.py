"""Same-entity vs different-entity checks for the existence-claim score (paper Eq. 14 / METHODOLOGY Eq. 22).
Support (q(C|e)) and conflict (Eq. 7) must refer to the same entity; conflicts on other entities must never enter
the entity-coherent scores and must be flagged (never silently used) in the deployed image-level rule."""
import torch
from ground.modules.abox import ImageABox, Entity
from ground.modules.scrd import claim_score_detail

TOL = 1e-6
# concepts: 0 animal, 1 dog, 2 plant, 3 tree, 4 car ; dog ⊥ {plant, tree, car}, car ⊥ {animal, dog, plant, tree}
DISJ = {1: {2, 3, 4}, 0: {2, 3, 4}, 2: {0, 1, 4}, 3: {0, 1, 4}, 4: {0, 1, 2, 3}}
LOCAL = [0, 1, 2, 3, 4]


def _abox(qs, pooled=None):
    ab = ImageABox(gh=4, gw=4, local=LOCAL, pos={c: i for i, c in enumerate(LOCAL)})
    for k, q in enumerate(qs):
        ab.entities.append(Entity(id=k, cells=[k], concept=int(torch.tensor(q).argmax()), prob=max(q), bbox=(0, 0, 1, 1), q=torch.tensor(q, dtype=torch.float32)))
    ab.evidence = torch.stack([e.q for e in ab.entities]).max(0).values if ab.entities else torch.zeros(len(LOCAL))
    if pooled is not None:   # spatially unbound top-k-cell fallback: cell_probs [T, N]
        ab.cell_probs = torch.tensor(pooled, dtype=torch.float16); ab.pool_k = len(pooled)
    return ab


def test_conflict_on_a_different_entity_does_not_reduce_the_witness_score():
    # e0: car entity (q car 0.9); e1: tree entity (tree 0.95). Claim: ∃e.car(e)
    ab = _abox([[0.0, 0.0, 0.0, 0.0, 0.9], [0.0, 0.0, 0.9, 0.95, 0.0]])
    for mode in ("entity", "entity_strict"):
        d = claim_score_detail(ab, 4, DISJ, lam=1.0, mode=mode)
        assert d["witness_entity"] == 0 and d["evidence_source"] == "entity"
        assert abs(d["score"] - 0.9) < TOL and d["raw_conflict"] == 0.0 and d["same_entity"] is True
        assert list(d["cross_entity_conflicts"]) == [1] and abs(d["cross_entity_conflicts"][1] - 0.95) < 1e-5   # recorded, never used
    d = claim_score_detail(ab, 4, DISJ, lam=1.0, mode="image")
    assert abs(d["score"] - 0.9) < TOL and d["raw_conflict"] == 0.0 and d["same_entity"] is True   # min over entities = 0 (e0)


def test_conflict_on_the_witness_itself_reduces_the_score():
    # single entity that is both a car (0.6) and strongly a tree (0.9): asserting car on it conflicts with tree
    ab = _abox([[0.0, 0.0, 0.0, 0.9, 0.6]])
    for mode in ("entity", "entity_strict", "image"):
        d = claim_score_detail(ab, 4, DISJ, lam=0.5, mode=mode)
        assert d["witness_entity"] == 0 and d["entity_id"] == 0 and d["same_entity"] is True
        assert abs(d["raw_conflict"] - 0.9) < TOL and abs(d["weighted_conflict"] - 0.45) < TOL and d["conflicting_concept"] == 3


def test_image_mode_flags_a_cross_entity_minimum():
    # e0 car witness carries no conflict? make BOTH entities conflict so the min is non-zero and comes from e1
    ab = _abox([[0.0, 0.0, 0.3, 0.0, 0.9], [0.0, 0.0, 0.0, 0.25, 0.0]])
    d = claim_score_detail(ab, 4, DISJ, lam=1.0, mode="image")
    assert d["witness_entity"] == 0 and abs(d["witness_conflict"] - 0.3) < TOL
    assert d["entity_id"] == 1 and abs(d["raw_conflict"] - 0.25) < TOL and d["same_entity"] is False   # flagged, not hidden
    d2 = claim_score_detail(ab, 4, DISJ, lam=1.0, mode="entity_strict")
    assert d2["entity_id"] == 0 and abs(d2["raw_conflict"] - 0.3) < TOL and d2["same_entity"] is True


def test_no_entity_witness_pooled_evidence_has_no_conflict_term():
    ab = _abox([[0.0, 0.0, 0.2, 0.95, 0.0]], pooled=[[0, 0, 0, 0, 0.7]] * 8)   # only a tree entity; car evidence from cells
    d = claim_score_detail(ab, 4, DISJ, lam=1.0, mode="image")
    assert d["evidence_source"] == "pooled" and abs(d["e_hat"] - 0.7) < 1e-3 and d["witness_entity"] is None and d["max_evidence_entity"] == 0
    assert d["raw_conflict"] > 0.9 and d["same_entity"] is False            # deployed rule: pooled evidence + the (tree) entity's conflict → cross-entity
    s = claim_score_detail(ab, 4, DISJ, lam=1.0, mode="entity_strict")
    assert s["entity_id"] == 0 and abs(s["e_hat"] - 0.0) < 1e-3 and abs(s["score"] - (0.0 - 0.95)) < 1e-3   # strict Eq. 14: evidence and conflict on the tree entity
    ab2 = _abox([], pooled=[[0, 0, 0, 0, 0.7]] * 8)
    assert claim_score_detail(ab2, 4, DISJ, lam=1.0, mode="entity_strict")["score"] == 0.0            # empty-entity case → 0
    d3 = claim_score_detail(ab2, 4, DISJ, lam=1.0, mode="image"); assert d3["raw_conflict"] == 0.0 and d3["witness_entity"] is None


def test_strict_mode_selected_entity_carries_both_evidence_and_conflict():
    # e0: car 0.9 but strongly a tree (0.95 → conflict 0.95); e1: car 0.6, no conflict. Eq. 14 picks e1 (0.6 > 0.9−0.95).
    ab = _abox([[0.0, 0.0, 0.0, 0.95, 0.9], [0.0, 0.0, 0.0, 0.0, 0.6]])
    d = claim_score_detail(ab, 4, DISJ, lam=1.0, mode="entity_strict")
    assert d["max_evidence_entity"] == 0 and d["witness_entity"] == 1 and d["entity_id"] in (None, 1)
    assert abs(d["score"] - 0.6) < TOL and abs(d["witness_q"] - 0.6) < TOL and d["witness_conflict"] == 0.0 and d["same_entity"] is True
    assert abs(d["cross_entity_conflicts"][0] - 0.95) < 1e-5                # e0's conflict is recorded, not used


def test_figure_annotation_shows_witness_and_same_entity_conflict():
    from scripts.figures.fig_qualitative import conflict_lines
    row = {"concept": "car", "claim_witness_entity": 0, "claim_witness_q": 0.9, "claim_witness_conflict": 0.0, "claim_evidence_source": "entity",
           "claim_raw_conflict": 0.0, "claim_lambda": 1.0, "claim_same_entity": True, "claim_mode": "image",
           "entities": [{"concept": "car"}, {"concept": "tree"}],
           "disjoint_conflicts": [{"entity": "tree", "entity_id": 1, "raw_conflict": 0.95, "conflicting_concept": "tree", "is_witness": False}]}
    txt = " | ".join(v for _, v, _ in conflict_lines(row))
    assert "witness e0 (car)" in txt and "same entity" in txt and "different entity" in txt and "not used" in txt
