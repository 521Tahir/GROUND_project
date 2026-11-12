"""v4.0 image ABox (ADR-005 §1): entities are connected cell groups of one
top concept; evidence is hierarchy-lifted; the local ontology is the closure
of asserted concepts plus their disjoint sets; conflicts read entity-level mass."""
import torch

from ground.modules.abox import build_abox, entity_conflicts

N = 10
# concept 3 ⊑ 1 ⊑ 0 ; 5 ⊑ 4 ; disjoint (1,4) (closed: (3,4),(1,5),(3,5))
ANC = {3: {1, 0}, 1: {0}, 5: {4}}
DISJ = {1: {4, 5}, 4: {1, 3}, 3: {4, 5}, 5: {1, 3}}


def _grid():
    gh, gw = 3, 4
    probs = torch.full((gh * gw, N), 0.05)
    null = torch.full((gh * gw,), 0.9)
    for c in (0, 1, 4, 5):            # a 2x2 block of concept 3 (dog)
        probs[c, 3] = 0.8; null[c] = 0.1
    for c in (7, 11):                 # a vertical pair of concept 5
        probs[c, 5] = 0.7; null[c] = 0.2
    probs[10, 3] = 0.9; null[10] = 0.1   # isolated single cell → below min_cells
    return probs, null, gh, gw


def test_entities_and_local_ontology():
    probs, null, gh, gw = _grid()
    ab = build_abox(probs, null, gh, gw, ANC, DISJ, tau_e=0.5, min_cells=2)
    assert {e.concept for e in ab.entities} == {3, 5}
    dog = [e for e in ab.entities if e.concept == 3][0]
    assert sorted(dog.cells) == [0, 1, 4, 5] and dog.bbox == (0.0, 0.0, 0.5, 2 / 3)
    assert set(ab.local) == {3, 1, 0, 5, 4}        # closure + disjoint sets
    # hierarchy lift: e(animal=0) ≥ e(dog=3)
    assert ab.e_hat(0) >= ab.e_hat(3) > 0.7
    assert ab.e_hat(7) < 0.1                       # not in T_I → pooled cell posterior (background)


def test_relations_and_conflicts():
    probs, null, gh, gw = _grid()
    ab = build_abox(probs, null, gh, gw, ANC, DISJ, tau_e=0.5, min_cells=2)
    dog = [e for e in ab.entities if e.concept == 3][0]
    other = [e for e in ab.entities if e.concept == 5][0]
    rels = {(r, a, b) for r, a, b in ab.relations}
    assert ("left_of", dog.id, other.id) in rels
    # asserting a concept disjoint with `dog` on the dog entity costs energy;
    # asserting its ancestor does not
    assert entity_conflicts(ab, 4, dog.id, DISJ) > 0.5
    assert entity_conflicts(ab, 0, dog.id, DISJ) == 0.0


def test_lift_holds_for_every_concept_in_local_ontology():
    probs, null, gh, gw = _grid()
    probs[[7, 11], 3] = 0.6                       # the concept-5 entity also carries some dog mass
    ab = build_abox(probs, null, gh, gw, ANC, DISJ, tau_e=0.5, min_cells=2)
    for e in ab.entities:
        for c in ab.local:
            for a in ANC.get(c, set()):
                if a in ab.pos:
                    assert ab.entity_evidence(a, e.id) >= ab.entity_evidence(c, e.id) - 1e-6
    for c in ab.local:
        for a in ANC.get(c, set()):
            if a in ab.pos:
                assert ab.e_hat(a) >= ab.e_hat(c) - 1e-6


def test_empty_image():
    probs = torch.full((6, N), 0.01); null = torch.ones(6)
    ab = build_abox(probs, null, 2, 3, ANC, DISJ)
    assert ab.entities == [] and ab.local == [] and ab.evidence.numel() == 0


def test_infer_visual_grid_qwen_and_square_backbones():
    from ground.models.ground_vlm import infer_visual_grid
    assert infer_visual_grid([1, 34, 46], 17 * 23) == (17, 23)      # Qwen: thw with 2x2 merge
    assert infer_visual_grid(None, 576) == (24, 24)                  # LLaVA-1.5
    assert infer_visual_grid(None, 577) is None                      # not a square
    assert infer_visual_grid(None, 9) is None                        # too small
