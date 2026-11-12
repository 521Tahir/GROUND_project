"""v3.6 visual-evidence brake: the penalty must fire on an object token the
image does not evidence and leave evidenced / non-object tokens untouched;
the lens must be shape-correct and invariant to per-token scale."""
import torch

from ground.modules.evidence import EvidenceBrake, first_token_index, lens_evidence


class _GM:
    def __init__(self, ev, index):
        self._ctx = {"vis_evidence": ev}
        self._evidence_index = index


def test_brake_penalizes_only_unevidenced_object_tokens():
    # concepts: 0 "dog"(tok 5), 1 "cat"(tok 7), 2 "dog food"(tok 5) ; tok 9 = non-object
    mask = torch.tensor([True, True, True])
    index = first_token_index([5, 7, 5], mask)
    ev = torch.tensor([-1.0, 2.5, 0.2])          # dog unevidenced, cat evidenced
    scores = torch.zeros(1, 12)
    scores[0, 5] = 3.0; scores[0, 7] = 3.0; scores[0, 9] = 3.0
    brake = EvidenceBrake(_GM(ev, index), tau=1.0, gamma=2.0, topk=12)
    out = brake(torch.zeros(1, 1, dtype=torch.long), scores.clone())
    # ê(tok5) = max(e[dog], e[dog food]) = 0.2 → deficit 0.8 → −1.6
    assert torch.isclose(out[0, 5], torch.tensor(3.0 - 1.6))
    assert out[0, 7] == 3.0                      # evidenced: untouched
    assert out[0, 9] == 3.0                      # not an object name: untouched
    assert brake.n_braked == 1


def test_brake_deficit_is_clamped_and_noop_without_evidence():
    index = first_token_index([5], torch.tensor([True]))
    ev = torch.tensor([-10.0])
    scores = torch.zeros(1, 8); scores[0, 5] = 1.0
    out = EvidenceBrake(_GM(ev, index), tau=1.0, gamma=1.0, topk=8)(None, scores.clone())
    assert torch.isclose(out[0, 5], torch.tensor(1.0 - 2.0))   # clamp at 2
    gm = _GM(None, index)
    out2 = EvidenceBrake(gm, tau=1.0, gamma=1.0)(None, scores.clone())
    assert torch.equal(out2, scores)


def test_lens_evidence_shape_and_scale_invariance():
    torch.manual_seed(0)
    T, H, N = 12, 16, 50
    hs = torch.randn(T, H); vm = torch.zeros(T, dtype=torch.bool); vm[:9] = True
    anchor = torch.randn(N, H)
    norm = torch.nn.Identity()
    e = lens_evidence([hs, hs * 3.0], vm, norm, anchor, top=4)
    assert e.shape == (N,)
    e1 = lens_evidence([hs], vm, norm, anchor, top=4)
    e2 = lens_evidence([hs * 3.0], vm, norm, anchor, top=4)
    assert torch.allclose(e1, e2, atol=1e-4)     # z-scoring removes token scale
    assert lens_evidence([hs], torch.zeros(T, dtype=torch.bool), norm, anchor) is None


def test_claimable_roots_only_for_claims():
    from ground.ontology.store import TBox
    from ground.modules.evidence import physical_mask
    names = ["object", "animal", "dog", "vehicle", "car", "physical entity"]
    tb = TBox(names, [], [(1, 0), (2, 1), (3, 0), (4, 3), (0, 5)], [], [], [0] * 6, {})
    brake = physical_mask(tb); claims = physical_mask(tb, claimable_roots=True)
    assert brake.tolist() == [False, False, True, False, True, False]
    assert claims.tolist() == [False, True, True, True, True, False]
