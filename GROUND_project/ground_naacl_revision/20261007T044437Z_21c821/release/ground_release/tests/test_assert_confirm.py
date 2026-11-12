"""v3.5.1–3.5.3 AssertConfirm — a routed concept is asserted only when the
model emits that concept's ENTIRE name (METHODOLOGY 3.5.1/3.5.3) and the name
is not a stoplisted lexicon entry (3.5.2)."""
import torch

from ground.models.ground_vlm import AssertConfirm


class _CRD:
    def __init__(self):
        self.prefix, self.noted = [], []

    def set_prefix_concepts(self, ids):
        self.prefix = list(ids)

    def note_routed(self, cid, routed):
        self.noted.append((cid, routed))


class _GM:
    """Minimal stand-in for GroundQwen."""

    class _TB:
        # 0: stoplisted article; 1: single-token; 2: two-token name whose
        # first token (44) is also a common function token
        concepts = ["a", "cat", "in time"]

    def __init__(self):
        self._name_toks = [[11], [22], [44, 55]]
        self._first_tok = [11, 22, 44]
        self._ctx = {"prefix_concepts": [], "capture_cert": True}
        self.crd = _CRD()
        self.tbox = self._TB()

    def _push_prefix_concept(self, cid, cap=64):
        pc = self._ctx["prefix_concepts"]
        if cid not in pc:
            pc.append(cid)
        self.crd.set_prefix_concepts(pc)


def _step(proc, gm, emitted_tok, pending):
    """One decode step: the hook left `pending` for this position, then the
    processor sees input_ids whose last token is what was emitted before."""
    if pending is not None:
        gm._ctx["pending_assert"] = pending
    ids = torch.tensor([[5, 6, emitted_tok]])
    return proc(ids, torch.zeros(1, 50))


X = torch.zeros(4)


def test_single_token_name_asserts_when_emitted():
    gm = _GM(); proc = AssertConfirm(gm)
    _step(proc, gm, emitted_tok=99, pending=(1, True, X))   # route "cat"
    assert gm._ctx["prefix_concepts"] == []
    _step(proc, gm, emitted_tok=22, pending=None)           # model emits "cat"
    assert gm._ctx["prefix_concepts"] == [1]
    # v4.0: (x, cid, evidence); E32 adds the CRD mention id (None for the stub crd)
    assert gm._ctx["cert_pairs"] == [(X, 1, None, None)] and gm.crd.noted == [(1, True)]


def test_wrong_token_never_asserts():
    gm = _GM(); proc = AssertConfirm(gm)
    _step(proc, gm, emitted_tok=99, pending=(1, True, X))
    _step(proc, gm, emitted_tok=77, pending=None)
    assert gm._ctx["prefix_concepts"] == [] and "cert_pairs" not in gm._ctx


def test_multi_token_name_needs_full_sequence():
    gm = _GM(); proc = AssertConfirm(gm)
    _step(proc, gm, emitted_tok=99, pending=(2, True, X))   # route "in time"
    _step(proc, gm, emitted_tok=44, pending=None)           # " in" — not yet
    assert gm._ctx["prefix_concepts"] == []
    _step(proc, gm, emitted_tok=55, pending=None)           # " time" — full
    assert gm._ctx["prefix_concepts"] == [2]


def test_first_token_collision_does_not_assert():
    """' in' followed by anything else must not assert 'in time' (3.5.3)."""
    gm = _GM(); proc = AssertConfirm(gm)
    _step(proc, gm, emitted_tok=99, pending=(2, True, X))
    _step(proc, gm, emitted_tok=44, pending=None)           # " in"
    _step(proc, gm, emitted_tok=88, pending=None)           # " the"
    _step(proc, gm, emitted_tok=55, pending=None)           # a later " time"
    assert gm._ctx["prefix_concepts"] == [] and "cert_pairs" not in gm._ctx


def test_abstained_route_never_asserts():
    gm = _GM(); proc = AssertConfirm(gm)
    _step(proc, gm, emitted_tok=1, pending=(1, False, X))
    _step(proc, gm, emitted_tok=22, pending=None)
    assert gm._ctx["prefix_concepts"] == []


def test_stoplisted_concept_never_asserts_even_when_emitted():
    gm = _GM(); proc = AssertConfirm(gm)
    _step(proc, gm, emitted_tok=99, pending=(0, True, X))
    _step(proc, gm, emitted_tok=11, pending=None)           # model emits "a"
    assert gm._ctx["prefix_concepts"] == [] and "cert_pairs" not in gm._ctx


def test_scores_unchanged():
    gm = _GM(); proc = AssertConfirm(gm)
    s = torch.randn(1, 50)
    assert torch.equal(proc(torch.tensor([[1, 2, 3]]), s), s)
