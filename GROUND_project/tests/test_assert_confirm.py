"""v3.5.1 AssertConfirm — a routed concept is asserted only when the token the
model emits next begins that concept's name (METHODOLOGY 3.5.1)."""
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
    """Minimal stand-in for GroundQwen: first-token table, ctx, CRD, push."""

    class _TB:
        concepts = ["a", "cat", "dining table"]   # concept 0 is stoplisted

    def __init__(self):
        self._first_tok = [11, 22, 33]        # concept 0→tok 11, 1→22, 2→33
        self._ctx = {"prefix_concepts": [], "capture_cert": True}
        self.crd = _CRD()
        self.tbox = self._TB()

    def _push_prefix_concept(self, cid, cap=64):
        pc = self._ctx["prefix_concepts"]
        if cid not in pc:
            pc.append(cid)
        self.crd.set_prefix_concepts(pc)


def _step(proc, gm, emitted_tok, pending):
    """Simulate one decode step: the hook left `pending`, then the processor
    sees input_ids whose last token is what the model emitted before."""
    gm._ctx["pending_assert"] = pending
    ids = torch.tensor([[5, 6, emitted_tok]])
    return proc(ids, torch.zeros(1, 50))


def test_confirmed_only_when_emitted_token_matches_name():
    gm = _GM(); proc = AssertConfirm(gm)
    x = torch.zeros(4)
    # step t: route concept 1 (routed=True); nothing to confirm yet
    _step(proc, gm, emitted_tok=99, pending=(1, True, x))
    assert gm._ctx["prefix_concepts"] == [] and "cert_pairs" not in gm._ctx
    # step t+1: model emitted token 22 == first token of concept 1 → assert
    _step(proc, gm, emitted_tok=22, pending=(0, True, x))
    assert gm._ctx["prefix_concepts"] == [1]
    assert gm._ctx["cert_pairs"] == [(x, 1)]
    assert gm.crd.noted == [(1, True)]
    # step t+2: model emitted 77 ≠ first token of concept 0 → no assertion
    _step(proc, gm, emitted_tok=77, pending=(2, True, x))
    assert gm._ctx["prefix_concepts"] == [1] and len(gm._ctx["cert_pairs"]) == 1


def test_abstained_route_never_asserts_even_if_token_matches():
    gm = _GM(); proc = AssertConfirm(gm)
    _step(proc, gm, emitted_tok=1, pending=(2, False, torch.zeros(4)))
    _step(proc, gm, emitted_tok=33, pending=None)
    assert gm._ctx["prefix_concepts"] == [] and "cert_pairs" not in gm._ctx


def test_stoplisted_concept_never_asserts_even_when_emitted():
    """v3.5.2: 'a' is a lexicon entry the model really emits, but an article
    is not an ontological assertion."""
    gm = _GM(); proc = AssertConfirm(gm)
    _step(proc, gm, emitted_tok=99, pending=(0, True, torch.zeros(4)))
    _step(proc, gm, emitted_tok=11, pending=None)      # 11 == first tok of "a"
    assert gm._ctx["prefix_concepts"] == [] and "cert_pairs" not in gm._ctx


def test_scores_unchanged():
    gm = _GM(); proc = AssertConfirm(gm)
    s = torch.randn(1, 50)
    out = proc(torch.tensor([[1, 2, 3]]), s)
    assert torch.equal(out, s)
