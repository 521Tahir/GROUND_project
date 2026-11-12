"""v3.3 LAR — lexically-anchored abstaining router (METHODOLOGY 3.3.0).

R6-style guarantees: the anchor routes a name-state to its own concept at
init; the abstain gate is in (0,1) and every LAR parameter receives a non-zero
gradient; the per-position target builder marks mentions and nulls correctly.
"""
import torch

from ground.modules.router import ConceptRouter, lexical_anchor
from ground.train.stage2_mllm import build_mention_trie, router_targets


class _Tok:
    """Deterministic toy tokenizer: each word = one id; ' dining table' = 2 ids."""
    vocab = {"dog": 1, "cat": 2, "dining": 3, "table": 4, "the": 5, "a": 6,
             "sits": 7, "on": 8}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.vocab[w] for w in text.split()]}


def _lm_head(V=16, H=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(V, H, generator=g)


def test_anchor_routes_name_state_to_its_concept():
    names = ["dog", "cat", "dining table"]
    W = _lm_head()
    anc = lexical_anchor(W, _Tok(), names)
    assert anc.shape == (3, 32)
    r = ConceptRouter(32, 3, top_k=2, anchor=anc)
    for cid, nm in enumerate(names):
        ids = _Tok()(" " + nm)["input_ids"]
        h = W[ids].mean(0)                     # a state aligned with the name
        top, _ = r(h.unsqueeze(0))
        assert int(top[0, 0]) == cid, (nm, top)


def test_abstain_gate_bounded_and_all_params_get_grad():
    names = ["dog", "cat", "dining table"]
    anc = lexical_anchor(_lm_head(), _Tok(), names)
    r = ConceptRouter(32, 3, top_k=2, anchor=anc, rank=4)
    h = torch.randn(2, 5, 32)
    ids, w, p = r.forward_p(h)
    assert p.shape == (2, 5) and bool(((p > 0) & (p < 1)).all())
    loss = (w.sum() + p.sum()) * 1.0
    loss.backward()
    # A (zero-init) is the first to move; B's gradient is A^T·dL/dW = 0 at
    # init by construction (LoRA-style) and becomes non-zero after one step
    for name in ("A", "bias", "null_logit"):
        g = getattr(r, name).grad
        assert g is not None and float(g.abs().sum()) > 0, name
    with torch.no_grad():
        r.A -= 0.1 * r.A.grad
    r.zero_grad()
    ids, w, p = r.forward_p(h)
    (w.sum() + p.sum()).backward()
    assert float(r.B.grad.abs().sum()) > 0
    assert "anchor" not in r.state_dict()      # never persisted


def test_plain_mode_unchanged():
    r = ConceptRouter(32, 500, top_k=8)
    ids, w = r(torch.randn(3, 32))
    assert ids.shape == (3, 8) and torch.allclose(w.sum(-1), torch.ones(3))
    assert r.last_route_p is None


def test_router_targets_mark_mentions_and_nulls():
    names = ["dog", "cat", "dining table"]
    tok = _Tok()
    trie = build_mention_trie(tok, names)
    # "the dog sits on the dining table"
    seq = torch.tensor([5, 1, 7, 8, 5, 3, 4])
    ignore = torch.zeros(7, dtype=torch.bool)
    gen = torch.Generator().manual_seed(0)
    t = router_targets(seq, trie, ignore, null_frac=1.0, gen=gen)
    # position 0 ("the") predicts "dog" → cid 0; position 4 predicts
    # "dining" → cid 2, and position 5 (inside the mention) stays cid 2
    assert int(t[0]) == 0 and int(t[4]) == 2 and int(t[5]) == 2
    assert int(t[-1]) == -100                    # last position never used
    # remaining text positions become null candidates (null_frac=1.0)
    assert set(t[[1, 2, 3]].tolist()) == {-1}
