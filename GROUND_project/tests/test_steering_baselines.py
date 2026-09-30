"""E38 baselines: the pieces that do not need a GPU."""
import torch


def test_aod_contrastive_processor_masks_and_ties_rows():
    from ground.baselines.aod import _CD
    pos = torch.tensor([[2.0, 1.0, -5.0, 0.0]]); neg = torch.tensor([[1.0, 2.0, -5.0, 0.0]])
    out = _CD(beta=0.5, apc_alpha=0.1)(None, torch.cat([pos, neg]))
    assert out.shape == (2, 4) and torch.equal(out[0], out[1])            # both streams emit the same token
    cd = 1.5 * pos - 0.5 * neg
    assert torch.isclose(out[0, 0], cd[0, 0]) and torch.isclose(out[0, 1], cd[0, 1])
    assert out[0, 2] == float("-inf")                                    # implausible under APC → masked
    assert int(out[0].argmax()) == 0                                     # CD sharpens the factual choice


def test_vti_shift_keeps_norm_and_moves_along_direction():
    from ground.baselines.vti import _shift
    x = torch.randn(2, 5, 16) * 3; d = torch.zeros(16); d[3] = 1.0
    y = _shift(x, d, alpha=0.9)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)     # norm preserved
    assert (y[..., 3] > x[..., 3]).all()                                 # moved toward +d
    assert torch.equal(_shift(x, d, alpha=0.0), x)
