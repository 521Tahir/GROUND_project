"""METHODOLOGY 4.2.3: the η = 0 identity fast path must return exactly what the
full pullback forward returns at η = 0 — same hidden states, same routed ids and
weights, same corrected manifold point. If this ever diverges the fast path
changes the deployed model and must not be used."""
import torch

from test_poes import _mk
from ground.modules.omp import OMP


def test_identity_fastpath_matches_pullback_at_eta_zero():
    m, idx = _mk()
    omp = OMP(32, m, idx, top_k=4, steer="pullback").eval()
    with torch.no_grad():
        omp.log_eta.fill_(float("-inf"))          # GROUND_POES_ETA=0
    h = torch.randn(1, 6, 32)
    with torch.no_grad():
        out_full, aux_full = omp(h)
        out_fast, aux_fast = omp.forward_identity(h)
    assert torch.equal(out_full, h) and torch.equal(out_fast, h)
    assert torch.equal(aux_full["ids"], aux_fast["ids"])
    assert torch.allclose(aux_full["weights"], aux_fast["weights"])
    assert torch.allclose(aux_full["x_corr"], aux_fast["x_corr"], atol=1e-6)
    assert torch.allclose(aux_full["z_corr"], aux_fast["z_corr"], atol=1e-6)
    if "route_p" in aux_full:
        assert torch.allclose(aux_full["route_p"], aux_fast["route_p"])


def test_identity_fastpath_is_not_identity_when_eta_nonzero():
    m, idx = _mk()
    omp = OMP(32, m, idx, top_k=4, steer="pullback").eval()
    h = torch.randn(1, 6, 32)
    with torch.no_grad():
        out_full, _ = omp(h)
    assert not torch.equal(out_full, h)       # the wrapper must gate on η == 0
