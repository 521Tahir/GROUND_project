"""v4.0 POES (ADR-005 §2): the steering direction is the pullback of the
ontology energy — permuting the T-Box must change it; the step is exactly
η_t‖h_t‖ per token; gradients reach the projection so it is trainable."""
import torch

from ground.geometry.manifold import ProductManifoldOntology
from ground.modules.omp import OMP, AxiomIndex


def _mk(n=64, d=16, hidden=32, seed=0):
    torch.manual_seed(seed)
    m = ProductManifoldOntology(n, 2, d_e=d, d_h=d, n_subtrees=4,
                                subtree_of=torch.randint(0, 4, (n,)))
    sub = torch.tensor([[i, (i + 1) % n] for i in range(n)])
    dis = torch.tensor([[i, (i + 7) % n] for i in range(0, n, 3)])
    ax = {"sub": sub, "disj": dis, "role": torch.zeros(0, 3, dtype=torch.long)}
    idx = AxiomIndex(ax, n)
    return m, idx


def test_pullback_direction_depends_on_the_ontology():
    m, idx = _mk()
    omp = OMP(32, m, idx, top_k=4, steer="pullback").eval()
    h = torch.randn(1, 5, 32)
    with torch.no_grad():
        out1, aux1 = omp(h)
        # permute the compiled geometry (a "shuffled ontology"): same router,
        # same projection, different energy landscape → different direction
        perm = torch.randperm(m.n_concepts)
        m.cen.data = m.cen.data[perm]; m.off.data = m.off.data[perm]; m.u.data = m.u.data[perm]
        out2, aux2 = omp(h)
    d1, d2 = (out1 - h).float(), (out2 - h).float()
    cos = torch.nn.functional.cosine_similarity(d1.flatten(1), d2.flatten(1), dim=-1)
    assert float(cos) < 0.95, float(cos)


def test_step_norm_is_eta_times_hidden_norm_without_gates():
    m, idx = _mk()
    omp = OMP(32, m, idx, top_k=4, steer="pullback").eval()
    h = torch.randn(1, 7, 32)
    with torch.no_grad():
        out, aux = omp(h)
    eta = omp.log_eta.exp()
    ratio = (out - h).norm(dim=-1) / (eta * h.norm(dim=-1))
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-3), ratio


def test_projection_receives_gradient_through_the_steering():
    m, idx = _mk()
    omp = OMP(32, m, idx, top_k=4, steer="pullback").train()
    h = torch.randn(1, 4, 32, requires_grad=True)
    out, _ = omp(h)
    out.pow(2).sum().backward()
    assert omp.w_e.weight.grad is not None and float(omp.w_e.weight.grad.abs().sum()) > 0
    assert h.grad is not None


def test_writeback_mode_unchanged_default():
    m, idx = _mk()
    omp = OMP(32, m, idx, top_k=4).eval()
    assert omp.steer == "writeback"
    with torch.no_grad():
        out, aux = omp(torch.randn(1, 3, 32))
    assert "x_corr" in aux and out.shape == (1, 3, 32)
