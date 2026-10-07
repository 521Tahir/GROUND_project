"""E7 — coupling test: with disjoint parameter sets (Euclidean boxes/role bumps vs hyperbolic points/curvatures)
and an ADDITIVE Stage-I loss, removing the cone term must leave every Euclidean gradient unchanged on the same
batch, and freezing curvature must not change Euclidean gradients either. Documents the implementation fact
behind 'full = single-space' fidelity (Table 10)."""
import os, sys, torch, pytest
sys.path.insert(0, os.environ.get("GROUND_ROOT", "."))
from ground.geometry.manifold import ProductManifoldOntology
from ground.train.stage1_geometry import W

def _loss(m, s, d, na, nb, r, cone=True):
    loss = W["sub"] * m.subsumption(s[:, 0], s[:, 1]).mean() + W["disj"] * m.disjointness(d[:, 0], d[:, 1]).mean() + W["neg"] * m.negative(na, nb).mean()
    if cone: loss = loss + W["cone"] * m.cone(s[:, 0], s[:, 1]).mean()
    loss = loss + W["role"] * m.role(r[:, 0], r[:, 1], r[:, 2]).mean()
    return loss

@pytest.mark.parametrize("seed", [0, 1])
def test_cone_term_does_not_touch_euclidean_gradients(seed):
    torch.manual_seed(seed); n, d = 64, 16
    m = ProductManifoldOntology(n, 2, d_e=d, d_h=d, n_subtrees=4, subtree_of=torch.randint(0, 4, (n,)))
    s = torch.randint(0, n, (40, 2)); dj = torch.randint(0, n, (20, 2)); na, nb = torch.randint(0, n, (16,)), torch.randint(0, n, (16,)); r = torch.stack([torch.randint(0, n, (12,)), torch.randint(0, 2, (12,)), torch.randint(0, n, (12,))], 1)
    euc = [nm for nm, p in m.named_parameters() if nm not in ("u", "gamma")]
    hyp = [nm for nm, p in m.named_parameters() if nm in ("u", "gamma")]
    assert euc and "u" in hyp
    grads = {}
    for cone in (True, False):
        m.zero_grad(); _loss(m, s, dj, na, nb, r, cone=cone).backward()
        grads[cone] = {nm: (p.grad.detach().clone() if p.grad is not None else None) for nm, p in m.named_parameters()}
    for nm in euc:
        a, b = grads[True][nm], grads[False][nm]
        assert (a is None and b is None) or torch.allclose(a, b, atol=0, rtol=0), f"Euclidean grad of {nm} changed when the cone loss was removed"
    # the cone term is what trains u (and gamma, through the curvature): without it they get no gradient
    assert grads[True]["u"] is not None and grads[True]["u"].abs().sum() > 0
    assert grads[False]["u"] is None or grads[False]["u"].abs().sum() == 0

def test_fixed_curvature_does_not_touch_euclidean_gradients():
    torch.manual_seed(3); n, d = 64, 16
    m = ProductManifoldOntology(n, 2, d_e=d, d_h=d, n_subtrees=4, subtree_of=torch.randint(0, 4, (n,)))
    s = torch.randint(0, n, (40, 2)); dj = torch.randint(0, n, (20, 2)); na, nb = torch.randint(0, n, (16,)), torch.randint(0, n, (16,)); r = torch.stack([torch.randint(0, n, (12,)), torch.randint(0, 2, (12,)), torch.randint(0, n, (12,))], 1)
    m.zero_grad(); _loss(m, s, dj, na, nb, r).backward(); g1 = {nm: p.grad.detach().clone() for nm, p in m.named_parameters() if p.grad is not None}
    m.gamma.requires_grad_(False); m.zero_grad(); _loss(m, s, dj, na, nb, r).backward(); g2 = {nm: p.grad.detach().clone() for nm, p in m.named_parameters() if p.grad is not None}
    for nm in g1:
        if nm in ("u", "gamma"): continue
        assert torch.equal(g1[nm], g2[nm]), nm
