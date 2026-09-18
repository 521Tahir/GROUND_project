"""v3.7 AGCA semantics (Suggestion.txt §1): the κ disjointness term must make
a DECLARED-disjoint pair less compatible than a compatible pair, even when
both pairs overlap geometrically, and the gap must survive the deployed
dtype and the rank-r signature fit. Under v2 the term was identically zero;
the literal 1−exp(−ℓ⊥) fix would have inverted it (overlap = compatibility)."""
import torch

from ground.geometry.manifold import ProductManifoldOntology
from ground.modules.agca import ConceptSignatures, DisjointIndex, exact_kappa_pairs


def small_manifold(n=200, d=32, seed=0):
    torch.manual_seed(seed)
    return ProductManifoldOntology(n, 2, d_e=d, d_h=d, n_subtrees=4,
                                   subtree_of=torch.randint(0, 4, (n,)))


def _overlapping_triplet(m):
    """concepts 2 and 3 are geometrically IDENTICAL and overlap concept 1
    heavily, so only the T-Box can tell (1,2) from (1,3)."""
    with torch.no_grad():
        base = m.cen[1].clone(); u = m.u[1].clone()
        for c in (1, 2, 3):
            m.cen[c] = base + (0.01 if c > 1 else 0.0)
            m.off[c] = torch.full_like(m.off[c], 0.5)
            m.u[c] = u                       # same cone → no angular term
            m.subtree_of[c] = m.subtree_of[1]  # same curvature
    return m


def test_declared_disjoint_pair_is_less_compatible_than_compatible_pair():
    m = _overlapping_triplet(small_manifold(n=64, d=16))
    disj = DisjointIndex([(1, 3)], m.n_concepts)
    a = torch.tensor([1, 1]); b = torch.tensor([2, 3])
    k = exact_kappa_pairs(m, a, b, disj=disj)
    k = k.detach(); k_compat, k_disj = float(k[0]), float(k[1])
    assert k_compat > k_disj + 0.3, (k_compat, k_disj)
    # without the axiom the two pairs are geometrically indistinguishable
    k0 = exact_kappa_pairs(m, a, b, disj=None).detach()
    assert abs(float(k0[0]) - float(k0[1])) < 1e-5


def test_gap_survives_bf16_geometry():
    m = _overlapping_triplet(small_manifold(n=64, d=128))
    with torch.no_grad():
        m.cen.data = m.cen.data.to(torch.bfloat16).float()
        m.off.data = m.off.data.to(torch.bfloat16).float()
    disj = DisjointIndex([(1, 3)], m.n_concepts)
    k = exact_kappa_pairs(m, torch.tensor([1, 1]), torch.tensor([2, 3]), disj=disj)
    assert float(k[0] - k[1]) > 0.3


def test_index_lookup_is_symmetric_and_closed_pairs_only():
    idx = DisjointIndex([(5, 9), (2, 7)], 20)
    a = torch.tensor([5, 9, 2, 7, 5, 3]); b = torch.tensor([9, 5, 7, 2, 2, 3])
    assert idx(a, b).tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]


def test_signature_fit_learns_the_disjointness_term():
    torch.manual_seed(0)
    m = _overlapping_triplet(small_manifold(n=64, d=16))
    disj = DisjointIndex([(1, 3)], m.n_concepts)
    sig = ConceptSignatures(m.n_concepts, rank=16)
    sig.fit(m, iters=300, pairs_per_iter=1024, disj=disj)
    a = torch.tensor([1, 1]); b = torch.tensor([2, 3])
    p = torch.tanh((sig.phi[a] * sig.phi[b]).sum(-1) + sig.bias[a] + sig.bias[b] + sig.bias0)
    assert float(p[0]) > float(p[1]), p.tolist()
