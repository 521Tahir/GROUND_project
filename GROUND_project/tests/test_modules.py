"""Module-level tests: AGCA rank-r fidelity + no-N² guard, CRD bucketing cost
flat in |V|, OMP forward integrity, router shapes."""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ground.geometry.manifold import ProductManifoldOntology
from ground.modules.agca import AGCA, ConceptSignatures, exact_kappa_pairs
from ground.modules.crd import BucketedCRD, TokenConceptBuckets
from ground.modules.omp import OMP, AxiomIndex
from ground.modules.router import ConceptRouter
from ground.ontology.store import TBox


def small_manifold(n=200, d=32, seed=0):
    torch.manual_seed(seed)
    return ProductManifoldOntology(n, 2, d_e=d, d_h=d, n_subtrees=4,
                                   subtree_of=torch.randint(0, 4, (n,)))


class TestAGCA:
    def test_rank_r_approximation_error_recorded(self):
        m = small_manifold()
        sig = ConceptSignatures(m.n_concepts, rank=32)
        err = sig.fit(m, iters=150, pairs_per_iter=2048)
        assert err < 0.35, f"rank-r fit failed to converge, rmse={err}"

    def test_bias_shapes_and_no_dense_alloc(self):
        m = small_manifold()
        sig = ConceptSignatures(m.n_concepts, rank=16)
        sig.fit(m, iters=30, pairs_per_iter=512)
        agca = AGCA(m, sig, mode="rank")
        B, Tt, Tv, k, mm = 2, 5, 7, 4, 3
        ids_t = torch.randint(0, m.n_concepts, (B, Tt, k))
        w_t = torch.softmax(torch.randn(B, Tt, k), -1)
        ids_v = torch.randint(0, m.n_concepts, (B, Tv, mm))
        w_v = torch.softmax(torch.randn(B, Tv, mm), -1)
        bias = agca(ids_t, w_t, ids_v, w_v)
        assert bias.shape == (B, Tt, Tv)
        assert torch.isfinite(bias).all()
        # largest concept-indexed tensor anywhere in AGCA is phi: [N, r]
        assert sig.phi.numel() == m.n_concepts * 16

    def test_sparse_exact_path_matches_kappa(self):
        m = small_manifold()
        sig = ConceptSignatures(m.n_concepts, rank=16)
        agca = AGCA(m, sig, mode="sparse")
        ids_t = torch.tensor([[[1, 2]]]); w_t = torch.tensor([[[0.6, 0.4]]])
        ids_v = torch.tensor([[[3]]]); w_v = torch.tensor([[[1.0]]])
        bias = agca(ids_t, w_t, ids_v, w_v)
        k13 = exact_kappa_pairs(m, torch.tensor([1]), torch.tensor([3]))
        k23 = exact_kappa_pairs(m, torch.tensor([2]), torch.tensor([3]))
        expect = float(agca.lam) * (0.6 * k13 + 0.4 * k23)
        assert torch.allclose(bias.squeeze(), expect.squeeze(), atol=1e-5)


class TestCRDBucketing:
    def _crd(self, vocab):
        m = small_manifold()
        t2c = torch.full((vocab,), -1, dtype=torch.long)
        t2c[: 300] = torch.randint(0, m.n_concepts, (300,))  # 300 lexicon tokens
        buckets = TokenConceptBuckets(t2c)
        tb = TBox([str(i) for i in range(m.n_concepts)], [],
                  sub=[(i, i + 100) for i in range(50)],
                  disj=[(i, i + 50) for i in range(40)], role_ax=[],
                  subtree_of=[0] * m.n_concepts)
        crd = BucketedCRD(m, buckets, torch.tensor(tb.disj_closed()),
                          tb.sub_closure(), beta0=4.0, h0=2.0)
        crd.set_prefix_concepts([0, 1, 2])
        return crd

    def test_cost_flat_in_vocab_size(self):
        """Per-step cost must be ~independent of |V| (METHODOLOGY §6)."""
        times = {}
        for vocab in (8_000, 32_000, 128_000):
            crd = self._crd(vocab)
            scores = torch.randn(1, vocab)
            crd(torch.zeros(1, 3, dtype=torch.long), scores)  # warmup
            t0 = time.perf_counter()
            for _ in range(20):
                crd(torch.zeros(1, 3, dtype=torch.long), scores)
            times[vocab] = time.perf_counter() - t0
        ratio = times[128_000] / max(times[8_000], 1e-9)
        assert ratio < 8.0, f"CRD cost grew {ratio:.1f}x over 16x vocab — bucketing not wired"

    def test_entropy_gate_reduces_beta_when_confident(self):
        crd = self._crd(8000)
        confident = torch.zeros(1, 8000); confident[0, 5] = 50.0
        uniform = torch.zeros(1, 8000)
        out_c = crd(torch.zeros(1, 1, dtype=torch.long), confident.clone())
        out_u = crd(torch.zeros(1, 1, dtype=torch.long), uniform.clone())
        # penalty magnitude applied to mapped violating tokens
        d_c = (confident - out_c).abs().max()
        d_u = (uniform - out_u).abs().max()
        assert d_u > d_c, "entropy gate must penalize uncertain steps more"

    def test_unmapped_tokens_untouched(self):
        crd = self._crd(8000)
        scores = torch.randn(1, 8000)
        out = crd(torch.zeros(1, 1, dtype=torch.long), scores.clone())
        untouched = (crd.buckets.token_to_concept < 0)
        assert torch.equal(out[0][untouched], scores[0][untouched])


class TestOMP:
    def test_forward_shapes_gate_and_grad(self):
        m = small_manifold()
        tb_ax = {"sub": torch.tensor([[i, i + 100] for i in range(50)]),
                 "disj": torch.tensor([[i, i + 50] for i in range(40)]),
                 "role": torch.empty(0, 3, dtype=torch.long)}
        idx = AxiomIndex(tb_ax, m.n_concepts)
        omp = OMP(hidden_size=64, manifold=m, axiom_index=idx, top_k=4)
        omp.train()
        h = torch.randn(2, 6, 64, requires_grad=True)
        h_out, aux = omp(h)
        assert h_out.shape == h.shape
        assert torch.isfinite(h_out).all()
        assert 0.0 < float(aux["gate_mean"]) < 1.0
        h_out.sum().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert omp.w_e.weight.grad is not None

    def test_forward_accepts_bf16_stream(self):
        """R6 regression: decoder streams are bf16; a dtype mismatch in OMP
        was silently swallowed by the hook wrapper, disabling the module for
        an entire training run (gate_running_mean stayed 0.0). OMP must
        accept a bf16 stream, modify it, and update gate telemetry."""
        m = small_manifold()
        tb_ax = {"sub": torch.tensor([[i, i + 100] for i in range(50)]),
                 "disj": torch.tensor([[i, i + 50] for i in range(40)]),
                 "role": torch.empty(0, 3, dtype=torch.long)}
        idx = AxiomIndex(tb_ax, m.n_concepts)
        omp = OMP(hidden_size=64, manifold=m, axiom_index=idx, top_k=4)
        omp.train()
        h = torch.randn(2, 6, 64).to(torch.bfloat16)
        h_out, aux = omp(h)
        assert h_out.dtype == torch.bfloat16
        assert not torch.equal(h_out, h), "OMP wrote nothing back"
        assert float(omp.gate_updates) == 1.0
        assert 0.0 < float(omp.gate_running_mean) < 1.0

    def test_router_topk(self):
        r = ConceptRouter(32, 500, top_k=8)
        ids, w = r(torch.randn(3, 4, 32))
        assert ids.shape == (3, 4, 8) and w.shape == (3, 4, 8)
        assert torch.allclose(w.sum(-1), torch.ones(3, 4), atol=1e-5)


class TestCRDWiring:
    def test_push_prefix_concept_updates_crd(self):
        """R6 regression: CRD's prefix was never fed at decode — it saw []
        and returned scores unchanged for every generation (2.0.7)."""
        class FakeCRD:
            def __init__(self):
                self.got = None
            def set_prefix_concepts(self, ids):
                self.got = list(ids)

        class Host:
            _push_prefix_concept = __import__(
                "ground.models.ground_vlm", fromlist=["GroundQwen"]
            ).GroundQwen._push_prefix_concept

        h = Host()
        h._ctx = {}
        h.crd = FakeCRD()
        h._push_prefix_concept(7)
        assert h.crd.got == [7]
        h._push_prefix_concept(7)          # dedupe: no growth
        assert h.crd.got == [7]
        h._push_prefix_concept(9)
        assert h.crd.got == [7, 9]
        for c in range(100, 100 + 70):     # cap honored
            h._push_prefix_concept(c)
        assert len(h.crd.got) <= 64

    def test_call_handles_logits_wider_than_tokenizer(self):
        """Qwen pads embeddings: logits 152064 vs tokenizer 151665. CRD must
        pad its token→concept map, not crash (latent until the prefix feed
        was wired; caused 1000/1000 empty generations)."""
        crd = TestCRDBucketing._crd(TestCRDBucketing(), 8000)
        wide = torch.randn(1, 8400)          # logits wider than t2c
        out = crd(torch.zeros(1, 1, dtype=torch.long), wide.clone())
        assert out.shape == wide.shape
        assert torch.isfinite(out).all()
        assert not torch.equal(out, wide), "violations must apply"
