"""SpanCRDv2 (V2 recovery) — software-correctness gates: exact-zero abstention below the link gate, per-step and cumulative
caps, shared-prefix min policy, legacy spec == deployed SpanCRD."""
import os, sys, torch
sys.path.insert(0, os.environ.get("GROUND_ROOT", "."))
from ground.modules.abox import build_abox
from ground.modules.scrd import SpanCRD, SpanCRDv2
N = 10; ANC = {3: {1, 0}, 1: {0}, 5: {4}}; DISJ = {1: {4, 5}, 4: {1, 3}, 3: {4, 5}, 5: {1, 3}}
def _abox():
    gh, gw = 3, 4; probs = torch.full((gh * gw, N), 0.05); null = torch.full((gh * gw,), 0.9)
    for c in (0, 1, 4, 5): probs[c, 3] = 0.8; null[c] = 0.1
    return build_abox(probs, null, gh, gw, ANC, DISJ, tau_e=0.5, min_cells=2)
class _GM:
    def __init__(self, ab, index, cur=None, mid=0):
        self._ctx = {"abox": ab}; self._evidence_index = index
        class _C: pass
        self.crd = _C(); self.crd._cur_concept = cur; self.crd.mention_id = mid
INDEX = {11: torch.tensor([3]), 12: torch.tensor([5]), 13: torch.tensor([0]), 15: torch.tensor([5, 3])}   # 15 = shared prefix (car|dog)
def _sc(): sc = torch.zeros(1, 16); sc[0, [11, 12, 13, 14, 15]] = 5.0; return sc
def test_legacy_spec_matches_deployed():
    ab = _abox()
    a = SpanCRD(_GM(ab, INDEX, cur=3), DISJ, ANC, 0.5, 2.0, 1.0)(None, _sc()); b = SpanCRDv2(_GM(ab, INDEX, cur=3), DISJ, ANC, 0.5, 2.0, 1.0, spec="")(None, _sc())
    assert torch.allclose(a, b)
def test_link_gate_gives_exact_zero_without_entity():
    ab = _abox(); out = SpanCRDv2(_GM(ab, INDEX, cur=None), DISJ, ANC, 0.5, 2.0, 1.0, spec="qmin=0.6,absence=gated")(None, _sc())
    assert torch.equal(out, _sc())                        # no entity in scope -> abstain from every intervention (penalty exactly 0)
def test_link_gate_passes_for_resolved_entity_and_blocks_weak_link():
    ab = _abox()
    strong = SpanCRDv2(_GM(ab, INDEX, cur=3), DISJ, ANC, 0.5, 2.0, 1.0, spec="qmin=0.6,absence=gated")(None, _sc())
    assert float(strong[0, 12]) < 5.0                     # dog entity resolved (q=0.8 >= 0.6): re-typing as car is penalised
    weak = SpanCRDv2(_GM(ab, INDEX, cur=3), DISJ, ANC, 0.5, 2.0, 1.0, spec="qmin=0.9,absence=gated")(None, _sc())
    assert torch.equal(weak, _sc())                       # link below the gate -> exactly zero
def test_step_cap_and_cumulative_cap():
    ab = _abox(); p = SpanCRDv2(_GM(ab, INDEX, cur=3), DISJ, ANC, 0.5, 2.0, 8.0, spec="umax=0.5,cmax=0.7")
    o1 = p(None, _sc()); assert abs(5.0 - float(o1[0, 12]) - 0.5) < 1e-6          # per-step cap 0.5 (uncapped would be 0.9 + 8*0.8)
    o2 = p(torch.tensor([[1]]), _sc()); assert abs(5.0 - float(o2[0, 12]) - 0.2) < 1e-6   # cumulative cap 0.7 -> only 0.2 left
    o3 = p(torch.tensor([[1, 2]]), _sc()); assert float(o3[0, 12]) == 5.0        # exhausted
def test_prefix_min_policy_bounds_shared_prefix():
    ab = _abox()
    leg = SpanCRDv2(_GM(ab, INDEX, cur=3), DISJ, ANC, 0.5, 2.0, 1.0, spec="prefix=legacy")(None, _sc())
    mn = SpanCRDv2(_GM(ab, INDEX, cur=3), DISJ, ANC, 0.5, 2.0, 1.0, spec="prefix=min")(None, _sc())
    assert float(mn[0, 15]) == 5.0 and float(leg[0, 15]) == 5.0 or float(mn[0, 15]) >= float(leg[0, 15])   # token 15 reads as dog (supported) or car: min policy never exceeds the best-supported reading's penalty
    assert float(mn[0, 15]) == 5.0                          # one reading (dog) deserves no penalty -> shared prefix untouched
