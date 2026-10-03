"""G06 — Eq. (7) entity-scoped conflict: bounded maximum with assertion history, provenance fields,
and the runtime → trace → figure-annotation path. Float tolerance: 1e-6 (fp32 evidence)."""
import json, os
import pytest, torch

from ground.modules.abox import ImageABox, Entity, entity_conflicts, entity_conflict_detail, conflict_reduce_mode
from ground.modules.scrd import SpanCRD, claim_score_detail

TOL = 1e-6
# concepts: 0 animal, 1 dog, 2 plant, 3 tree, 4 car; disjoint: dog⊥{plant,tree,car}, animal⊥{plant,tree,car}
DISJ = {1: {2, 3, 4}, 0: {2, 3, 4}, 2: {0, 1}, 3: {0, 1}, 4: {0, 1}}
LOCAL = [0, 1, 2, 3, 4]


def _abox(qs, n_ent=1):
    """entities with explicit lifted posteriors over LOCAL (one row per entity)."""
    ab = ImageABox(gh=4, gw=4, local=LOCAL, pos={c: i for i, c in enumerate(LOCAL)})
    for k in range(n_ent):
        ab.entities.append(Entity(id=k, cells=[k], concept=1, prob=0.9, bbox=(0, 0, 1, 1), q=torch.tensor(qs[k], dtype=torch.float32)))
    ab.evidence = torch.stack([e.q for e in ab.entities]).max(0).values
    return ab


def test_1_no_applicable_disjoint_concepts_is_zero():
    ab = _abox([[0.9, 0.9, 0.0, 0.0, 0.0]])
    d = entity_conflict_detail(ab, 4, 0, {4: set()})      # car has no declared disjoint concepts
    assert d.raw == 0.0 and d.concept is None and d.n_terms == 0


def test_2_below_threshold_and_no_assertion_is_zero():
    ab = _abox([[0.1, 0.1, 0.19, 0.15, 0.0]])
    d = entity_conflict_detail(ab, 1, 0, DISJ, min_q=0.2)
    assert d.raw == 0.0 and d.n_terms == 0


def test_3_max_not_sum_02_and_07():
    ab = _abox([[0.0, 0.0, 0.2, 0.7, 0.0]])             # plant 0.2, tree 0.7 both disjoint with dog
    d = entity_conflict_detail(ab, 1, 0, DISJ)
    assert abs(d.raw - 0.7) < TOL and d.concept == 3 and d.source == "evidence"
    assert abs(d.legacy_mass - 0.9) < TOL                # the legacy sum is kept only as provenance
    assert abs(entity_conflicts(ab, 1, 0, DISJ, reduce="max") - 0.7) < TOL
    assert abs(entity_conflicts(ab, 1, 0, DISJ, reduce="sum") - 0.9) < TOL


def test_4_completed_incompatible_assertion_gives_one():
    ab = _abox([[0.0, 0.0, 0.3, 0.0, 0.0]])
    ab.asserted = {0: {4}}                                # car(e0) already asserted and entity-linked
    d = entity_conflict_detail(ab, 1, 0, DISJ)
    assert d.raw == 1.0 and d.concept == 4 and d.source == "assertion"


def test_5_duplicate_or_inherited_labels_do_not_increase_max():
    # tree 0.9 and its lifted ancestor plant 0.9 (same evidence through the hierarchy)
    ab = _abox([[0.0, 0.0, 0.9, 0.9, 0.0]])
    d = entity_conflict_detail(ab, 1, 0, DISJ)
    assert abs(d.raw - 0.9) < TOL and abs(d.legacy_mass - 1.8) < TOL
    ab.asserted = {0: {3, 2}}                              # both also asserted
    assert entity_conflict_detail(ab, 1, 0, DISJ).raw == 1.0


def test_6_other_entity_evidence_and_assertions_do_not_enter():
    ab = _abox([[0.0, 0.9, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.95, 0.0]], n_ent=2)
    ab.asserted = {1: {4}}                                 # car asserted on entity 1 only
    assert entity_conflict_detail(ab, 1, 0, DISJ).raw == 0.0
    assert entity_conflict_detail(ab, 1, 1, DISJ).raw == 1.0


def test_7_timesteps_do_not_mix():
    ab = _abox([[0.0, 0.9, 0.0, 0.0, 0.0]])
    r0 = entity_conflict_detail(ab, 1, 0, DISJ).raw        # step t: nothing asserted
    ab.asserted.setdefault(0, set()).add(4)                 # step t+1: car(e0) completed
    r1 = entity_conflict_detail(ab, 1, 0, DISJ).raw
    assert r0 == 0.0 and r1 == 1.0
    ab2 = _abox([[0.0, 0.9, 0.0, 0.0, 0.0]])                # a fresh image/ABox starts with an empty history
    assert entity_conflict_detail(ab2, 1, 0, DISJ).raw == 0.0


def test_8_weight_above_one_leaves_raw_bounded():
    ab = _abox([[0.0, 0.0, 0.95, 0.9, 0.0]])
    d = entity_conflict_detail(ab, 1, 0, DISJ)
    gamma_o = 4.0
    assert 0.0 <= d.raw <= 1.0 and abs(gamma_o * d.raw - 3.8) < TOL


class _GM:
    def __init__(self, ab, index, cur=None):
        self._ctx = {"abox": ab}; self._evidence_index = index
        self.crd = type("C", (), {"_cur_concept": cur})() if cur is not None else None


def test_9_runtime_and_exported_trace_agree(monkeypatch):
    monkeypatch.setenv("GROUND_SCRD_TRACE", "1"); monkeypatch.delenv("GROUND_CONFLICT_REDUCE", raising=False)
    ab = _abox([[0.0, 0.9, 0.2, 0.7, 0.0]])               # dog entity with tree 0.7 / plant 0.2 mass
    index = {12: torch.tensor([4])}                        # token 12 → car (unevidenced on e0, disjoint with dog)
    gm = _GM(ab, index, cur=1)
    sc = torch.zeros(1, 16); sc[0, 12] = 5.0
    proc = SpanCRD(gm, DISJ, {}, tau=0.5, gamma_v=2.0, gamma_o=3.0)
    out = proc(torch.zeros(1, 3, dtype=torch.long), sc.clone())
    ev = gm._ctx["scrd_trace"][-1]
    # car on the dog entity: raw conflict = max(dog 0.9) = 0.9 (dog is disjoint with car)
    assert abs(ev["raw_conflict"] - 0.9) < TOL and ev["conflict_weight"] == 3.0
    assert abs(ev["weighted_conflict_penalty"] - 2.7) < TOL
    assert abs(ev["total_decoding_penalty"] - (ev["visual_penalty"] + ev["weighted_conflict_penalty"])) < TOL
    assert abs((5.0 - float(out[0, 12])) - ev["total_decoding_penalty"]) < 1e-4   # the logit moved by exactly the recorded penalty
    assert ev["entity_id"] == 0 and ev["candidate_concept"] == 4 and ev["conflicting_concept"] == 1 and ev["conflict_source"] == "evidence"
    assert 0.0 <= ev["raw_conflict"] <= 1.0 and ev["conflict_reduce"] == "max"


def test_10_nonfinite_evidence_is_detected():
    ab = _abox([[0.0, 0.9, float("nan"), 0.7, 0.0]])
    with pytest.raises(ValueError):
        entity_conflict_detail(ab, 1, 0, DISJ)
    ab2 = _abox([[0.0, 0.9, 1.7, 0.7, 0.0]])              # a logit-like value, not a probability
    with pytest.raises(ValueError):
        entity_conflict_detail(ab2, 1, 0, DISJ)


def test_11_claim_fusion_distinguishes_raw_and_lambda_weighted():
    ab = _abox([[0.0, 0.0, 0.0, 0.8, 0.0]])               # a tree entity; query: dog
    d = claim_score_detail(ab, 1, DISJ, lam=0.5, mode="image")
    assert abs(d["raw_conflict"] - 0.8) < TOL and d["claim_lambda"] == 0.5 and abs(d["weighted_conflict"] - 0.4) < TOL
    assert abs(d["score"] - (d["e_hat"] - 0.4)) < TOL and d["conflicting_concept"] == 3 and d["entity_id"] == 0


def test_12_end_to_end_annotation_from_trace_record(tmp_path, monkeypatch):
    """runtime → trace.jsonl → figure annotation string (the Figure 3 path)."""
    monkeypatch.setenv("GROUND_SCRD_TRACE", "1"); monkeypatch.delenv("GROUND_CONFLICT_REDUCE", raising=False)
    ab = _abox([[0.0, 0.9, 0.0, 0.0, 0.0]]); gm = _GM(ab, {12: torch.tensor([4])}, cur=1)
    sc = torch.zeros(1, 16); sc[0, 12] = 5.0
    SpanCRD(gm, DISJ, {}, tau=0.5, gamma_v=2.0, gamma_o=1.0)(torch.zeros(1, 3, dtype=torch.long), sc)
    rec = {"image_id": 1, "events": gm._ctx["scrd_trace"]}
    p = tmp_path / "trace.jsonl"; p.write_text(json.dumps(rec) + "\n")
    e = json.loads(p.read_text())["events"][0]
    from scripts.figures.fig_scrd import annotate_event
    txt = annotate_event(e)
    assert "raw conflict 0.90" in txt and "γ_O·conflict = 0.90" in txt and "penalty" in txt
    assert 0.0 <= e["raw_conflict"] <= 1.0
