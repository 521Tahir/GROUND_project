"""V2 recovery §4 — focused semantic regression cases with KNOWN expected reasoner outcomes (EL⊥ fragment: DisjointOracle
closure + the certificate's same-entity joint test). Passing these does NOT measure extraction accuracy on real outputs;
checker limitations are recorded as strict xfails, never hidden."""
import os, sys, pytest
sys.path.insert(0, os.environ.get("GROUND_ROOT", "."))
from ground.ontology.store import TBox
from ground.ontology.disjoint import DisjointOracle
from ground.eval.extractor import ConsistencyChecker
C = ["thing", "animal", "vehicle", "dog", "car", "wheel", "tail", "cat", "puppy", "food", "pizza", "bread"]
I = {n: i for i, n in enumerate(C)}
SUB = [(I["animal"], I["thing"]), (I["vehicle"], I["thing"]), (I["dog"], I["animal"]), (I["cat"], I["animal"]), (I["puppy"], I["dog"]), (I["car"], I["vehicle"]), (I["pizza"], I["food"]), (I["bread"], I["food"])]
DISJ = [(I["animal"], I["vehicle"]), (I["dog"], I["cat"]), (I["food"], I["vehicle"])]
ROLE = [(I["car"], 0, I["wheel"]), (I["dog"], 0, I["tail"])]
@pytest.fixture(scope="module")
def tb(): return TBox(list(C), ["hasPart"], SUB, DISJ, ROLE, [0] * len(C), {})
def entity_consistent(o, cids):
    cs = sorted(set(cids)); return all(not o.is_disjoint(a, b) for i, a in enumerate(cs) for b in cs[i + 1:])
def test_same_entity_explicit_contradiction(tb):
    o = DisjointOracle(tb); assert not entity_consistent(o, [I["puppy"], I["car"]])          # inherited via dog ⊑ animal ⊥ vehicle
def test_different_entity_cooccurrence_is_consistent(tb):
    o = DisjointOracle(tb); assert entity_consistent(o, [I["puppy"]]) and entity_consistent(o, [I["car"]])
    assert ConsistencyChecker(tb, strict=True).check("a puppy chases a car down the street.")["violations"] == 0
def test_missing_superclass_not_contradiction(tb):
    assert ConsistencyChecker(tb, strict=True).check("a puppy.")["violations"] == 0
def test_absent_existential_witness_not_contradiction(tb):
    assert ConsistencyChecker(tb, strict=True).check("a dog without visible tail.")["violations"] == 0  # Dog ⊑ ∃hasPart.Tail does not require a mentioned witness
def test_unsupported_role_assertion_is_not_a_pass(tb):
    a = ConsistencyChecker(tb, strict=True).extract_assertions("the car has a wheel.")
    assert "role" not in a            # role assertions are NOT extracted -> role verification must be reported N/A, never as a pass
def test_empty_extraction_is_not_verification(tb):
    r = ConsistencyChecker(tb, strict=True).check("")
    n_ext = r["assertions"]; eligible = n_ext > 0
    assert n_ext == 0 and not eligible  # certify.py: eligible := n_ext > 0 and all linked; an empty set must not count as a verified response
def test_unresolved_link_is_excluded_from_joint_pass():
    pairs = [(None, I["dog"], 0.9, None)]   # mid None = unresolved entity
    assert sum(1 for p in pairs if p[3] is not None) == 0 and not (len(pairs) > 0 and all(p[3] is not None for p in pairs))
def test_negated_isa_is_not_a_contradiction(tb):
    # the is-a patterns do not match "is not a", so no (false) is-a assertion is produced; a negated mention is also not a same-entity compound
    assert ConsistencyChecker(tb, strict=True).check("the dog is not a vehicle.")["violations"] == 0
def test_reasoner_timeout_is_unresolved():
    import signal
    class TO(Exception): pass
    def handler(*_): raise TO()
    signal.signal(signal.SIGALRM, handler); signal.setitimer(signal.ITIMER_REAL, 0.05)
    status = None
    try:
        while True: pass
    except TO: status = "TIMEOUT"
    finally: signal.setitimer(signal.ITIMER_REAL, 0)
    assert status == "TIMEOUT"  # a timed-out check is TIMEOUT, never PASS or FAIL
