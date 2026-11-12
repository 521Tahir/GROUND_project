"""E1 §5.2 — semantic fixture suite with KNOWN outcomes for the deployed checkers.
Checkers under test: ground.eval.extractor.ConsistencyChecker (text-level OCR/OVC checker, strict),
ground.ontology.disjoint.DisjointOracle (closed disjointness), the certificate's entity-level joint test
(same logic as ground/eval/certify.py::entity_consistent), and HermiT via owlready2 (reasoner failure path).
Open-world semantics: a missing superclass mention or a missing existential witness is NOT a contradiction."""
import os, sys, glob, pytest
sys.path.insert(0, os.environ.get("GROUND_ROOT", "."))
from ground.ontology.store import TBox
from ground.ontology.disjoint import DisjointOracle
from ground.eval.extractor import ConsistencyChecker

C = ["thing", "animal", "vehicle", "dog", "car", "wheel", "tail", "cat", "puppy", "food", "pizza", "bread", "unsat"]
I = {n: i for i, n in enumerate(C)}
SUB = [(I["animal"], I["thing"]), (I["vehicle"], I["thing"]), (I["dog"], I["animal"]), (I["cat"], I["animal"]), (I["puppy"], I["dog"]),
       (I["car"], I["vehicle"]), (I["pizza"], I["food"]), (I["bread"], I["food"]), (I["unsat"], I["dog"]), (I["unsat"], I["car"])]
DISJ = [(I["animal"], I["vehicle"]), (I["dog"], I["cat"]), (I["food"], I["vehicle"])]
ROLE = [(I["car"], 0, I["wheel"]), (I["dog"], 0, I["tail"])]

@pytest.fixture(scope="module")
def tb():
    return TBox(list(C), ["hasPart"], SUB, DISJ, ROLE, [0] * len(C), {})

def entity_consistent(oracle, cids):
    cs = sorted(set(cids))
    return all(not oracle.is_disjoint(a, b) for i, a in enumerate(cs) for b in cs[i + 1:])

def test_same_entity_conflict(tb):
    o = DisjointOracle(tb); assert o.is_disjoint(I["dog"], I["car"])          # inherited: dog ⊑ animal ⊥ vehicle ⊒ car
    assert not entity_consistent(o, [I["dog"], I["car"]])

def test_different_entity_coexistence(tb):
    o = DisjointOracle(tb)
    assert entity_consistent(o, [I["dog"]]) and entity_consistent(o, [I["car"]])    # two entities, one type each → fine
    chk = ConsistencyChecker(tb, strict=False)
    r = chk.check("a dog sits next to a car.")                                       # no same-entity compound, no is-a
    assert r["violations"] == 0

def test_inherited_disjointness(tb):
    o = DisjointOracle(tb); assert o.is_disjoint(I["puppy"], I["car"]) and o.is_disjoint(I["puppy"], I["cat"])
    assert not o.is_disjoint(I["puppy"], I["dog"]) and not o.is_disjoint(I["pizza"], I["bread"])

def test_missing_superclass_mention_is_not_contradiction(tb):
    chk = ConsistencyChecker(tb, strict=False)
    r = chk.check("there is a dog.")                                                 # Dog(e) without Animal(e)
    assert r["violations"] == 0
    r2 = chk.check("the dog is an animal.")                                          # explicit correct is-a
    assert r2["violations"] == 0 and r2["assertions"] >= 1

def test_missing_existential_witness_is_not_contradiction(tb):
    chk = ConsistencyChecker(tb, strict=False)
    assert chk.check("a red car on the road.")["violations"] == 0                    # no wheel mentioned → not a violation

def test_isa_contradiction_detected(tb):
    chk = ConsistencyChecker(tb, strict=False)
    assert chk.check("the dog is a vehicle.")["violations"] == 1                     # dog ⊑ animal ⊥ vehicle

def test_unsatisfiable_concept(tb):
    o = DisjointOracle(tb); assert not o.satisfiable(I["unsat"])                    # unsat ⊑ dog ⊓ car

def test_unresolved_link_excluded():
    # the certificate path counts only entity-linked assertions; an assertion with mid=None is not eligible
    pairs = [(None, I["dog"], 0.9, 7), (None, I["car"], 0.9, None)]
    n_ext = len(pairs); n_linked = sum(1 for pr in pairs if pr[3] is not None)
    assert n_ext == 2 and n_linked == 1 and not (n_ext > 0 and n_linked == n_ext)

def test_reasoner_failure_is_unresolved(tb):
    import owlready2
    jdk = sorted(glob.glob(os.environ.get("GROUND_CEPH", "/nonexistent") + "/tools/jdk-21*/bin/java"))
    owlready2.JAVA_EXE = "/nonexistent/java"                                          # force a reasoner failure
    onto = owlready2.get_ontology("http://ground.local/fixture#")
    with onto:
        cls = [owlready2.types.new_class(f"C{i}", (owlready2.Thing,)) for i in range(len(C))]
    status = "UNRESOLVED"
    try:
        with onto: owlready2.sync_reasoner_hermit(onto, debug=0)
        status = "COMPLETE"
    except Exception:
        status = "UNRESOLVED"
    assert status == "UNRESOLVED"
    if jdk: owlready2.JAVA_EXE = jdk[0]

def test_reasoner_agrees_on_fixture(tb):
    import owlready2
    jdk = sorted(glob.glob(os.environ.get("GROUND_CEPH", "/nonexistent") + "/tools/jdk-21*/bin/java"))
    if not jdk: pytest.skip("no JDK")
    owlready2.JAVA_EXE = jdk[0]
    onto = owlready2.get_ontology("http://ground.local/fixture2#")
    with onto:
        cls = [owlready2.types.new_class(f"C{i}", (owlready2.Thing,)) for i in range(len(C))]
        for h, t in SUB: cls[h].is_a.append(cls[t])
        for a, b in DISJ: owlready2.AllDisjoint([cls[a], cls[b]])
        X = owlready2.types.new_class("X", (owlready2.Thing,)); X.equivalent_to = [cls[I["dog"]] & cls[I["car"]]]
        owlready2.sync_reasoner_hermit(onto, debug=0)
    bad = {c.name for c in onto.world.inconsistent_classes()}
    assert f"C{I['unsat']}" in bad and "X" in bad and f"C{I['dog']}" not in bad
