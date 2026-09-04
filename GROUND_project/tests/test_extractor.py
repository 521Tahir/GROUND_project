"""Extractor tests: assertion extraction fires on genuine type violations and
stays silent on ordinary co-mention (the July false-positive failure mode)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ground.eval.extractor import ConsistencyChecker, ocr_ovc
from ground.ontology.store import TBox


def tbox():
    concepts = ["animal", "dog", "cat", "vehicle", "car", "red car",
                "furniture", "chair", "food", "pizza"]
    #            0        1      2      3          4      5
    #            6            7        8       9
    sub = [(1, 0), (2, 0), (4, 3), (5, 4), (7, 6), (9, 8)]
    disj = [(0, 3), (0, 6), (3, 8)]     # animal⊥vehicle, animal⊥furniture, vehicle⊥food
    return TBox(concepts, [], sub, disj, [], [0] * len(concepts))


class TestExtraction:
    def setup_method(self):
        self.ck = ConsistencyChecker(tbox())

    def test_type_violation_detected(self):
        r = self.ck.check("The dog is a vehicle.")
        assert r["violations"] >= 1 and r["consistent"] == 0.0

    def test_valid_isa_not_violating(self):
        r = self.ck.check("The dog is an animal.")
        assert r["violations"] == 0 and r["assertions"] >= 1

    def test_co_mention_is_not_assertion(self):
        """Ordinary scene description co-mentions disjoint categories —
        this must NOT count as a violation."""
        r = self.ck.check("A dog sits on the chair next to a car.")
        assert r["violations"] == 0

    def test_compound_violation(self):
        # adjacent compound asserts one entity of two disjoint classes
        r = self.ck.check("I see a dog car in the street.")
        assert r["violations"] >= 1

    def test_appositive(self):
        r = self.ck.check("We saw a pizza, a vehicle, on the table.")
        assert r["violations"] >= 1

    def test_ocr_ovc_aggregation(self):
        texts = ["The dog is a vehicle.", "The dog is an animal.",
                 "A cat sleeps near the chair."]
        m = ocr_ovc(texts, self.ck)
        assert abs(m["ocr"] - 2 / 3) < 1e-9
        assert m["ovc"] > 0
        assert m["assertions_per_gen"] > 0
