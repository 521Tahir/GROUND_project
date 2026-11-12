"""v4.0 S-CRD (ADR-005 §3): existence claims read the ABox (Eq. 22–23);
span penalties suppress unevidenced and entity-inconsistent object names
(Eq. 24) and leave everything else untouched."""
import torch

from ground.modules.abox import build_abox
from ground.modules.scrd import ClaimParser, SpanCRD, YesNoShift, claim_score

N = 10
ANC = {3: {1, 0}, 1: {0}, 5: {4}}
DISJ = {1: {4, 5}, 4: {1, 3}, 3: {4, 5}, 5: {1, 3}}


def _abox():
    gh, gw = 3, 4
    probs = torch.full((gh * gw, N), 0.05); null = torch.full((gh * gw,), 0.9)
    for c in (0, 1, 4, 5):
        probs[c, 3] = 0.8; null[c] = 0.1          # one entity: concept 3 (dog)
    return build_abox(probs, null, gh, gw, ANC, DISJ, tau_e=0.5, min_cells=2)


class _Matcher:
    def __init__(self, names): self.names = names
    def find(self, words):
        return [(i, i + 1, self.names.index(w)) for i, w in enumerate(words) if w in self.names]


def test_claim_parser_and_score():
    names = ["animal", "canine", "x", "dog", "vehicle", "car", "y", "z", "image", "there"]
    cp = ClaimParser(_Matcher(names), names, stoplist=set())
    assert cp.is_yesno("Is there a dog in the image?")
    assert cp.is_yesno("Is there a dog in the image? Answer the question using a single word or phrase.")
    assert cp.is_yesno("Are there any dogs in the picture?")
    assert cp.is_yesno("Does the image contain a car?")
    assert cp.is_yesno("Is a dog visible?")
    assert not cp.is_yesno("Describe the image.")
    # v4.2.2: general yes/no questions are not existence claims
    assert not cp.is_yesno("Is the dog wearing a collar?")
    assert not cp.is_yesno("Is the car red?")
    assert cp.concepts("Is there a dog in the image?") == [3]
    # v4.1.8: the harness instruction suffix must not supply the claimed concept
    assert cp.concepts("Is there a dog in the image? Answer with a single car or z.") == [3]
    # v4.2.5 bare-claim rule: only "∃e.C(e)" questions are existence claims
    assert cp.concepts("Are there any dogs in the picture?") == [3]
    assert cp.concepts("Does the image contain a car?") == [5]
    assert cp.concepts("Is a dog visible?") == [3]
    assert cp.concepts("Is there a dog in the imange?") == [3]           # POPE's own typo
    assert cp.concepts("Does the dog appear in this image?") == [3]
    assert cp.concepts("Is the dog present in the image?") == [3]
    assert cp.concepts("Is there only one dog in the image?") == []      # count
    assert cp.concepts("Is there no dog in this picture?") == []         # negation
    assert cp.concepts("Is there a x dog in the image?") == []           # attribute / modifier
    assert cp.concepts("Is there a dog near the car?") == []             # relation
    assert cp.concepts("Is the car red in this image?") == []            # attribute
    assert cp.concepts("Are there two dogs?") == []
    assert cp.concepts("Is there a car dog in the image?") == [3]        # noun compound → head
    assert cp.concepts("Is the car dog present?") == []                  # subject form: one concept
    ab = _abox()
    s_dog = claim_score(ab, 3, DISJ); s_animal = claim_score(ab, 0, DISJ)
    s_car = claim_score(ab, 5, DISJ)
    assert s_dog > 0.7 and s_animal >= s_dog          # lifted evidence
    assert s_car < s_dog and s_car < 0.2               # unevidenced + disjoint with the dog
    assert claim_score(None, 3, DISJ) is None


def test_yes_no_shift_fires_once():
    sh = YesNoShift(yes_ids=[1], no_ids=[2], s=0.9, alpha=2.0, s0=0.5)
    sc = torch.zeros(1, 4)
    out = sh(None, sc.clone())
    assert abs(float(out[0, 1]) - 0.8) < 1e-6 and abs(float(out[0, 2]) + 0.8) < 1e-6
    out2 = sh(None, sc.clone())
    assert torch.equal(out2, sc)                        # first token only


class _GM:
    def __init__(self, ab, index, cur=None):
        self._ctx = {"abox": ab}; self._evidence_index = index
        class _C: pass
        self.crd = _C(); self.crd._cur_concept = cur


def test_span_penalty_targets_unevidenced_and_disjoint_only():
    ab = _abox()
    # tokens: 11 → concept 3 (dog, evidenced), 12 → 5 (car, unevidenced & disjoint),
    # 13 → 0 (animal, lifted), 14 → non-object
    index = {11: torch.tensor([3]), 12: torch.tensor([5]), 13: torch.tensor([0])}
    sc = torch.zeros(1, 16); sc[0, [11, 12, 13, 14]] = 5.0
    # no entity in scope → image-level evidence only
    out = SpanCRD(_GM(ab, index, cur=None), DISJ, ANC, tau=0.5, gamma_v=2.0, gamma_o=1.0)(None, sc.clone())
    assert float(out[0, 11]) == 5.0 and float(out[0, 13]) == 5.0 and float(out[0, 14]) == 5.0
    assert float(out[0, 12]) < 5.0 - 0.8                  # deficit ≥ 0.45 → −0.9
    # dog entity in scope → re-typing it as a car also pays the disjointness mass
    out2 = SpanCRD(_GM(ab, index, cur=3), DISJ, ANC, tau=0.5, gamma_v=2.0, gamma_o=1.0)(None, sc.clone())
    assert float(out2[0, 12]) < float(out[0, 12])
    assert float(out2[0, 11]) == 5.0
