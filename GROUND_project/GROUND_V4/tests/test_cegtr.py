"""Property tests for C4 (CEGTR) against brute-force truth tables."""
import itertools, random, sys
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
from cegtr.cegtr import depends_on, violates_monotone, check, mentions, repair_loop, fvars, category_definitions, expand

def truth(f, a):
    k = next(iter(f))
    if k == "leaf": return a[f["leaf"]]
    if k == "not": return not truth(f["not"], a)
    v = [truth(x, a) for x in f[k]]; return all(v) if k == "and" else any(v)

def rf(rng, names, d):
    if d == 0 or rng.random() < 0.3: return {"leaf": rng.choice(names)}
    r = rng.random()
    if r < 0.25: return {"not": rf(rng, names, d - 1)}
    return {("and" if r < 0.6 else "or"): [rf(rng, names, d - 1) for _ in range(2)]}

def test_depends_and_monotone_match_truth_tables():
    rng = random.Random(11); names = ["a", "b", "c", "d"]
    for _ in range(300):
        f = rf(rng, names, 3); vs = sorted(fvars(f))
        for x in names:
            others = [v for v in vs if v != x]; dep = inc_bad = dec_bad = False
            for bits in itertools.product((False, True), repeat=len(others)):
                a = dict(zip(others, bits)); t1 = truth(f, {**a, x: True}) if x in vs else truth(f, a); t0 = truth(f, {**a, x: False}) if x in vs else t1
                dep |= t1 != t0; inc_bad |= (t0 and not t1); dec_bad |= (t1 and not t0)
            assert (depends_on(f, x) is not None) == dep if x in vs else depends_on(f, x) is None
            if x in vs:
                assert (violates_monotone(f, x, True) is not None) == inc_bad
                assert (violates_monotone(f, x, False) is not None) == dec_bad

def test_counterexample_is_real():
    f = {"and": [{"leaf": "a"}, {"not": {"leaf": "b"}}]}
    w = violates_monotone(f, "b", True)        # adding b makes f false
    assert w is not None and truth(f, {"a": "a" in w, "b": False}) and not truth(f, {"a": "a" in w, "b": True})

def test_check_on_templated_text():
    text = 'In this task, an image shows a "S" if and only if it contains a dog, and does not contain any cat.'
    good = {"and": [{"leaf": "dog"}, {"not": {"leaf": "cat"}}]}
    bad = {"and": [{"leaf": "dog"}, {"leaf": "cat"}]}                      # polarity error on cat
    assert check(good, text, ["dog", "cat", "car"])[1] == []
    viol = check(bad, text, ["dog", "cat", "car"])[1]; assert any(k == "D3-" and x == "cat" for k, x, _ in viol)
    extra = {"and": [{"leaf": "dog"}, {"not": {"leaf": "cat"}}, {"leaf": "car"}]}
    assert any(k == "D2" and x == "car" for k, x, _ in check(extra, text, ["dog", "cat", "car"])[1])

def test_repair_loop_converges_with_oracle_translator():
    text = 'In this task, an image shows a "S" if and only if it contains a dog, and does not contain any cat.'
    answers = iter(["ANSWER: dog & cat", "ANSWER: dog & !cat"])
    def translate(fb): return next(answers)
    def parse(raw):
        return {"and": [{"leaf": "dog"}, {"leaf": "cat"}]} if "!cat" not in raw else {"and": [{"leaf": "dog"}, {"not": {"leaf": "cat"}}]}
    out = repair_loop(text, ["dog", "cat"], translate, parse, rounds=3)
    assert out["rounds"] == 1 and out["certificate"]["unsatisfied"] == []

def test_category_expansion_from_text():
    text = ('In this task, an image shows a "S" if and only if it either contains a "instrument" or does not contain any "blicket". '
            'A "instrument" is any of the following: a clock, a parking meter. A "blicket" is any of the following: a "kiki", a toothbrush. '
            'A "kiki" is any of the following: a sink, an apple. In this task, the following do NOT count as "kiki": apple.')
    D = category_definitions(text); V = {"clock", "parking meter", "toothbrush", "sink", "apple"}
    assert expand("blicket", D, V) == {"toothbrush", "sink"}
    pol = mentions(text, V); assert pol["clock"] == {"+"} and pol["sink"] == {"-"} and "apple" not in pol
    ref = {"or": [{"leaf": "clock"}, {"leaf": "parking meter"}, {"not": {"or": [{"leaf": "toothbrush"}, {"leaf": "sink"}]}}]}
    assert check(ref, text, V)[1] == []


def test_v4_phrasing_polarity_and_definitions():
    from cegtr.cegtr import mentions, check
    V = ["cup", "bowl", "dog", "cat", "car"]
    text = ('In this task, an image shows "zuk" exactly when (there is at least one "dish" and it is not the case that '
            '(there is at least one "pet" or there is at least one "car")). "dish" consists exactly of: cup, bowl. '
            '"pet" includes: dog, cat, and also other kinds of pet that are not listed. In this task, the following do NOT count as "pet": cat.')
    pol = mentions(text, V)
    assert pol == {"cup": {"+"}, "bowl": {"+"}, "dog": {"-"}, "car": {"-"}}
    good = {"and": [{"or": [{"leaf": "cup"}, {"leaf": "bowl"}]}, {"not": {"or": [{"leaf": "dog"}, {"leaf": "car"}]}}]}
    bad = {"and": [{"or": [{"leaf": "cup"}, {"leaf": "bowl"}]}, {"or": [{"leaf": "dog"}, {"leaf": "car"}]}]}
    assert not check(good, text, V)[1]
    assert any(k.startswith("D3") for k, _, _ in check(bad, text, V)[1])
