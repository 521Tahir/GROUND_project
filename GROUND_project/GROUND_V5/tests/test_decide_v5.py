"""Property tests for the V5 decision procedure against oracles that share no code with it."""
import itertools, random, sys, math
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V5/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
from ground_v5.decide import Agg, bounds, value, three_state, leaves_of, externals_of
from ground_onto.semantics import T, F, U
from ground_onto.decide import eval3
R = random.Random(5)
def rand_formula(vs, depth=0):
    if depth > 2 or R.random() < 0.3:
        v = R.choice(vs); return {"missing": v[1:]} if v.startswith("?") else {"leaf": v}
    k = R.choice(["and", "or", "not"])
    if k == "not": return {"not": rand_formula(vs, depth + 1)}
    return {k: [rand_formula(vs, depth + 1) for _ in range(R.randint(2, 3))]}
def brute_p(f, pr):
    """P(f) under independence by brute-force enumeration (oracle)."""
    vs = sorted(set(leaves_of(f)) | set(externals_of(f))); tot = 0.0
    for bits in itertools.product((0, 1), repeat=len(vs)):
        a = dict(zip(vs, bits)); w = 1.0
        for v in vs: w *= pr[v] if a[v] else 1 - pr[v]
        tot += w * ev(f, a)
    return tot
def ev(f, a):
    k = next(iter(f))
    if k == "leaf": return a[f["leaf"]]
    if k == "missing": return a["?" + f["missing"]]
    if k == "not": return 1 - ev(f["not"], a)
    vals = [ev(x, a) for x in f[k]]; return min(vals) if k == "and" else max(vals)
def test_product_equals_wmc_and_externals_free():
    for _ in range(300):
        vs = ["a", "b", "c", "d", "?m"][:R.randint(2, 5)]; f = rand_formula(vs)
        pr = {v: R.random() for v in vs}; agg = Agg("product")
        lo, hi = bounds(f, pr, agg); ext = externals_of(f)
        vals = [brute_p(f, {**pr, **{e: float(bit) for e, bit in zip(ext, bits)}}) for bits in itertools.product((0, 1), repeat=len(ext))]
        assert abs(lo - min(vals)) < 1e-9 and abs(hi - max(vals)) < 1e-9
def test_degenerate_probabilities_reduce_to_exact_supervaluation():
    for kind in ("product", "godel", "twolevel", "frank"):
        agg = Agg(kind, 0.1)
        for _ in range(300):
            vs = ["a", "b", "c", "?m", "?n"][:R.randint(2, 5)]; f = rand_formula(vs)
            dec = {v: R.choice([T, F]) for v in vs if not v.startswith("?")}; pr = {v: (1.0 if dec[v] == T else 0.0) for v in dec}
            lo, hi = bounds(f, pr, agg); got = three_state(lo, hi, 0.5, 0.5)
            want = {T: "YES", F: "NO", U: "UNKNOWN"}[eval3(f, dec, "exact")]
            assert got == want, (kind, f, dec, lo, hi, got, want)
def test_godel_is_min_max_and_frank_limits():
    f = {"or": [{"leaf": "a"}, {"leaf": "b"}]}; pr = {"a": 0.3, "b": 0.6}
    assert abs(bounds(f, pr, Agg("godel"))[0] - 0.6) < 1e-12
    assert abs(bounds(f, pr, Agg("product"))[0] - (1 - 0.7 * 0.4)) < 1e-12
    assert abs(bounds(f, pr, Agg("frank", 1e-12))[0] - 0.6) < 1e-6
    assert abs(bounds(f, pr, Agg("frank", 1.0))[0] - (1 - 0.7 * 0.4)) < 1e-9
    g = {"and": [{"leaf": "a"}, {"leaf": "b"}]}
    assert abs(bounds(g, pr, Agg("frank", 1e9))[0] - max(0.0, 0.3 + 0.6 - 1)) < 1e-9
def test_monotone_in_evidence_for_unate_formulas():
    f = {"or": [{"leaf": "a"}, {"and": [{"leaf": "b"}, {"not": {"leaf": "c"}}]}]}
    for kind in ("product", "godel", "twolevel"):
        agg = Agg(kind)
        for _ in range(200):
            pr = {v: R.random() for v in "abc"}; pr2 = dict(pr); pr2["a"] = min(1.0, pr["a"] + R.random() * (1 - pr["a"]))
            assert bounds(f, pr2, agg)[0] >= bounds(f, pr, agg)[0] - 1e-12
if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"): fn(); print("ok", n)
