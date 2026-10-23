"""Audit of the pre-registered GROUND-ONTO V5 decision family (GROUND_V5/code/ground_v5/{decide,family}.py) against paper_v5/sections/05_guarantees.tex:
Prop. reduce (certain evidence -> exact supervaluation value for every member), value bounds = brute-force min/max over external assignments,
product aggregation = weighted model counting under independence, Gödel = fuzzy min/max (repetition-free formulas), Frank limits, Prop. mono
(monotonicity for unate formulas), three-state decision consistency. Oracles are written here and share no code with ground_v5.
Run: python3 -m pytest /home/tahirahmad/GROUND_project/GROUND_V5_ACL_Revision/tests/test_decision_family_audit.py -q"""
import itertools, math, random, sys, json
import pytest
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V5/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
from ground_v5.decide import Agg, bounds, value, three_state, forced, leaves_of, externals_of, occurrences, frank_and
from ground_v5 import family as FAM
from ground_onto.semantics import T, F, U
from ground_onto.decide import eval3, is_unate, _miss_leaf, literals
from ground_onto.compiler import Compiler
from ground_onto.decide import concept_formula

CFG = json.load(open("/home/tahirahmad/GROUND_project/GROUND_V5/prereg/v5_rule_config.json"))
AGGS = [Agg(k["kind"], k.get("L", 1.0)) for k in CFG["agg_candidates"]] + [Agg("frank", 1e-12), Agg("frank", 1.0), Agg("frank", 1e9)]
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}

# ----------------------------------------------------------------------------- oracles
def names_of(f, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.add(f["leaf"])
    elif k == "missing": acc.add("?" + f["missing"])
    elif k == "not": names_of(f["not"], acc)
    else: [names_of(x, acc) for x in f[k]]
    return acc

def ev(f, a):
    k = next(iter(f))
    if k == "leaf": return bool(a[f["leaf"]])
    if k == "missing": return bool(a["?" + f["missing"]])
    if k == "not": return not ev(f["not"], a)
    return (all if k == "and" else any)(ev(x, a) for x in f[k])

def sup_value(f, dec):
    """brute-force supervaluation (externals free)."""
    names = sorted(names_of(f)); und = [n for n in names if n.startswith("?") or dec.get(n, U) == U]; seen = set()
    for bits in itertools.product((True, False), repeat=len(und)):
        a = {n: (dec[n] == T) for n in names if n not in und}; a.update(zip(und, bits)); seen.add(ev(f, a))
        if len(seen) == 2: return U
    return T if seen == {True} else F

def wmc(f, pr):
    """exact P(f) for independent variables with marginals pr (externals must be in pr) by enumeration."""
    names = sorted(names_of(f)); tot = 0.0
    for bits in itertools.product((1, 0), repeat=len(names)):
        a = dict(zip(names, bits)); w = 1.0
        for n in names: w *= pr[n] if a[n] else 1.0 - pr[n]
        if ev(f, a): tot += w
    return tot

def fuzzy_minmax(f, pr):
    k = next(iter(f))
    if k == "leaf": return pr[f["leaf"]]
    if k == "missing": return pr["?" + f["missing"]]
    if k == "not": return 1.0 - fuzzy_minmax(f["not"], pr)
    vals = [fuzzy_minmax(x, pr) for x in f[k]]; return min(vals) if k == "and" else max(vals)

def rand_formula(rng, vs, depth=3, p_leaf=0.3):
    if depth == 0 or rng.random() < p_leaf:
        v = rng.choice(vs); return {"missing": v[1:]} if v.startswith("?") else {"leaf": v}
    k = rng.choice(["and", "or", "not"])
    if k == "not": return {"not": rand_formula(rng, vs, depth - 1, p_leaf)}
    return {k: [rand_formula(rng, vs, depth - 1, p_leaf) for _ in range(rng.randint(2, 3))]}

def nonunate(rng, vs, **kw):
    while True:
        f = {"and": [rand_formula(rng, vs, **kw) for _ in range(rng.randint(2, 3))]}
        if not is_unate(_miss_leaf(f)) and externals_of(f): return f

def unate_formula(rng, vs, depth=3):
    """random unate formula: positive formula with a random fixed polarity per variable."""
    pol = {v: rng.random() < 0.5 for v in vs}
    def pos(d):
        if d == 0 or rng.random() < 0.3:
            v = rng.choice(vs); atom = {"missing": v[1:]} if v.startswith("?") else {"leaf": v}
            return {"not": atom} if pol[v] else atom
        k = rng.choice(["and", "or"]); return {k: [pos(d - 1) for _ in range(rng.randint(2, 3))]}
    f = pos(depth); assert is_unate(_miss_leaf(f)); return f, pol

# ----------------------------------------------------------------------------- (i) Prop. reduce: certain evidence -> exact supervaluation
@pytest.mark.parametrize("agg", AGGS, ids=lambda a: f"{a.kind}:{a.L:g}")
def test_prop_reduce_every_member_returns_supervaluation_under_certain_evidence(agg):
    rng = random.Random(5); n_free_ext = 0
    for _ in range(400):
        vs = ["a", "b", "c", "d", "?m", "?n"][:rng.randint(2, 6)]
        f = rand_formula(rng, vs, depth=rng.randint(2, 4)) if rng.random() < 0.5 else nonunate(rng, vs if any(v.startswith("?") for v in vs) else vs + ["?m"])
        dec = {v: rng.choice([T, F]) for v in leaves_of(f)}; pr = {v: (1.0 if dec[v] == T else 0.0) for v in dec}
        lo, hi = bounds(f, pr, agg); want = eval3(f, dec, "exact"); assert want == sup_value(f, dec)
        n_free_ext += bool(externals_of(f))
        if want == T: assert abs(lo - 1.0) < 1e-12 and abs(hi - 1.0) < 1e-12
        elif want == F: assert abs(lo) < 1e-12 and abs(hi) < 1e-12
        else: assert abs(lo) < 1e-12 and abs(hi - 1.0) < 1e-12
        for a, b in ((0.5, 0.5), (0.95, 0.02), (0.1, 0.1), (1e-9, 1e-9)):                      # 0 < b <= a < 1 (see the residue test for a = b = 0)
            assert three_state(lo, hi, a, b) == A3[want], (agg.describe(), f, dec, lo, hi)
        for t in (0.05, 0.3, 0.7, 0.95):                                                       # forced: U resolved by sign of (lo+hi)/2 - t
            assert forced(lo, hi, t) == ((want == T) if want != U else (0.5 > t))
        # t = 0.5 is a tie for an UNKNOWN value ((lo+hi)/2 = 0.5): exact members answer NO (strict >), the Frank member can answer YES by a 2e-16 residue
        if want == U and agg.kind != "frank": assert forced(lo, hi, 0.5) is False
    assert n_free_ext > 50

def test_prop_reduce_floating_point_residue_of_the_frank_member_at_the_boundary():
    """Documented numerical caveat: Prop. reduce states lower/upper in {0,1} exactly; the Frank member returns values within ~5e-16 of 0/1
    (log1p/log rounding), so the proposition's 'any 0 <= b <= a' fails only at the measure-zero corner a = 0 or b = 0 (the configured grids start
    at a >= 0.1, b >= 0.02). Product, Gödel and two-level are exact."""
    rng = random.Random(55); worst = {}
    for agg in AGGS:
        w = 0.0
        for _ in range(200):
            f = rand_formula(rng, ["a", "b", "c", "?m"], depth=rng.randint(2, 4)); dec = {v: rng.choice([T, F]) for v in leaves_of(f)}
            lo, hi = bounds(f, {v: (1.0 if dec[v] == T else 0.0) for v in dec}, agg)
            w = max(w, min(abs(lo), abs(lo - 1.0)), min(abs(hi), abs(hi - 1.0)))
        worst[f"{agg.kind}:{agg.L:g}"] = w
    assert all(v == 0.0 for k, v in worst.items() if not k.startswith("frank"))
    assert all(v < 1e-12 for v in worst.values())
    print("\nProp. reduce boundary residue per member:", {k: f"{v:.1e}" for k, v in worst.items()})
    f = {"and": [{"leaf": "a"}, {"leaf": "b"}]}
    lo, hi = bounds(f, {"a": 0.0, "b": 0.0}, Agg("frank", 3.0))
    if lo > 0: assert three_state(lo, hi, 0.0, 0.0) == "YES"                                    # the corner case: a = 0 turns 4e-16 into YES

def test_prop_reduce_crisp_band_and_hybrid_members_on_certain_evidence():
    """crisp(tau), band(lo,hi) and the hybrids as composed in family.py (band-determinate kept, else aggregation) on p in {0,1}."""
    rng = random.Random(6); V = ["a", "b", "c", "d"]
    tbox = {"P": {"rules": [{"type": "union", "of": ["a", "ext"]}]}, "Q": {"rules": [{"type": "union", "of": ["b", "c"]}]},
            "S1": {"formula": {"and": [{"or": [{"has": "P"}, {"not": {"has": "Q"}}]}, {"or": [{"has": "Q"}, {"not": {"has": "a"}}]}, {"or": [{"has": "d"}, {"has": "P"}]}]}},
            "S2": {"formula": {"or": [{"and": [{"has": "a"}, {"not": {"has": "a"}}]}, {"and": [{"has": "P"}, {"not": {"has": "b"}}]}]}},
            "S3": {"formula": {"not": {"not": {"and": [{"has": "P"}, {"not": {"has": "P"}}]}}}}}
    C = Compiler(tbox, V); forms = {q: concept_formula(C, q) for q in C.R}
    imgs = list(range(60)); P = {i: {c: float(rng.random() < 0.5) for c in V} for i in imgs}
    fam = FAM.Family(CFG, lambda i, c: P[i][c], forms, V); qs = [{"category": q, "image_id": i} for i in imgs for q in forms]
    want = [A3[eval3(forms[q["category"]], {c: (T if P[q["image_id"]][c] == 1.0 else F) for c in V}, "exact")] for q in qs]
    for tau in (0.2, 0.5, 0.8): assert fam.band_answers(qs, tau, tau) == want                   # crisp
    for lo, hi in ((0.1, 0.9), (0.3, 0.6), (0.0, 0.99)): assert fam.band_answers(qs, lo, hi) == want   # band
    for agg in AGGS:
        B = fam.agg_bounds(qs, agg)
        for a, b in ((0.5, 0.5), (0.9, 0.1)):
            pure = [three_state(x[0], x[1], a, b) for x in B]; assert pure == want
            hybrid = [v if v != "UNKNOWN" else three_state(x[0], x[1], a, b) for v, x in zip(fam.band_answers(qs, 0.3, 0.6), B)]   # family.py hybrid lambda body
            assert hybrid == want
    assert len(set(want)) == 3

# ----------------------------------------------------------------------------- (ii) bounds = min / max over external assignments
@pytest.mark.parametrize("agg", AGGS, ids=lambda a: f"{a.kind}:{a.L:g}")
def test_bounds_equal_bruteforce_min_max_over_external_assignments(agg):
    rng = random.Random(7)
    for _ in range(200):
        vs = ["a", "b", "c", "?m", "?n", "?o"]; f = rand_formula(rng, vs, depth=rng.randint(2, 4))
        pr = {v: rng.random() for v in leaves_of(f)}; ext = externals_of(f)
        lo, hi = bounds(f, pr, agg)
        vals = [value(f, pr, {e: bool(b) for e, b in zip(ext, bits)}, agg) for bits in itertools.product((1, 0), repeat=len(ext))]
        assert abs(lo - min(vals)) < 1e-12 and abs(hi - max(vals)) < 1e-12 and 0.0 - 1e-12 <= lo <= hi <= 1.0 + 1e-12

# ----------------------------------------------------------------------------- (iii) product + Shannon expansion = exact WMC
def test_product_with_shannon_expansion_equals_weighted_model_counting():
    rng = random.Random(8); agg = Agg("product"); n_rep = 0
    for _ in range(400):
        vs = ["a", "b", "c", "d", "?m"][:rng.randint(2, 5)]; f = rand_formula(rng, vs, depth=rng.randint(2, 5))
        pr = {v: rng.random() for v in leaves_of(f)}; ext = externals_of(f); n_rep += any(n > 1 for v, n in occurrences(f).items() if not v.startswith("?"))
        lo, hi = bounds(f, pr, agg)
        ref = [wmc(f, {**pr, **{e: float(b) for e, b in zip(ext, bits)}}) for bits in itertools.product((1, 0), repeat=len(ext))]
        assert abs(lo - min(ref)) < 1e-9 and abs(hi - max(ref)) < 1e-9, (f, pr)
        if not ext: assert abs(value(f, pr, {}, agg) - wmc(f, pr)) < 1e-9
    assert n_rep > 150
    # externals at 1/2 (acquisition prior) also equals WMC with p(ext) = 1/2
    for _ in range(100):
        f = rand_formula(rng, ["a", "b", "?m", "?n"], depth=4); pr = {v: rng.random() for v in leaves_of(f)}; pr.update({e: 0.5 for e in externals_of(f)})
        assert abs(value(f, pr, {}, agg) - wmc(f, pr)) < 1e-9

def test_product_without_shannon_expansion_would_be_wrong_on_repeated_variables():
    """the Shannon expansion is load-bearing: the plain product tree over a formula with a repeated variable is not P(f)."""
    f = {"and": [{"leaf": "a"}, {"not": {"leaf": "a"}}]}; pr = {"a": 0.5}
    assert abs(value(f, pr, {}, Agg("product"))) < 1e-12 and abs(wmc(f, pr)) < 1e-12
    from ground_v5.decide import _tree
    assert abs(_tree(f, pr, {}, Agg("product")) - 0.25) < 1e-12                               # naive product: 0.5 * 0.5

# ----------------------------------------------------------------------------- (iv) Gödel = fuzzy min/max (repetition-free), and the repeated-variable caveat
def test_godel_equals_fuzzy_min_max_on_repetition_free_formulas():
    rng = random.Random(9); agg = Agg("godel"); n = 0
    for _ in range(400):
        vs = ["a", "b", "c", "d", "e", "?m"]; f = rand_formula(rng, vs, depth=rng.randint(2, 4))
        if any(c > 1 for c in occurrences(f).values()): continue
        n += 1; pr = {v: rng.random() for v in leaves_of(f)}; ext = externals_of(f)
        vals = [fuzzy_minmax(f, {**pr, **{e: float(b) for e, b in zip(ext, bits)}}) for bits in itertools.product((1, 0), repeat=len(ext))]
        lo, hi = bounds(f, pr, agg); assert abs(lo - min(vals)) < 1e-12 and abs(hi - max(vals)) < 1e-12
    assert n > 100
    # Prop. special (ii): flat concept -> lower value = max p_c
    f = {"or": [{"leaf": "a"}, {"leaf": "b"}, {"leaf": "c"}, {"missing": "m"}]}; pr = {"a": 0.2, "b": 0.7, "c": 0.4}
    assert abs(bounds(f, pr, agg)[0] - 0.7) < 1e-12 and abs(bounds(f, pr, agg)[1] - 1.0) < 1e-12

def test_godel_with_repeated_variables_is_shannon_mixture_not_min_max():
    """Documented gap: paper_v5 04_method applies Shannon expansion to every aggregation, so the 'godel' member is NOT the V1 fuzzy min/max
    rule on formulas with repeated variables (V3 Prop. v1 relates V1 to banded Kleene for pure min/max). Counts disagreements on random formulas."""
    rng = random.Random(10); agg = Agg("godel"); dis = n = 0
    for _ in range(500):
        f = rand_formula(rng, ["a", "b", "c"], depth=rng.randint(2, 4)); pr = {v: rng.random() for v in leaves_of(f)}
        if not any(c > 1 for c in occurrences(f).values()): continue
        n += 1; dis += abs(value(f, pr, {}, agg) - fuzzy_minmax(f, pr)) > 1e-9
    f = {"and": [{"leaf": "a"}, {"not": {"leaf": "a"}}]}; pr = {"a": 0.5}
    assert abs(fuzzy_minmax(f, pr) - 0.5) < 1e-12 and abs(value(f, pr, {}, agg)) < 1e-12        # min/max gives 0.5, Shannon-Gödel gives 0 (contradiction)
    assert dis > 0
    print(f"\nGödel member vs pure fuzzy min/max on repeated-variable formulas: {dis}/{n} differ")

# ----------------------------------------------------------------------------- (v) Frank family limits
def test_frank_tends_to_godel_as_L_to_0_and_equals_product_at_L_1():
    rng = random.Random(11)
    for _ in range(100):
        a, b = rng.random(), rng.random()
        assert abs(frank_and(a, b, 1.0) - a * b) < 1e-12 and abs(frank_and(a, b, 1.0 + 5e-10) - a * b) < 1e-7
        assert abs(frank_and(a, b, 1e-12) - min(a, b)) < 1e-12                                 # the code's explicit L <= 1e-9 branch
        # the analytic limit L -> 0 is approached only logarithmically: measured max |T_L - min| = 0.13 (L=0.01), 0.05 (1e-6), 0.038 (1e-8)
        devs = [abs(frank_and(a, b, L) - min(a, b)) for L in (1e-2, 1e-4, 1e-6, 1e-8)]
        assert all(x >= y - 1e-12 for x, y in zip(devs, devs[1:])) and devs[-1] < 0.05
        assert abs(frank_and(a, b, 1e9) - max(0.0, a + b - 1.0)) < 1e-12                        # Lukasiewicz branch (L > 1e6)
        assert abs(frank_and(a, b, 1e5) - max(0.0, a + b - 1.0)) < 0.07                         # measured max 0.06 at L=1e5
        for L in (0.01, 0.1, 3.0, 10.0, 100.0):                                                 # t-norm axioms on the configured grid
            assert abs(frank_and(a, 1.0, L) - a) < 1e-9 and abs(frank_and(a, 0.0, L)) < 1e-12 and abs(frank_and(a, b, L) - frank_and(b, a, L)) < 1e-12
            assert max(0.0, a + b - 1.0) - 1e-9 <= frank_and(a, b, L) <= min(a, b) + 1e-9
    # on formulas: Frank(L) interpolates between the Gödel and the product member
    for _ in range(100):
        f = rand_formula(rng, ["a", "b", "c", "?m"], depth=3); pr = {v: rng.random() for v in leaves_of(f)}
        g, p = bounds(f, pr, Agg("godel")), bounds(f, pr, Agg("product"))
        f0, f1 = bounds(f, pr, Agg("frank", 1e-8)), bounds(f, pr, Agg("frank", 1.0))
        assert abs(f0[0] - g[0]) < 0.1 and abs(f0[1] - g[1]) < 0.1 and abs(f1[0] - p[0]) < 1e-12 and abs(f1[1] - p[1]) < 1e-12
    # discontinuities at the code's branch points (documented): L <= 1e-9 snaps to min, L > 1e6 snaps to Lukasiewicz
    jump0 = max(abs(frank_and(a, b, 1e-9 + 1e-15) - frank_and(a, b, 1e-9)) for a, b in ((rng.random(), rng.random()) for _ in range(5000)))
    jump1 = max(abs(frank_and(a, b, 1e6 + 1.0) - frank_and(a, b, 1e6)) for a, b in ((rng.random(), rng.random()) for _ in range(5000)))
    assert 0.02 < jump0 < 0.05 and 0.03 < jump1 < 0.07
    print(f"\nFrank branch discontinuities: at L=1e-9 up to {jump0:.3f}, at L=1e6 up to {jump1:.3f} (outside the configured L grid 0.01..100)")
    # monotone in L: Frank t-norms decrease pointwise as L increases (min at L->0, Lukasiewicz at L->inf)
    for _ in range(100):
        a, b = rng.random(), rng.random(); vals = [frank_and(a, b, L) for L in (1e-6, 0.01, 0.1, 1.0, 3.0, 10.0, 100.0, 1e5)]
        assert all(x >= y - 1e-9 for x, y in zip(vals, vals[1:]))

# ----------------------------------------------------------------------------- (vi) Prop. mono: monotonicity in each leaf probability for unate formulas
@pytest.mark.parametrize("agg", AGGS, ids=lambda a: f"{a.kind}:{a.L:g}")
def test_monotonicity_in_leaf_probability_for_unate_formulas(agg):
    rng = random.Random(12); n_rep = 0
    for _ in range(150):
        f, pol = unate_formula(rng, ["a", "b", "c", "d", "?m"], depth=rng.randint(2, 4))
        L = leaves_of(f)
        if not L: continue
        n_rep += any(n > 1 for v, n in occurrences(f).items() if not v.startswith("?"))
        pr = {v: rng.random() for v in L}
        for c in L:
            lo0, hi0 = bounds(f, pr, agg); pr2 = dict(pr); pr2[c] = min(1.0, pr[c] + rng.random() * (1.0 - pr[c])); lo1, hi1 = bounds(f, pr2, agg)
            if pol[c]:   # variable occurs negated: non-increasing
                assert lo1 <= lo0 + 1e-9 and hi1 <= hi0 + 1e-9, (agg.describe(), f, c, pr, pr2)
            else:        # positive: non-decreasing
                assert lo1 >= lo0 - 1e-9 and hi1 >= hi0 - 1e-9, (agg.describe(), f, c, pr, pr2)
    assert n_rep > 20

def test_monotonicity_fails_on_non_unate_formulas_as_expected():
    """sanity: the proposition is restricted to unate variables; a non-unate variable can move the value either way."""
    f = {"or": [{"and": [{"leaf": "a"}, {"leaf": "b"}]}, {"and": [{"not": {"leaf": "a"}}, {"leaf": "c"}]}]}
    pr = {"a": 0.2, "b": 0.9, "c": 0.1}; agg = Agg("product")
    v0 = value(f, pr, {}, agg); v1 = value(f, {**pr, "a": 0.9}, {}, agg); assert v1 > v0
    pr = {"a": 0.2, "b": 0.1, "c": 0.9}; v0 = value(f, pr, {}, agg); v1 = value(f, {**pr, "a": 0.9}, {}, agg); assert v1 < v0

# ----------------------------------------------------------------------------- (vii) three-state decision consistency
def test_three_state_never_yes_when_upper_le_b_nor_no_when_lower_gt_a():
    rng = random.Random(13)
    for _ in range(20000):
        lo = rng.random(); hi = lo + rng.random() * (1 - lo); a = rng.choice(CFG["a_grid"]); b = rng.choice(CFG["b_grid"])
        if b > a: continue                                                                      # the selection grid skips b > a (family.py best_ab)
        ans = three_state(lo, hi, a, b)
        if hi <= b: assert ans != "YES"
        if lo > a: assert ans != "NO"
        assert ans == ("YES" if lo > a else "NO" if hi <= b else "UNKNOWN")
        assert forced(lo, hi, a) == ((lo + hi) / 2 > a)
    # the function itself does not enforce a >= b: with b > a both conditions can hold and YES is returned (caller's grid prevents it)
    assert three_state(0.5, 0.6, 0.4, 0.7) == "YES"

def test_partial_concepts_never_no_under_any_member():
    rng = random.Random(14); V = ["a", "b", "c"]
    C = Compiler({"P": {"rules": [{"type": "union", "of": ["a", "b", "ext"]}]}}, V); f = concept_formula(C, "P")
    for agg in AGGS:
        for _ in range(50):
            pr = {v: rng.random() for v in leaves_of(f)}; lo, hi = bounds(f, pr, agg)
            assert abs(hi - 1.0) < 1e-12
            for a in CFG["a_grid"]:
                for b in CFG["b_grid"]:
                    if b <= a: assert three_state(lo, hi, a, b) != "NO"

def test_family_band_answers_for_uncompiled_category_differ_from_aggregation_members():
    """discrepancy (low): Family.band_answers returns 'NO' for a category whose formula is None (rejected/unparsed), while aggregation
    members return UNKNOWN (three-state) / False (forced). Three-state hybrids therefore inherit 'NO' there. Not exercised by the
    confirmatory benchmarks (no category compiles to None: checked in the audit report), but reachable in LLM-compiled post-hoc rows."""
    fam = FAM.Family(CFG, lambda i, c: 0.5, {"Q": None}, ["a"]); qs = [{"category": "Q", "image_id": 0}]
    assert fam.band_answers(qs, 0.3, 0.6) == ["NO"]
    assert fam.agg_bounds(qs, Agg("product")) == [None]
    assert [("UNKNOWN" if x is None else three_state(x[0], x[1], 0.5, 0.5)) for x in fam.agg_bounds(qs, Agg("product"))] == ["UNKNOWN"]
