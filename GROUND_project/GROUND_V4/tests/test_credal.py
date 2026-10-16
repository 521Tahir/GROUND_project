"""Property tests for C1 (credal supervaluation) against independent oracles (full truth-table enumeration; V3 exact evaluator)."""
import itertools, random, sys, os
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
from credal.credal import credal_bounds, decide_credal, wmc, frechet_bounds, external_interval, banded_intervals, CredalBudgetError, var_of
from ground_onto.decide import eval3
from ground_onto.semantics import T, F, U

def rand_formula(rng, names, depth, p_missing=0.0):
    if depth == 0 or rng.random() < 0.25:
        if p_missing and rng.random() < p_missing: return {"missing": rng.choice(["e1", "e2"])}
        return {"leaf": rng.choice(names)}
    r = rng.random()
    if r < 0.2: return {"not": rand_formula(rng, names, depth - 1, p_missing)}
    k = "and" if r < 0.6 else "or"
    return {k: [rand_formula(rng, names, depth - 1, p_missing) for _ in range(rng.randint(2, 3))]}

def vars_of(f, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k in ("leaf", "missing"): acc.add(var_of(f))
    elif k == "not": vars_of(f["not"], acc)
    else: [vars_of(x, acc) for x in f[k]]
    return acc

def truth(f, a):
    k = next(iter(f))
    if k in ("leaf", "missing"): return a[var_of(f)]
    if k == "not": return not truth(f["not"], a)
    vals = [truth(x, a) for x in f[k]]
    return all(vals) if k == "and" else any(vals)

def brute_prob(f, p):
    vs = sorted(vars_of(f)); tot = 0.0
    for bits in itertools.product((False, True), repeat=len(vs)):
        a = dict(zip(vs, bits)); w = 1.0
        for v, b in a.items(): w *= p[v] if b else 1.0 - p[v]
        if truth(f, a): tot += w
    return tot

def brute_bounds(f, iv):
    vs = sorted(vars_of(f)); vals = []
    for bits in itertools.product((0, 1), repeat=len(vs)):
        vals.append(brute_prob(f, {v: iv[v][b] for v, b in zip(vs, bits)}))
    return min(vals), max(vals)

def test_wmc_equals_truth_table():
    rng = random.Random(41); names = [f"c{i}" for i in range(5)]
    for _ in range(400):
        f = rand_formula(rng, names, 3, 0.2); p = {v: rng.random() for v in vars_of(f)}
        assert abs(wmc(f, p) - brute_prob(f, p)) < 1e-9

def test_credal_bounds_equal_vertex_enumeration():
    """Theorem C1 (exactness): bounds equal the extremes over ALL vertices (the multilinear extremes) for unate and non-unate formulas."""
    rng = random.Random(42); names = [f"c{i}" for i in range(5)]
    for _ in range(400):
        f = rand_formula(rng, names, 3, 0.2); iv = {}
        for v in vars_of(f):
            a, b = sorted((rng.random(), rng.random())); iv[v] = rng.choice([(a, b), (a, a), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0)])
        lo, hi = credal_bounds(f, iv); blo, bhi = brute_bounds(f, iv)
        assert abs(lo - blo) < 1e-9 and abs(hi - bhi) < 1e-9

def test_credal_bounds_dominate_interior_points():
    rng = random.Random(43); names = [f"c{i}" for i in range(4)]
    for _ in range(300):
        f = rand_formula(rng, names, 3, 0.2); iv = {v: tuple(sorted((rng.random(), rng.random()))) for v in vars_of(f)}
        lo, hi = credal_bounds(f, iv)
        for _ in range(5):
            pt = {v: rng.uniform(*iv[v]) for v in iv}; x = brute_prob(f, pt)
            assert lo - 1e-9 <= x <= hi + 1e-9

def test_banded_intervals_recover_crisp_supervaluation():
    """Proposition C1.3: with intervals {[1,1],[0,0],[0,1]} the credal rule (any a<1, b<1) equals V3's exact value."""
    rng = random.Random(44); names = [f"c{i}" for i in range(6)]
    for _ in range(600):
        f = rand_formula(rng, names, 4, 0.2); dec = {v: rng.choice([T, F, U]) for v in vars_of(f) if not v.startswith("?")}
        iv = banded_intervals(dec)
        for v in vars_of(f):
            if v.startswith("?"): iv[v] = external_interval([], 1.0)       # rho = 1, no hyponyms -> [0, 1]
        a, b = rng.uniform(0, 0.999), None; b = rng.uniform(0, min(a, 0.999))
        ans, _ = decide_credal(f, iv, a, b)
        v3 = eval3(f, dec, "exact")
        assert ans == {T: "YES", F: "NO", U: "UNKNOWN"}[v3], (f, dec, ans, v3)

def test_point_intervals_are_wmc():
    rng = random.Random(45); names = [f"c{i}" for i in range(5)]
    for _ in range(200):
        f = rand_formula(rng, names, 3, 0.2); p = {v: rng.random() for v in vars_of(f)}
        lo, hi = credal_bounds(f, {v: (x, x) for v, x in p.items()})
        assert abs(lo - hi) < 1e-12 and abs(lo - brute_prob(f, p)) < 1e-9

def test_frechet_bounds_contain_every_joint_distribution():
    """dependence-robust variant: for random JOINT distributions (arbitrary dependence) with marginals inside the intervals,
    P(f) lies within the Fréchet bounds."""
    rng = random.Random(46); names = [f"c{i}" for i in range(3)]
    for _ in range(300):
        f = rand_formula(rng, names, 3); vs = sorted(vars_of(f))
        atoms = list(itertools.product((False, True), repeat=len(vs))); w = [rng.random() ** 3 for _ in atoms]; s = sum(w); w = [x / s for x in w]
        marg = {v: sum(wi for wi, a in zip(w, atoms) if a[i]) for i, v in enumerate(vs)}
        pf = sum(wi for wi, a in zip(w, atoms) if truth(f, dict(zip(vs, a))))
        L, Uu = frechet_bounds(f, {v: (marg[v], marg[v]) for v in vs})
        assert L - 1e-9 <= pf <= Uu + 1e-9

def test_external_interval_properties():
    assert external_interval([], 1.0) == (0.0, 1.0)
    l, u = external_interval([(0.2, 0.3), (0.5, 0.6)], 0.0); assert abs(l - (1 - 0.8 * 0.5)) < 1e-12 and abs(u - (1 - 0.7 * 0.4)) < 1e-12
    prev = None
    for rho in (0.0, 0.1, 0.5, 1.0):
        l2, u2 = external_interval([(0.2, 0.3)], rho); assert l2 == 0.2 * 1.0 or abs(l2 - 0.2) < 1e-12
        assert prev is None or u2 >= prev; prev = u2

def test_open_concept_can_be_no_only_with_small_openness():
    """an open object concept (members + external name) can be NO only if residual openness is small (C1 novelty claim)."""
    f = {"or": [{"leaf": "clock"}, {"leaf": "vase"}, {"missing": "other decor"}]}
    iv = {"clock": (0.0, 0.01), "vase": (0.0, 0.01)}
    iv["?other decor"] = external_interval([(0.0, 0.01)], 1.0); assert decide_credal(f, iv, 0.9, 0.1)[0] == "UNKNOWN"
    iv["?other decor"] = external_interval([(0.0, 0.01)], 0.02); assert decide_credal(f, iv, 0.9, 0.1)[0] == "NO"

def test_budget_error_not_unknown():
    names = [f"c{i}" for i in range(14)]
    f = {"and": [{"or": [{"leaf": n}, {"not": {"leaf": n}}]} for n in names] + [{"or": [{"leaf": n} for n in names]}]}
    iv = {n: (0.2, 0.8) for n in names}
    try: credal_bounds(f, iv, budget=1024); assert False, "expected budget error"
    except CredalBudgetError: pass
    assert decide_credal(f, iv, 0.9, 0.1, budget=1024)[0] == "ERROR"
