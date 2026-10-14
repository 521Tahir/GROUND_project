"""Property tests for C2 (counting / attribute / intersection fragment) against brute-force enumeration over small integer completions."""
import itertools, random, sys
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
from fragment_v4.smt import thorough_value, leaves_of_object

V = ["chair", "couch", "bench", "table", "car", "truck"]
TBOX = {"Seating": {"rules": [{"type": "union", "of": ["chair", "couch", "bench"]}]},
        "Vehicle": {"rules": [{"type": "union", "of": ["car", "truck", "other vehicles"]}]},
        "SoftSeat": {"rules": [{"type": "union", "of": ["couch"]}]},
        "SeatInter": {"inter": ["Seating", "SoftSeat"]}}

def brute(formula, ev, aev, closed, cap=4):
    """enumerate integer completions with every unbounded count capped at `cap` (adequate: atoms use k <= 2, cap > k + 1)."""
    leaves = sorted({c for c in V}); attrs = sorted({A for (_, A) in aev} | {"red"})
    ranges = {}
    for c in leaves:
        lo, hi = ev.get(c, (0, None)); ranges[c] = range(lo, (hi if hi is not None else cap) + 1)
    extO = {"Vehicle"}
    vals = set()
    for nv in itertools.product(*[ranges[c] for c in leaves]):
        N = dict(zip(leaves, nv))
        for mv in (range(0, 1) if "Vehicle" in closed else range(0, cap + 1)):
            # attribute counts: enumerate within [lo, min(hi, N)]
            keys = [(c, A) for c in leaves for A in attrs]
            rng_attr = []
            for (c, A) in keys:
                lo, hi = aev.get((c, A), (0, None)); top = N[c] if hi is None else min(hi, N[c])
                rng_attr.append(range(lo, top + 1) if lo <= top else range(0))
            ext_attr = range(0, mv + 1)
            for av in itertools.product(*rng_attr):
                NA = dict(zip(keys, av))
                for ma in ext_attr:
                    def count(O, A=None):
                        L, E = leaves_of_object(TBOX, O, set(V))
                        t = sum(N[c] if A is None else NA[(c, A)] for c in L)
                        if E: t += mv if A is None else ma
                        return t
                    def ev_(f):
                        k = next(iter(f))
                        if k == "has": return count(f["has"]) >= 1
                        if k == "has_attr": return count(f["has_attr"], f["attr"]) >= 1
                        if k in ("count", "count_attr"):
                            c = count(f[k], f.get("attr")); return c >= f["k"] if f["op"] == ">=" else c <= f["k"]
                        if k == "not": return not ev_(f["not"])
                        if k == "and": return all(ev_(x) for x in f["and"])
                        return any(ev_(x) for x in f["or"])
                    vals.add(ev_(formula))
                    if len(vals) == 2: return "UNKNOWN"
    return "YES" if vals == {True} else "NO" if vals == {False} else "ERROR"

def rand_atom(rng):
    O = rng.choice(["Seating", "Vehicle", "SoftSeat", "SeatInter", "table"])
    r = rng.random()
    if r < 0.3: return {"has": O}
    if r < 0.6: return {"count": O, "op": rng.choice([">=", "<="]), "k": rng.randint(0, 2)}
    if r < 0.8: return {"has_attr": O, "attr": "red"}
    return {"count_attr": O, "attr": "red", "op": rng.choice([">=", "<="]), "k": rng.randint(0, 2)}

def rand_formula(rng, depth):
    if depth == 0 or rng.random() < 0.35: return rand_atom(rng)
    r = rng.random()
    if r < 0.2: return {"not": rand_formula(rng, depth - 1)}
    return {("and" if r < 0.6 else "or"): [rand_formula(rng, depth - 1) for _ in range(2)]}

def test_thorough_value_matches_bruteforce():
    rng = random.Random(7)
    for _ in range(150):
        f = rand_formula(rng, 2); ev = {}
        for c in V:
            lo = rng.randint(0, 2); ev[c] = (lo, rng.choice([lo, lo + 1, None]))
        aev = {}
        for c in V:
            if rng.random() < 0.5: lo = rng.randint(0, 1); aev[(c, "red")] = (lo, rng.choice([lo, lo + 1, None]))
        closed = {"Vehicle"} if rng.random() < 0.5 else set()
        got = thorough_value(TBOX, V, f, ev, aev, closed)
        ref = brute(f, ev, aev, closed)
        if ref == "ERROR": assert got == "ERROR"
        else: assert got == ref, (f, ev, aev, closed, got, ref)

def test_exact_counts_are_determinate():
    ev = {c: (n, n) for c, n in zip(V, [2, 0, 1, 1, 0, 0])}
    assert thorough_value(TBOX, V, {"count": "Seating", "op": ">=", "k": 3}, ev, closed={"Vehicle"}) == "YES"
    assert thorough_value(TBOX, V, {"count": "Seating", "op": "<=", "k": 2}, ev, closed={"Vehicle"}) == "NO"
    # open Vehicle with no visible vehicles: count(Vehicle) <= 0 is UNKNOWN (unlisted vehicles may be present); closed: YES
    assert thorough_value(TBOX, V, {"count": "Vehicle", "op": "<=", "k": 0}, ev) == "UNKNOWN"
    assert thorough_value(TBOX, V, {"count": "Vehicle", "op": "<=", "k": 0}, ev, closed={"Vehicle"}) == "YES"

def test_intersection_concept():
    assert leaves_of_object(TBOX, "SeatInter", set(V)) == ({"couch"}, set())

def test_inconsistent_evidence_is_error_not_unknown():
    ev = {"chair": (2, 1)}
    assert thorough_value(TBOX, V, {"has": "Seating"}, ev) == "ERROR"


def test_equivalent_smt():
    from fragment_v4.smt import equivalent_smt
    V = ["cup", "bowl", "dog"]
    tb = {"dish": {"rules": [{"type": "union", "of": ["cup", "bowl"]}]}, "odish": {"rules": [{"type": "union", "of": ["cup", "bowl", "other dish"]}]}}
    assert equivalent_smt(tb, V, {"count": "dish", "op": ">=", "k": 2}, {"not": {"count": "dish", "op": "<=", "k": 1}})
    assert not equivalent_smt(tb, V, {"count": "dish", "op": ">=", "k": 2}, {"count": "dish", "op": ">=", "k": 1})
    assert equivalent_smt(tb, V, {"has": "dish"}, {"or": [{"has": "cup"}, {"has": "bowl"}]})
    assert not equivalent_smt(tb, V, {"has": "odish"}, {"or": [{"has": "cup"}, {"has": "bowl"}]})      # external count matters
    assert equivalent_smt(tb, V, {"has_attr": "dish", "attr": "red"}, {"count_attr": "dish", "attr": "red", "op": ">=", "k": 1})
    assert not equivalent_smt(tb, V, {"has_attr": "dish", "attr": "red"}, {"has": "dish"})
    assert not equivalent_smt(tb, V, {"bogus": 1}, {"has": "dish"})
