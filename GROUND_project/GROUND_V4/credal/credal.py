"""C1 — Credal supervaluation.

Every propositional variable x of a compiled formula carries a credal interval [l_x, u_x] subset of [0,1] for P(x is true in the image).
Under independence across variables, P(f) is a multilinear polynomial in (p_x); its minimum and maximum over the box prod_x [l_x, u_x]
are attained at vertices (Lemma C1.1). A variable that occurs in f with a single polarity makes P(f) monotone in p_x (Lemma C1.2), so it
can be fixed at its extreme; only mixed-polarity variables with non-degenerate intervals are enumerated (exact; exponential only in
their number m; above a budget the evaluator raises CredalBudgetError and the caller answers ERROR, never UNKNOWN).

Decision: YES if P_min > a, NO if P_max <= b, UNKNOWN otherwise (a >= b). With intervals in {[1,1],[0,0],[0,1]} (banded decisions T/F/U)
and any a < 1, b < 1 the rule equals the V3 supervaluation value (Proposition C1.3). With point intervals it is weighted model counting.

Formulas use the V3 representation: {"leaf": c} | {"missing": m} | {"not": f} | {"and": [...]} | {"or": [...]}. A "missing" (external)
operand m is the variable "?m".
A Fréchet (dependence-robust) variant evaluates the same connectives with Fréchet–Hoeffding bounds (no independence assumption)."""
import itertools, collections

class CredalBudgetError(Exception):
    pass

def var_of(f):
    k = next(iter(f))
    return f["leaf"] if k == "leaf" else "?" + f["missing"]

def literals(f, pol=True, acc=None):
    acc = {} if acc is None else acc; k = next(iter(f))
    if k in ("leaf", "missing"): acc.setdefault(var_of(f), set()).add(pol)
    elif k == "not": literals(f["not"], not pol, acc)
    else: [literals(x, pol, acc) for x in f[k]]
    return acc

def _occ(f, acc):
    k = next(iter(f))
    if k in ("leaf", "missing"): acc[var_of(f)] += 1
    elif k == "not": _occ(f["not"], acc)
    else: [_occ(x, acc) for x in f[k]]
    return acc

def _tree_p(f, p, fix):
    k = next(iter(f))
    if k in ("leaf", "missing"):
        v = var_of(f); return (1.0 if fix[v] else 0.0) if v in fix else p[v]
    if k == "not": return 1.0 - _tree_p(f["not"], p, fix)
    ps = [_tree_p(x, p, fix) for x in f[k]]
    out = 1.0
    if k == "and":
        for x in ps: out *= x
        return out
    for x in ps: out *= (1.0 - x)
    return 1.0 - out

def wmc(f, p, fix=None):
    """exact P(f) under independent variables with probabilities p (Shannon expansion on repeated variables)."""
    fix = dict(fix or {}); rep = sorted(v for v, n in _occ(f, collections.Counter()).items() if n > 1 and v not in fix)
    if not rep: return _tree_p(f, p, fix)
    v = rep[0]; return p[v] * wmc(f, p, {**fix, v: True}) + (1.0 - p[v]) * wmc(f, p, {**fix, v: False})

def credal_bounds(f, intervals, budget=4096):
    """(P_min, P_max) of f over independent p_x in [l_x, u_x]. intervals: var -> (l, u). Missing vars default to (0, 1)."""
    lit = literals(f); vs = sorted(lit)
    iv = {v: tuple(intervals.get(v, (0.0, 1.0))) for v in vs}
    for v, (l, u) in iv.items():
        if not (0.0 <= l <= u <= 1.0): raise ValueError(f"bad interval for {v}: {(l, u)}")
    mixed = [v for v in vs if len(lit[v]) == 2 and iv[v][0] < iv[v][1]]
    if 2 ** len(mixed) > budget: raise CredalBudgetError(f"{len(mixed)} mixed-polarity interval variables exceed budget {budget}")
    def extreme(want_min):
        best = None
        for bits in itertools.product((0, 1), repeat=len(mixed)):
            p = {}
            for v in vs:
                l, u = iv[v]
                if v in mixed: p[v] = (l, u)[bits[mixed.index(v)]]
                else:   # monotone in p_v: non-decreasing if v occurs only positively
                    inc = True in lit[v]
                    p[v] = (l if inc else u) if want_min else (u if inc else l)
            val = wmc(f, p)
            best = val if best is None else (min(best, val) if want_min else max(best, val))
        return best
    return extreme(True), extreme(False)

def decide_credal(f, intervals, a, b, budget=4096):
    """YES / NO / UNKNOWN / ERROR with the credal rule; returns (answer, (P_min, P_max))."""
    assert a >= b, "need a >= b"
    try: lo, hi = credal_bounds(f, intervals, budget)
    except CredalBudgetError: return "ERROR", (None, None)
    if lo > a: return "YES", (lo, hi)
    if hi <= b: return "NO", (lo, hi)
    return "UNKNOWN", (lo, hi)

# ---------------- Fréchet (dependence-robust) bounds ----------------
def frechet_bounds(f, intervals):
    """interval [L, U] for P(f) valid under ANY dependence between variables (Fréchet–Hoeffding), computed compositionally.
    Sound (contains the true probability for every joint distribution with the given marginal intervals), generally not tight."""
    k = next(iter(f))
    if k in ("leaf", "missing"): return tuple(intervals.get(var_of(f), (0.0, 1.0)))
    if k == "not": l, u = frechet_bounds(f["not"], intervals); return 1.0 - u, 1.0 - l
    bs = [frechet_bounds(x, intervals) for x in f[k]]
    if k == "and": return max(0.0, sum(l for l, _ in bs) - (len(bs) - 1)), min(u for _, u in bs)
    return max(l for l, _ in bs), min(1.0, sum(u for _, u in bs))

# ---------------- external names: open-vocabulary expansion with residual openness ----------------
def external_interval(hyponym_intervals, rho):
    """interval for an external name m expanded into hyponyms h_i with intervals [lo_i, hi_i]; rho = residual openness of the concept.
    l_m = 1 - prod(1 - lo_i);  u_m = min(1, 1 - prod(1 - hi_i) + rho). With no hyponyms and rho = 1 this is [0, 1] (V3)."""
    pl = 1.0; ph = 1.0
    for lo, hi in hyponym_intervals: pl *= (1.0 - lo); ph *= (1.0 - hi)
    return 1.0 - pl, min(1.0, 1.0 - ph + rho)

def banded_intervals(dec):
    """V3 banded decisions T/F/U -> degenerate credal intervals [1,1] / [0,0] / [0,1]."""
    from ground_onto.semantics import T, F
    return {v: ((1.0, 1.0) if d == T else (0.0, 0.0) if d == F else (0.0, 1.0)) for v, d in dec.items()}
