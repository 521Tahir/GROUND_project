"""GROUND-ONTO V3: exact supervaluation by SAT (no enumeration cap).

For a leaf-level formula f (nodes: leaf / missing / not / and / or) and a decision store δ (leaf -> T/F/U; missing operands are always U):
  val(f, δ) = T  iff  f ∧ δ_fixed is satisfiable and ¬f ∧ δ_fixed is NOT satisfiable  (every completion makes f true)
            = F  iff  ¬f ∧ δ_fixed is satisfiable and f ∧ δ_fixed is NOT satisfiable
            = U  iff  both are satisfiable (two completions disagree).
δ_fixed are unit clauses for the determined leaves. Every distinct leaf name and every distinct missing-operand name is ONE propositional
variable, so repeated occurrences are never treated as independent. The formula is encoded with the Tseitin transformation (linear size).
Both satisfiability checks always have at least one model or are UNSAT (the completion space is non-empty), so val is total.

Operational failures are explicit: if the solver exceeds its conflict budget, ExactSolverLimit is raised; it is never mapped to UNKNOWN.
Backend: PySAT (CaDiCaL 1.5.3). The certificate verifier uses an independently written Z3 encoding (verify_z3.py)."""
from pysat.solvers import Cadical153
from .semantics import T, F, U

class ExactSolverLimit(RuntimeError):
    """The SAT solver exceeded its resource budget; the semantic value was NOT computed."""

def _vars_of(f, acc):
    k = next(iter(f))
    if k == "leaf": acc.add(f["leaf"])
    elif k == "missing": acc.add("?" + f["missing"])
    elif k == "not": _vars_of(f["not"], acc)
    elif k in ("and", "or"):
        for x in f[k]: _vars_of(x, acc)
    else: raise ValueError(f"unknown node {k}")
    return acc

def _tseitin(f, var, clauses, fresh):
    """Returns a literal equivalent to f, appending defining clauses."""
    k = next(iter(f))
    if k == "leaf": return var[f["leaf"]]
    if k == "missing": return var["?" + f["missing"]]
    if k == "not": return -_tseitin(f["not"], var, clauses, fresh)
    kids = [_tseitin(x, var, clauses, fresh) for x in f[k]]
    y = fresh();
    if not kids:   # empty AND = true, empty OR = false (the compiler rejects empty connectives; kept total here)
        clauses.append([y] if k == "and" else [-y]); return y
    if k == "and":
        for a in kids: clauses.append([-y, a])
        clauses.append([y] + [-a for a in kids])
    else:
        for a in kids: clauses.append([y, -a])
        clauses.append([-y] + kids)
    return y

def _encode(f, dec):
    names = sorted(_vars_of(f, set())); var = {n: i + 1 for i, n in enumerate(names)}; nxt = [len(names)]
    def fresh(): nxt[0] += 1; return nxt[0]
    clauses = []; root = _tseitin(f, var, clauses, fresh)
    units = []
    for n in names:
        v = U if n.startswith("?") else dec.get(n, U)
        if v == T: units.append([var[n]])
        elif v == F: units.append([-var[n]])
    return names, var, clauses, units, root

def _sat(clauses, assumptions, budget):
    with Cadical153(bootstrap_with=clauses) as s:
        if budget is not None and hasattr(s, "conf_budget"):
            try: s.conf_budget(budget); r = s.solve_limited(assumptions=assumptions)
            except NotImplementedError: r = s.solve(assumptions=assumptions)
        else: r = s.solve(assumptions=assumptions)
        if r is None: raise ExactSolverLimit("conflict budget exceeded")
        return (r, s.get_model() if r else None)

def exact_value(f, dec, budget=1_000_000, want_models=False):
    """Exact supervaluation value of f under δ. Returns T/F/U, or (value, model_true, model_false) with want_models (models restricted to
    the formula's variables, as {name: T/F}; None where no such completion exists)."""
    names, var, clauses, units, root = _encode(f, dec)
    base = clauses + units
    st, mt = _sat(base, [root], budget)
    sf, mf = _sat(base, [-root], budget)
    v = T if st and not sf else F if sf and not st else U
    if not want_models: return v
    dm = lambda m: None if m is None else {n: (T if m[var[n] - 1] > 0 else F) for n in names}
    return v, dm(mt), dm(mf)

def equivalent(f, g, budget=1_000_000):
    """Exact logical equivalence of two leaf-level formulas over shared variable names (missing operands '?name' are free variables):
    True iff (f and not g) or (not f and g) is unsatisfiable. Replaces the V2 harness check, which sampled 50,000 random assignments above 16
    variables and could therefore declare non-equivalent formulas equivalent."""
    names = sorted(_vars_of(f, set()) | _vars_of(g, set())); var = {n: i + 1 for i, n in enumerate(names)}; nxt = [len(names)]
    def fresh(): nxt[0] += 1; return nxt[0]
    cl = []; a = _tseitin(f, var, cl, fresh); b = _tseitin(g, var, cl, fresh)
    s1, _ = _sat(cl, [a, -b], budget); s2, _ = _sat(cl, [-a, b], budget)
    return not s1 and not s2
