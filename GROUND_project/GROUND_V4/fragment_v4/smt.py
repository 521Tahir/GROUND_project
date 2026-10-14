"""C2 — A richer decidable fragment: cardinality, attributes and object-level intersection, decided exactly with two SMT queries.

Scene formulas extend the V3 language with atoms over object concepts O (unions of leaves + external names, as in V3):
    {"has": O}                                  at least one instance of O
    {"count": O, "op": ">=" | "<=", "k": int}   cardinality of O's instances
    {"has_attr": O, "attr": A}                  some instance of O carries attribute A (open-vocabulary phrase)
    {"count_attr": O, "attr": A, "op", "k"}     cardinality of O's instances with attribute A
plus not / and / or and references to other scene concepts. Object concepts may be defined by intersection
{"inter": [O1, O2]} (instances belonging to both; with pairwise-disjoint leaves this is the intersection of the compiled leaf sets).

Evidence is a store of integer intervals: for each leaf c, N_c in [lo, hi] (hi = None: unbounded), and for each (c, A) N_{c,A} in [lo, hi]
with 0 <= N_{c,A} <= N_c. An external name m of O contributes a free count M_O >= 0 (and M_{O,A} <= M_O for attributes); with
residual openness rho_O = 0 the external count is fixed to 0 (closed world for that concept).

Thorough value (credal/supervaluation over integer completions): YES iff (constraints AND NOT f) is UNSAT, NO iff (constraints AND f) is
UNSAT, UNKNOWN iff both are SAT; a solver timeout yields ERROR. Linear integer arithmetic is decidable, so the value is exact (Theorem C2.1).
"""
import z3

class SMTError(Exception):
    pass

def leaves_of_object(tbox, O, V, stack=()):
    """(leaf set, external names) of an object concept; inter() = intersection of leaf sets, externals intersected by name."""
    if O in V: return {O}, set()
    d = tbox.get(O)
    if d is None: return set(), {O}
    if O in stack: raise SMTError("cycle")
    if "inter" in d:
        parts = [leaves_of_object(tbox, x, V, stack + (O,)) for x in d["inter"]]
        L = set.intersection(*[p[0] for p in parts]); E = set.intersection(*[p[1] for p in parts]) if all(p[1] for p in parts) else set()
        return L, E
    L, E = set(), set()
    for r in d.get("rules", []):
        if r["type"] == "union":
            for o in r["of"]:
                l, e = leaves_of_object(tbox, o, V, stack + (O,)); L |= l; E |= e
    rem = {x for r in d.get("rules", []) if r["type"] == "remove" for x in r["of"]}
    add = {x for r in d.get("rules", []) if r["type"] == "add" for x in r["of"]}
    return (L - rem) | add, E

class Encoder:
    def __init__(self, tbox, V, evidence, attr_evidence=None, closed=frozenset()):
        self.tbox, self.V, self.ev, self.aev, self.closed = tbox, set(V), evidence, attr_evidence or {}, set(closed)
        self.N, self.NA, self.M, self.MA, self.cons = {}, {}, {}, {}, []
    def _bound(self, var, iv):
        lo, hi = iv; self.cons.append(var >= lo)
        if hi is not None: self.cons.append(var <= hi)
    def n(self, c):
        if c not in self.N:
            v = z3.Int(f"N[{c}]"); self.N[c] = v; self.cons.append(v >= 0); self._bound(v, self.ev.get(c, (0, None)))
        return self.N[c]
    def na(self, c, A):
        if (c, A) not in self.NA:
            v = z3.Int(f"N[{c},{A}]"); self.NA[(c, A)] = v; self.cons += [v >= 0, v <= self.n(c)]; self._bound(v, self.aev.get((c, A), (0, None)))
        return self.NA[(c, A)]
    def m(self, O):
        if O not in self.M:
            v = z3.Int(f"M[{O}]"); self.M[O] = v; self.cons.append(v >= 0)
            if O in self.closed: self.cons.append(v == 0)
        return self.M[O]
    def ma(self, O, A):
        if (O, A) not in self.MA:
            v = z3.Int(f"M[{O},{A}]"); self.MA[(O, A)] = v; self.cons += [v >= 0, v <= self.m(O)]
        return self.MA[(O, A)]
    def count(self, O, A=None):
        L, E = leaves_of_object(self.tbox, O, self.V)
        terms = [self.n(c) if A is None else self.na(c, A) for c in sorted(L)]
        if E: terms.append(self.m(O) if A is None else self.ma(O, A))
        return z3.Sum(terms) if terms else z3.IntVal(0)
    def enc(self, f, stack=()):
        k = next(iter(f))
        if k == "has": return self.count(f["has"]) >= 1
        if k == "has_attr": return self.count(f["has_attr"], f["attr"]) >= 1
        if k in ("count", "count_attr"):
            c = self.count(f[k], f.get("attr")); return c >= f["k"] if f["op"] == ">=" else c <= f["k"]
        if k == "not": return z3.Not(self.enc(f["not"], stack))
        if k == "and": return z3.And([self.enc(x, stack) for x in f["and"]])
        if k == "or": return z3.Or([self.enc(x, stack) for x in f["or"]])
        if k == "scene":
            S = f["scene"]
            if S in stack: raise SMTError("cycle")
            return self.enc(self.tbox[S]["formula"], stack + (S,))
        raise SMTError(f"unsupported atom {k}")

def thorough_value(tbox, V, formula, evidence, attr_evidence=None, closed=frozenset(), timeout_ms=10000):
    """YES / NO / UNKNOWN / ERROR for a scene formula under integer interval evidence."""
    e = Encoder(tbox, V, evidence, attr_evidence, closed); phi = e.enc(formula)
    for c in evidence: e.n(c)                          # the whole evidence store constrains the completions, not only the atoms
    for (c, A) in (attr_evidence or {}): e.na(c, A)
    def sat(extra):
        s = z3.Solver(); s.set("timeout", timeout_ms); s.add(*e.cons); s.add(extra); r = s.check()
        if r == z3.unknown: raise SMTError("solver timeout")
        return r == z3.sat
    try:
        can_true, can_false = sat(phi), sat(z3.Not(phi))
    except SMTError:
        return "ERROR"
    if can_true and not can_false: return "YES"
    if can_false and not can_true: return "NO"
    if can_true and can_false: return "UNKNOWN"
    return "ERROR"     # inconsistent evidence (no completion at all)

def equivalent_smt(tbox, V, f, g, timeout_ms=20000):
    """exact equivalence of two scene formulas of the fragment under the T-box, over ALL integer completions (no evidence): True iff
    (f AND NOT g) OR (NOT f AND g) is UNSAT. Unknown atoms / cycles / solver timeout -> False (counted as not equivalent)."""
    try:
        e = Encoder(tbox, V, {}); a, b = e.enc(f), e.enc(g)
        s = z3.Solver(); s.set("timeout", timeout_ms); s.add(*e.cons); s.add(z3.Xor(a, b)); r = s.check()
    except (SMTError, KeyError, TypeError, StopIteration, AttributeError):
        return False
    return r == z3.unsat
