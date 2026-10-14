"""GROUND-ONTO V3 decision procedure (V2 with the exactness cap removed: unresolved non-unate formulas are decided by SAT, exact_sat.py): ONE semantics for flat concepts, Boolean scene concepts and incomplete evidence.

Layer 1 (visual evidence): leaf scores p(c, I) (calibrated probabilities) with provenance, or no evidence.
Layer 2 (leaf decisions):  δ(c, I) = T if p > τ_hi, F if p <= τ_lo, U if τ_lo < p <= τ_hi or no evidence  (τ_lo = τ_hi = τ: no abstention band).
Layer 3 (interpretation):  compiled object concept Q  ->  has(Q) = OR over L(Q) ∪ {missing operands, which are U};
                           compiled scene formula      ->  leaf-level formula (compiler.py).
Layer 4 (evaluation):      strong Kleene evaluation (semantics.py). A rejected concept yields the output REJECTED (no answer).
Output: YES (T), NO (F), UNKNOWN (U), REJECTED, together with a certificate (certificate.py).

For a flat concept with complete evidence and τ_lo = τ_hi = τ this is exactly the V1 rule 1[max_{c∈L(Q)} p(c) > τ] (Prop. 2 in the proofs).
Sequential evaluation visits operands in a given order and stops as soon as the Kleene value is determined (T for OR once a T operand is
seen; F for AND once an F operand is seen); it returns exactly the exhaustive value (Prop. 5), including U.
"""
import itertools
from .semantics import T, F, U, NOT, AND2, OR2

def leaf_decision(p, tau_lo, tau_hi=None):
    if tau_hi is None: tau_hi = tau_lo
    if p is None: return U
    if p > tau_hi: return T
    if p <= tau_lo: return F
    return U

def eval_formula(f, dec, order=None, trace=None, sequential=False):
    """Kleene value of a leaf-level formula. dec: leaf -> T/F/U. If sequential, short-circuits; trace collects visited leaves."""
    k = next(iter(f))
    if k == "leaf":
        v = dec.get(f["leaf"], U)
        if trace is not None: trace.append(f["leaf"])
        return v
    if k == "missing":
        if trace is not None: trace.append("<missing:" + f["missing"] + ">")
        return U
    if k == "not": return NOT(eval_formula(f["not"], dec, order, trace, sequential))
    kids = f[k]
    if order is not None: kids = sorted(kids, key=lambda x: order(x))
    out = T if k == "and" else F; absorb = F if k == "and" else T
    for x in kids:
        v = eval_formula(x, dec, order, trace, sequential)
        out = AND2(out, v) if k == "and" else OR2(out, v)
        if sequential and out == absorb: break
    return out

def literals(f, pol=True, acc=None):
    """set of (leaf, polarity) occurring in f (missing operands count as positive leaves '?name')."""
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.add((f["leaf"], pol))
    elif k == "missing": acc.add(("?" + f["missing"], pol))
    elif k == "not": literals(f["not"], not pol, acc)
    else: [literals(x, pol, acc) for x in f[k]]
    return acc
def is_unate(f):
    L = literals(f); return not any((c, not p) in L for c, p in L)
def _miss_leaf(f):
    k = next(iter(f))
    if k == "missing": return {"leaf": "?" + f["missing"]}
    if k == "leaf": return f
    if k == "not": return {"not": _miss_leaf(f["not"])}
    return {k: [_miss_leaf(x) for x in f[k]]}
MAX_ENUM = 16          # V2's enumeration cap; in V3 it only bounds the brute-force REFERENCE path ("enum"), never the primary semantics
from .exact_sat import exact_value, ExactSolverLimit
def eval3(f, dec, semantics="exact"):
    """Exact (supervaluation) value: T iff every completion of the undetermined leaves (missing operands included) makes f true, F iff every
    completion makes it false, U otherwise.
      'exact'  (V3 primary): strong Kleene first; a determinate Kleene value is exact (L3), and on unate formulas Kleene is exact (P8c);
               every remaining case is decided by SAT (exact_sat.exact_value), for any number of undetermined leaves. A solver resource
               limit raises ExactSolverLimit (an operational failure), it is never returned as U.
      'enum'   reference: brute-force enumeration; raises ValueError above MAX_ENUM undetermined leaves (used only by tests).
      'v2'     the V2 behaviour (enumeration up to MAX_ENUM, then the sound Kleene value) — kept only to measure what changed.
      'kleene' plain strong Kleene."""
    g = _miss_leaf(f); v = eval_formula(g, dec)
    if semantics == "kleene" or v != U or is_unate(g): return v
    if semantics == "exact": return exact_value(g, dec)
    und = sorted({c for c, _ in literals(g) if dec.get(c, U) == U})
    if len(und) > MAX_ENUM:
        if semantics == "v2": return v
        raise ValueError("enumeration reference limited to MAX_ENUM undetermined leaves")
    seen = set()
    for bits in itertools.product((T, F), repeat=len(und)):
        a = dict(dec); a.update(zip(und, bits)); seen.add(eval_formula(g, a))
        if len(seen) == 2: return U
    return seen.pop()

def concept_formula(compiler, q):
    r = compiler.R[q]
    if r.status == "rejected": return None
    if q in compiler.formula: return compiler.formula[q]
    return {"or": [{"leaf": c} for c in sorted(r.leaves)] + [{"missing": m} for m in sorted(r.missing)]}

def decide(compiler, q, dec, sequential=False, order=None, semantics="exact"):
    """Returns (answer, visited) with answer in {"YES","NO","UNKNOWN","REJECTED"}. Sequential evaluation short-circuits the Kleene pass;
    for non-unate formulas whose Kleene value is U the exact check (eval3) is applied afterwards, identically in both modes."""
    if q not in compiler.R: return "REJECTED", []
    f = concept_formula(compiler, q)
    if f is None: return "REJECTED", []
    tr = []; v = eval_formula(f, dec, order, tr, sequential)
    if v == U and semantics != "kleene":
        try: v = eval3(f, dec, semantics)
        except ExactSolverLimit: return "ERROR", tr          # operational failure, reported separately (never UNKNOWN)
    return {T: "YES", F: "NO", U: "UNKNOWN"}[v], tr
