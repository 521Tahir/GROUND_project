"""GROUND-ONTO V5 decision procedure: exact supervaluation over free external names, with the leaf evidence entering as calibrated probabilities
through an aggregation family instead of through a fixed band.

Value bounds. For a compiled leaf-level formula f (V3 representation: {"leaf"}, {"missing"}, {"not"}, {"and"}, {"or"}), leaf probabilities
p_c and FREE external names, the value of f under an aggregation rule A is computed bottom-up (A.AND / A.OR, negation 1-x), with repeated
variables handled by Shannon expansion; the lower and upper values are the minimum and maximum over all assignments of the external names
(exact enumeration; externals are few). Aggregation rules:
  product   independent leaves (weighted model counting; exact P(f) under independence)
  godel     min/max: comonotone leaves (V1's fuzzy rule); robust to positively dependent false positives inside a concept
  frank(L)  Frank t-norm family: L -> 0 Gödel, L = 1 product, L -> inf Lukasiewicz
  twolevel  flat disjunctions of atoms (compiled object concepts) by max, everything else by product
Decision. Three-state: YES if lower > a, NO if upper <= b, else UNKNOWN. Forced: YES iff (lower + upper)/2 > t. (a, b, t) and the aggregation
parameter are operating points selected on DEV only.
Special cases (Proposition V5.1): with p_c in {0, 1} the bounds are the exact supervaluation value for every A, so the rule reduces to the
V3 decision; with product aggregation and (a, b) = (t, t) it is the WMC rule; the V3 band is the case p_c in {0, 1/2, 1} with godel.
UNKNOWN kinds. An UNKNOWN is *definitional* if the exact supervaluation value is U even when every leaf is decided crisply at 1/2 (the
external names alone prevent a determinate answer), and *perceptual* otherwise (the leaf evidence does not decide it).
Certified tier. Per-leaf conformal risk control thresholds (level alpha, Mondrian with pooled fallback; conformal.py) give T/F/U leaf
decisions; a question whose exact supervaluation value under them is determinate carries a V3 certificate whose records hold the per-leaf
thresholds, with the bound |leaves(f)| * alpha on the probability that a certified determinate answer is wrong (Theorem C3.2 of V4).
tier_policy = "certified_first": the certified answer is returned when it exists and the credal rule decides the rest;
tier_policy = "credal_first": the credal rule answers every question and "certified" is a flag set when the certified tier agrees."""
import math, itertools, collections, hashlib, json, sys, os
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
from ground_onto.semantics import T, F, U
from ground_onto.decide import eval3, concept_formula
from ground_onto.certificate import make_certificate, verify as v3_verify
from conformal.conformal import mondrian_thresholds, crc_thresholds, answer_risk_bound

A3 = {T: "YES", F: "NO", U: "UNKNOWN"}

# ---------------- aggregation family ----------------
def frank_and(a, b, L):
    if L <= 1e-9: return min(a, b)
    if abs(L - 1.0) < 1e-9: return a * b
    if L > 1e6: return max(0.0, a + b - 1.0)
    return math.log1p((L ** a - 1.0) * (L ** b - 1.0) / (L - 1.0)) / math.log(L)

class Agg:
    def __init__(self, kind="product", L=1.0):
        self.kind, self.L = kind, L
        if kind not in ("product", "godel", "frank", "twolevel"): raise ValueError(kind)
    def AND(self, ps):
        if self.kind == "godel": return min(ps)
        if self.kind == "frank":
            out = 1.0
            for x in ps: out = frank_and(out, x, self.L)
            return out
        return math.prod(ps)
    def OR(self, ps, flat=False):
        if self.kind == "godel" or (self.kind == "twolevel" and flat): return max(ps)
        return 1.0 - self.AND([1.0 - x for x in ps])
    def describe(self): return {"kind": self.kind, "L": self.L}

def _is_atom(f): return next(iter(f)) in ("leaf", "missing")
def var_of(f): k = next(iter(f)); return f["leaf"] if k == "leaf" else "?" + f["missing"]
def occurrences(f, acc=None):
    acc = collections.Counter() if acc is None else acc; k = next(iter(f))
    if k in ("leaf", "missing"): acc[var_of(f)] += 1
    elif k == "not": occurrences(f["not"], acc)
    else: [occurrences(x, acc) for x in f[k]]
    return acc
def leaves_of(f): return sorted(v for v in occurrences(f) if not v.startswith("?"))
def externals_of(f): return sorted(v for v in occurrences(f) if v.startswith("?"))

def _tree(f, pr, fix, agg):
    k = next(iter(f))
    if k in ("leaf", "missing"):
        v = var_of(f); return (1.0 if fix[v] else 0.0) if v in fix else pr[v]
    if k == "not": return 1.0 - _tree(f["not"], pr, fix, agg)
    ps = [_tree(x, pr, fix, agg) for x in f[k]]
    return agg.AND(ps) if k == "and" else agg.OR(ps, flat=all(_is_atom(x) for x in f[k]) and not f.get("_nonflat"))

def _value_naive(f, pr, fix, agg):
    """reference: Shannon expansion of every variable that occurs more than once in f (exponential in their number; tests only)."""
    rep = sorted(v for v, n in occurrences(f).items() if n > 1 and v not in fix)
    if not rep: return _tree(f, pr, fix, agg)
    v = rep[0]; return pr[v] * _value_naive(f, pr, {**fix, v: True}, agg) + (1.0 - pr[v]) * _value_naive(f, pr, {**fix, v: False}, agg)

def _simplify(f, fix):
    """f with the fixed variables replaced by constants and the t-norm identities applied (T(x,1)=x, T(x,0)=0, S(x,0)=x, S(x,1)=1, which hold
    for product, Goedel, every Frank t-norm and max); returns True/False for a constant formula, else a formula without fixed variables."""
    k = next(iter(f))
    if k in ("leaf", "missing"):
        v = var_of(f); return bool(fix[v]) if v in fix else f
    if k == "not":
        g = _simplify(f["not"], fix); return (not g) if isinstance(g, bool) else {"not": g}
    kids = [_simplify(x, fix) for x in f[k]]; absorb = (k == "or")   # or: a True operand absorbs; and: a False operand absorbs
    if any(x is absorb for x in kids): return absorb
    kids = [x for x in kids if not isinstance(x, bool)]
    if not kids: return not absorb
    g = {k: kids}
    if k == "or" and (f.get("_nonflat") or not all(_is_atom(x) for x in f[k])): g["_nonflat"] = True   # keep the two-level rule's flat/non-flat status of the original disjunction
    return g

def value(f, pr, fix, agg, _rep0=None):
    """aggregated value with every variable that occurs more than once in f expanded by Shannon's rule (exact P(f) under independence for
    product aggregation). Same value as _value_naive: after each fixing the formula is simplified, a repeated variable that no longer occurs
    contributes two identical branches (p*V + (1-p)*V = V) and is skipped, and a repeated variable that still occurs is still expanded, so the
    locked semantics (expansion of every originally repeated variable) is unchanged; the simplification makes the cost polynomial on the
    mixed-polarity templates (T11, T12) instead of 2^(repeated variables)."""
    if _rep0 is None: _rep0 = sorted(v for v, n in occurrences(f).items() if n > 1)
    g = _simplify(f, fix) if fix else f
    if isinstance(g, bool): return 1.0 if g else 0.0
    occ = occurrences(g); rep = [v for v in _rep0 if v in occ and v not in fix]
    if not rep: return _tree(g, pr, {}, agg)
    v = rep[0]; return pr[v] * value(g, pr, {v: True}, agg, _rep0) + (1.0 - pr[v]) * value(g, pr, {v: False}, agg, _rep0)

def bounds(f, pr, agg):
    """(lower, upper) value of f over every assignment of the free external names."""
    ext = externals_of(f)
    vals = [value(f, pr, dict(zip(ext, bits)), agg) for bits in itertools.product((True, False), repeat=len(ext))]
    return min(vals), max(vals)

def three_state(lo, hi, a, b): return "YES" if lo > a else "NO" if hi <= b else "UNKNOWN"
def forced(lo, hi, t): return (lo + hi) / 2.0 > t

# ---------------- the system ----------------
class GroundV5:
    """cfg: {"agg": kind, "L": float, "a": float, "b": float, "t": float, "alpha": float, "tier_policy": str}; thresholds from fit_crc()."""
    def __init__(self, cfg):
        self.cfg = dict(cfg); self.agg = Agg(cfg.get("agg", "product"), cfg.get("L", 1.0)); self.thr = None; self.thr_hash = None
    def fit_crc(self, cal_scores, cal_labels, cal_groups, leaves):
        """per-leaf conformal risk control thresholds at level alpha from calibration leaf instances (DEV only); pooled fallback per side."""
        alpha = self.cfg["alpha"]; M = mondrian_thresholds(cal_scores, cal_labels, cal_groups, alpha); P = crc_thresholds(cal_scores, cal_labels, alpha)
        self.thr = {c: tuple(x if x is not None else y for x, y in zip(M.get(c, (None, None)), P)) for c in leaves}
        self.thr = {c: (lo if lo is not None else -1.0, hi if hi is not None else 2.0) for c, (lo, hi) in self.thr.items()}   # -1/2: side never fires
        self.thr_hash = hashlib.sha256(json.dumps(self.thr, sort_keys=True).encode()).hexdigest()[:16]
        return self.thr
    def crc_decisions(self, scores):
        return {c: (T if s > self.thr[c][1] else F if s <= self.thr[c][0] else U) for c, s in scores.items()}
    def answer(self, compiler, q, scores, mode="three", certify=True):
        """scores: leaf -> calibrated probability for this image (every leaf of the formula). Returns a dict with the answer and its provenance."""
        f = concept_formula(compiler, q)
        if f is None: return {"answer": "REJECTED", "tier": "compiler", "reason": compiler.R[q].reason if q in compiler.R else "undefined"}
        L = leaves_of(f); pr = {c: scores[c] for c in L}; lo, hi = bounds(f, pr, self.agg)
        if mode == "three": cred = three_state(lo, hi, self.cfg["a"], self.cfg["b"])
        else: cred = "YES" if forced(lo, hi, self.cfg["t"]) else "NO"
        out = {"answer": cred, "tier": "credal", "lower": lo, "upper": hi, "formula_leaves": len(L), "externals": len(externals_of(f))}
        # UNKNOWN kind: definitional iff crisp leaf decisions at 1/2 still leave the exact value undetermined
        if cred == "UNKNOWN":
            crisp = {c: (T if pr[c] > 0.5 else F) for c in L}
            out["unknown_kind"] = "definitional" if eval3(f, crisp, "exact") == U else "perceptual"
        if self.thr is not None:
            dec = self.crc_decisions({c: scores[c] for c in L}); v = eval3(f, dec, "exact"); out["crc_value"] = A3[v]
            if v in (T, F):
                cert_ans = A3[v]
                if self.cfg.get("tier_policy", "certified_first") == "certified_first": out["answer"] = cert_ans; out["tier"] = "certified"
                elif cert_ans == cred: out["tier"] = "certified"
                if out["tier"] == "certified":
                    out["risk_bound"] = answer_risk_bound(len(L), self.cfg["alpha"]); out["alpha"] = self.cfg["alpha"]
                    if certify:
                        cert = make_certificate(compiler, q, dec, scores={c: scores[c] for c in L})
                        for r in cert.get("witness", []) + cert.get("known", []): r["threshold"] = list(self.thr[r["leaf"]])
                        cert.update(alpha=self.cfg["alpha"], risk_bound=out["risk_bound"], thresholds_version=self.thr_hash); out["certificate"] = cert
        return out
    def verify(self, cert, tbox, V, scores):
        """independent verification: V3 verifier (raw definitions re-expanded, Z3) with per-leaf thresholds, plus the deployed-threshold check."""
        if cert.get("thresholds_version") != self.thr_hash: return False
        for r in cert.get("witness", []) + cert.get("known", []):
            if list(r.get("threshold") or []) != list(self.thr[r["leaf"]]): return False
        dec = self.crc_decisions(scores)
        return v3_verify(cert, tbox, V, dec, scores=scores)

# ---------------- acquisition: detector-conditioned information gain with proof-guided fallback ----------------
def h2(x): return 0.0 if x <= 0 or x >= 1 else -(x * math.log2(x) + (1 - x) * math.log2(1 - x))
def next_leaf(f, acquired, prior, agg=None, mode="eig"):
    """choose the next unqueried leaf. acquired: leaf -> T/F/U decisions so far; prior: leaf -> P(decision = T | cheap evidence).
    eig: greedy information gain on the product-aggregated value with externals at 1/2 (every order is answer-preserving: Theorem 7 of V3)."""
    agg = agg or Agg("product"); L = leaves_of(f); rest = [c for c in L if c not in acquired]
    if not rest: return None
    fix = {c: (d == T) for c, d in acquired.items() if d != U}; pr = {**{c: prior[c] for c in L}, **{x: 0.5 for x in externals_of(f)}}
    pf = value(f, pr, fix, agg)
    def gain(c): return h2(pf) - (pr[c] * h2(value(f, pr, {**fix, c: True}, agg)) + (1 - pr[c]) * h2(value(f, pr, {**fix, c: False}, agg)))
    return max(rest, key=lambda c: (round(gain(c), 12), pr[c]))
