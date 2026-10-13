"""Decision certificates for GROUND-ONTO V2 and an INDEPENDENT verifier.

A certificate is an evidence trace with precisely defined verification semantics. It does NOT prove that the image contains an object: it
proves that the answer follows from (i) the stated ontology version and (ii) the stated leaf decisions, which are themselves fallible
visual judgements with recorded provenance (source, score, threshold).

Certificate fields:
  concept, ontology_version (hash of the definition set), answer (YES/NO/UNKNOWN/REJECTED), compile_status,
  YES      : witness = a minimal set W of leaf decisions (leaf, value, score, source, threshold) such that EVERY completion of all other leaves
             makes the formula true; for a flat concept W is one leaf decided T together with a derivation path Q -> ... -> leaf.
  NO       : a set W of leaf decisions such that every completion makes the formula false; for a flat concept W = all leaves of L(Q), all F,
             and the compile status must be "ok" (a partial concept can never be certified NO).
  UNKNOWN  : the undetermined leaves / missing operands whose values could change the answer, and a pair of completions witnessing that
             both T and F are reachable.
  REJECTED : the compiler's reason.
verify(cert, tbox, V, decisions) re-derives membership from the RAW definitions (not from the compiler's output) by a separate recursive
expansion, re-evaluates the formula on the certificate's partial assignment with every other leaf set to U, and checks that the result equals
the certified answer (for UNKNOWN: that both completions in the certificate give T and F respectively). It also checks that every certified
leaf decision matches the decision store and, when a score and threshold are recorded, that the decision follows from them
(T iff score > tau_hi, F iff score <= tau_lo, U otherwise; with a single threshold tau: T iff score > tau, else F).
Independence: the verifier does not use the compiler or its cached formulas; it re-derives the formula from the raw definitions. It does
share the three-valued evaluator (decide.eval3 / eval_formula) with the producer, so an error in that evaluator would not be caught here; the
evaluator is checked separately by the property tests against brute-force completion enumeration.
"""
import hashlib, json, itertools
from .semantics import T, F, U
from .decide import eval_formula, concept_formula, leaf_decision, eval3

def ontology_hash(tbox): return hashlib.sha1(json.dumps(tbox, sort_keys=True).encode()).hexdigest()[:16]

def _leaves(f):
    k = next(iter(f))
    if k == "leaf": return [f["leaf"]]
    if k == "missing": return []
    if k == "not": return _leaves(f["not"])
    return [x for y in f[k] for x in _leaves(y)]

def _value(f, assign): return eval_formula(f, assign)

def make_certificate(compiler, q, dec, scores=None, source="mllm+detector", tau=None, band=None):
    cert = {"concept": q, "ontology_version": ontology_hash(compiler.T), "compile_status": compiler.R[q].status if q in compiler.R else "undefined"}
    f = concept_formula(compiler, q) if q in compiler.R else None
    if f is None:
        cert.update(answer="REJECTED", reason=compiler.R[q].reason if q in compiler.R else "undefined concept"); return cert
    full = eval3(f, dec, "exact"); ans = {T: "YES", F: "NO", U: "UNKNOWN"}[full]; cert["answer"] = ans
    leaves = sorted(set(_leaves(f)))
    thr = list(band) if band is not None else tau
    def rec(c): return {"leaf": c, "value": dec.get(c, U), "score": None if scores is None else scores.get(c), "source": source, "threshold": thr}
    if full in (T, F):
        # greedy minimisation: drop leaf decisions while the Kleene value stays determined
        keep = [c for c in leaves if dec.get(c, U) != U]
        for c in list(keep):
            trial = {x: dec[x] for x in keep if x != c}
            if eval3(f, trial, "exact") == full: keep.remove(c)
        cert["witness"] = [rec(c) for c in keep]
    else:
        g = _missing_as_leaves(f); und = sorted({c for c in _leaves(g) if dec.get(c, U) == U})
        compT = compF = None
        for bits in itertools.islice(itertools.product((T, F), repeat=len(und)), 1 << 16):
            a = dict(dec); a.update(dict(zip(und, bits))); v = eval_formula(g, a)
            if v == T and compT is None: compT = {c: a[c] for c in und}
            if v == F and compF is None: compF = {c: a[c] for c in und}
            if compT and compF: break
        cert.update(undetermined=und, missing_operands=sorted(compiler.R[q].missing), completion_true=compT, completion_false=compF,
                    known=[rec(c) for c in leaves if dec.get(c, U) != U])
    return cert

def _missing_as_leaves(f):
    """missing operands become explicit undetermined variables '?name' (their visual value is unknown, not false)."""
    k = next(iter(f))
    if k == "missing": return {"leaf": "?" + f["missing"]}
    if k == "leaf": return f
    if k == "not": return {"not": _missing_as_leaves(f["not"])}
    return {k: [_missing_as_leaves(x) for x in f[k]]}

# ---------------- independent verifier (does not use compiler.py) ----------------
def _expand(tbox, V, q, stack=()):
    """raw re-derivation of the leaf-level formula from definitions; raises on anything outside the fragment."""
    if q in V: return {"leaf": q}
    if q not in tbox: return {"missing": q}
    if q in stack: raise ValueError("cycle")
    d = tbox[q]
    if "formula" in d:
        def ex(p):
            k = next(iter(p))
            if k == "has":
                if "formula" in tbox.get(p["has"], {}): raise ValueError("has() applied to a scene concept")
                return _expand(tbox, V, p["has"], stack + (q,))
            if k == "scene":
                if p["scene"] in tbox and "formula" not in tbox[p["scene"]]: raise ValueError("scene() applied to an object concept")
                return _expand(tbox, V, p["scene"], stack + (q,))
            if k == "not": return {"not": ex(p["not"])}
            if k in ("and", "or"):
                if not p[k]: raise ValueError("empty connective")
                return {k: [ex(x) for x in p[k]]}
            raise ValueError("unknown formula node")
        return ex(d["formula"])
    rules = d.get("rules", [])
    rem = {x for r in rules if r["type"] == "remove" for x in r["of"]}; add = {x for r in rules if r["type"] == "add" for x in r["of"]}
    if any(r["type"] not in ("union", "add", "remove") for r in rules): raise ValueError("unsupported rule type")
    if not any(r["type"] == "union" for r in rules): raise ValueError("no union axiom")
    if rem & add: raise ValueError("edit both adds and removes a leaf")
    if (rem | add) - set(V): raise ValueError("edit operand outside V")
    for r in rules:
        if r["type"] == "union":
            for o in r["of"]:
                if "formula" in tbox.get(o, {}): raise ValueError("object concept uses a scene concept")
    kids = [_expand(tbox, V, o, stack + (q,)) for r in d["rules"] if r["type"] == "union" for o in r["of"]]
    def prune(f):
        k = next(iter(f))
        if k == "leaf": return None if f["leaf"] in rem else f
        if k == "missing": return f
        if k == "or": xs = [y for y in (prune(x) for x in f["or"]) if y is not None]; return {"or": xs}
        raise ValueError("object concept with non-union structure")
    body = [y for y in (prune(x) for x in kids) if y is not None]
    return {"or": body + [{"leaf": a} for a in sorted(add)]}

def _rec_consistent(r, scores):
    """A recorded leaf decision must follow from its recorded score and threshold (when both are recorded), and the recorded score must
    equal the evidence store's score (when one is given)."""
    s, thr = r.get("score"), r.get("threshold")
    if scores is not None and r["leaf"] in scores:      # with an evidence store, every certified decision must carry its score and threshold
        if s is None or thr is None or abs(scores[r["leaf"]] - s) > 1e-12: return False
    if s is None or thr is None: return True
    if isinstance(thr, (list, tuple)): lo, hi = thr; want = T if s > hi else F if s <= lo else U
    else: want = T if s > thr else F
    return want == r["value"]

def verify(cert, tbox, V, dec, tau=None, scores=None):
    """True iff the certificate is valid for these definitions, this decision store and (optionally) this evidence store."""
    if cert["ontology_version"] != ontology_hash(tbox): return False
    if not all(_rec_consistent(r, scores) for r in cert.get("witness", []) + cert.get("known", [])): return False
    try: f = _expand(tbox, set(V), cert["concept"])
    except ValueError: return cert["answer"] == "REJECTED" and cert.get("compile_status") == "rejected"
    if cert["answer"] == "REJECTED": return False
    def _has_missing(h):
        k = next(iter(h))
        if k == "missing": return True
        if k == "leaf": return False
        if k == "not": return _has_missing(h["not"])
        return any(_has_missing(x) for x in h[k])
    if cert.get("compile_status") != ("partial" if _has_missing(f) else "ok"): return False      # the certified compile status must match the raw definitions
    if cert["answer"] in ("YES", "NO"):
        for w in cert["witness"]:
            if dec.get(w["leaf"], U) != w["value"]: return False
        part = {w["leaf"]: w["value"] for w in cert["witness"]}
        return eval3(f, part, "exact") == (T if cert["answer"] == "YES" else F)
    # UNKNOWN: the stored decisions leave the value undetermined, and the two certified completions give T and F respectively
    g = _missing_as_leaves(f)
    if eval3(f, dec, "exact") != U: return False
    cT, cF = cert.get("completion_true"), cert.get("completion_false")
    if cT is None or cF is None: return False
    for comp, want in ((cT, T), (cF, F)):
        if any(dec.get(c, U) != U for c in comp): return False          # completions may only fill undetermined leaves
        a = dict(dec); a.update(comp)
        if eval_formula(g, a) != want: return False
    return True
