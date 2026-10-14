"""Decision certificates for GROUND-ONTO V3 and an independent verifier.

A certificate is an evidence trace with precisely defined verification semantics. It does NOT prove that the image contains an object: it
proves that the answer follows from (i) the stated definitions of the query concept's dependency closure and (ii) the stated leaf decisions,
which are themselves fallible visual judgements with recorded provenance (source, score, deployed band).

Fields: concept, closure_version (hash of the definitions in the concept's dependency closure), answer, compile_status, formula_vars, and
  YES/NO   : witness = a locally minimal set of leaf decisions whose values alone entail (refute) the formula;
  UNKNOWN  : known = EVERY determined leaf decision of the formula (with score and band), and two completions of the undetermined variables
             that make the formula true and false respectively; the certificate is self-contained: entailment and refutation are checked
             against the certified `known` set, and `known` must coincide with the decision store;
  REJECTED : the compiler's reason.
Independence (V3): the verifier re-derives the formula from the RAW definitions (_expand, no compiler), recomputes the closure hash with its
own traversal (_v_closure_names), checks entailment / refutation with Z3 (verify_z3) rather than the producer's SAT code, and checks
completions with a separate two-valued evaluator. It shares no reasoning code with the producer.
"""
import hashlib, json, itertools
from .semantics import T, F, U
from .decide import eval_formula, concept_formula, leaf_decision, eval3
from .exact_sat import exact_value, ExactSolverLimit

def ontology_hash(tbox): return hashlib.sha1(json.dumps(tbox, sort_keys=True).encode()).hexdigest()[:16]

def _closure_names(tbox, q, acc=None):
    """q and every concept its definition depends on, transitively (object operands, has()/scene() references), read from the RAW definitions.
    Undefined names are included (their absence is part of the semantics: they are external operands)."""
    acc = set() if acc is None else acc
    if q in acc: return acc
    acc.add(q); d = tbox.get(q)
    if d is None: return acc
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("has", "scene") and isinstance(v, str): _closure_names(tbox, v, acc)
                else: walk(v)
        elif isinstance(x, list): [walk(y) for y in x]
    if "formula" in d: walk(d["formula"])
    for r in d.get("rules", []):
        for o in r.get("of", []): _closure_names(tbox, o, acc)
    return acc

def closure_hash(tbox, q):
    """V3: a certificate is bound to the definitions its concept actually depends on (the dependency closure), so it stays valid across edits
    that do not touch that closure and becomes stale exactly when one of those definitions changes (or a referenced name becomes (un)defined)."""
    names = sorted(_closure_names(tbox, q))
    return hashlib.sha1(json.dumps({n: tbox.get(n) for n in names}, sort_keys=True).encode()).hexdigest()[:16]

def _leaves(f):
    k = next(iter(f))
    if k == "leaf": return [f["leaf"]]
    if k == "missing": return []
    if k == "not": return _leaves(f["not"])
    return [x for y in f[k] for x in _leaves(y)]

def _value(f, assign): return eval_formula(f, assign)

def _formula_vars(f, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.add(f["leaf"])
    elif k == "missing": acc.add("?" + f["missing"])
    elif k == "not": _formula_vars(f["not"], acc)
    else: [_formula_vars(x, acc) for x in f[k]]
    return acc

def make_certificate(compiler, q, dec, scores=None, source="mllm+detector", tau=None, band=None):
    """V3 producer. YES/NO: greedily minimised witness (locally minimal: no single certified decision can be dropped), checked with the exact
    SAT evaluator. UNKNOWN: two completions taken from SAT models of f and of not-f. A solver resource limit yields answer "ERROR" (no
    certificate claim), never UNKNOWN."""
    cert = {"concept": q, "ontology_version": ontology_hash(compiler.T), "closure_version": closure_hash(compiler.T, q),
            "compile_status": compiler.R[q].status if q in compiler.R else "undefined"}
    f = concept_formula(compiler, q) if q in compiler.R else None
    if f is None:
        cert.update(answer="REJECTED", reason=compiler.R[q].reason if q in compiler.R else "undefined concept"); return cert
    cert["formula_vars"] = sorted(_formula_vars(f))
    try: full = eval3(f, dec, "exact")
    except ExactSolverLimit:
        cert.update(answer="ERROR", reason="exact solver resource limit"); return cert
    ans = {T: "YES", F: "NO", U: "UNKNOWN"}[full]; cert["answer"] = ans
    leaves = sorted(set(_leaves(f)))
    thr = list(band) if band is not None else tau
    def rec(c): return {"leaf": c, "value": dec.get(c, U), "score": None if scores is None else scores.get(c), "source": source, "threshold": thr}
    if full in (T, F):
        keep = [c for c in leaves if dec.get(c, U) != U]
        for c in list(keep):
            trial = {x: dec[x] for x in keep if x != c}
            if eval3(f, trial, "exact") == full: keep.remove(c)
        cert["witness"] = [rec(c) for c in keep]
    else:
        g = _missing_as_leaves(f); und = sorted({c for c in _leaves(g) if dec.get(c, U) == U})
        try: _, mt, mf = exact_value(g, {c: v for c, v in dec.items()}, want_models=True)
        except ExactSolverLimit:
            cert.update(answer="ERROR", reason="exact solver resource limit"); return cert
        compT = {c: mt[c] for c in und} if mt else None; compF = {c: mf[c] for c in und} if mf else None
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

# ---------------- independent verifier (does not use compiler.py or the producer's closure / SAT code) ----------------
def _v_closure_names(tbox, q):
    """verifier's own traversal of the dependency closure (iterative, written separately from _closure_names)."""
    seen, todo = set(), [q]
    while todo:
        n = todo.pop()
        if n in seen: continue
        seen.add(n); d = tbox.get(n)
        if not isinstance(d, dict): continue
        stack = [d.get("formula")] if "formula" in d else []
        while stack:
            x = stack.pop()
            if isinstance(x, list): stack.extend(x)
            elif isinstance(x, dict):
                for k, v in x.items():
                    if k in ("has", "scene") and isinstance(v, str): todo.append(v)
                    else: stack.append(v)
        for r in d.get("rules", []): todo.extend(r.get("of", []))
    return seen
def _v_closure_hash(tbox, q):
    return hashlib.sha1(json.dumps({n: tbox.get(n) for n in sorted(_v_closure_names(tbox, q))}, sort_keys=True).encode()).hexdigest()[:16]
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

def verify(cert, tbox, V, dec, tau=None, scores=None, band=None):
    """V3 verifier: True iff the certificate is valid for these raw definitions, this decision store and (optionally) this evidence store.
    Independence: the formula is re-derived from the raw definitions (_expand, no compiler); entailment is checked with Z3 (verify_z3), not with
    the producer's SAT evaluator; completions are checked with a separate two-valued evaluator."""
    from . import verify_z3 as Z
    if cert.get("answer") == "ERROR": return False                      # an operational failure is never a valid certificate
    if "closure_version" in cert:                                        # V3: bound to the concept's dependency closure
        if cert["closure_version"] != _v_closure_hash(tbox, cert["concept"]): return False
    elif cert["ontology_version"] != ontology_hash(tbox): return False  # V2 certificates: bound to the whole ontology
    recs = cert.get("witness", []) + cert.get("known", [])
    if not all(_rec_consistent(r, scores) for r in recs): return False
    if band is not None and any(list(r.get("threshold") or []) != list(band) for r in recs): return False   # the deployed band is a verifier input
    try: f = _expand(tbox, set(V), cert["concept"])
    except ValueError: return cert["answer"] == "REJECTED" and cert.get("compile_status") == "rejected"
    if cert["answer"] == "REJECTED": return False
    if "formula_vars" in cert and sorted(_formula_vars(f)) != cert["formula_vars"]: return False   # compiled leaf set / operands changed
    def _has_missing(h):
        k = next(iter(h))
        if k == "missing": return True
        if k == "leaf": return False
        if k == "not": return _has_missing(h["not"])
        return any(_has_missing(x) for x in h[k])
    if cert.get("compile_status") != ("partial" if _has_missing(f) else "ok"): return False      # the certified compile status must match the raw definitions
    known = {c: v for c, v in dec.items() if v in (T, F)}
    if cert["answer"] in ("YES", "NO"):
        if not isinstance(cert.get("witness"), list): return False          # malformed: a YES/NO claim needs a witness
        for w in cert["witness"]:
            if dec.get(w["leaf"], U) != w["value"] or w["value"] == U: return False
        part = {w["leaf"]: (w["value"] == T) for w in cert["witness"]}
        return Z.entailed(f, part) if cert["answer"] == "YES" else Z.refuted(f, part)
    # UNKNOWN: the certificate lists EVERY determined decision of the formula ('known'); they must coincide with the store, and under them
    # f is neither entailed nor refuted (Z3), and the two certified completions give true and false
    if not isinstance(cert.get("known"), list): return False
    ck = {}
    for r in cert["known"]:
        if r.get("value") not in (T, F) or r["leaf"] in ck or dec.get(r["leaf"], U) != r["value"]: return False
        ck[r["leaf"]] = r["value"]
    if set(ck) != {c for c in _formula_vars(f) if known.get(c) in (T, F)}: return False
    known = ck
    kb = {c: (v == T) for c, v in known.items()}
    if Z.entailed(f, kb) or Z.refuted(f, kb): return False
    cT, cF = cert.get("completion_true"), cert.get("completion_false")
    if cT is None or cF is None: return False
    names = _formula_vars(f)
    for comp, want in ((cT, True), (cF, False)):
        if any(c in known for c in comp): return False                   # completions may only fill undetermined leaves
        total = {n: kb.get(n, comp.get(n) == T) for n in names}
        if any(n not in kb and n not in comp for n in names): return False   # a completion must assign every undetermined variable
        if Z.evaluate(f, total) != want: return False
    return True
