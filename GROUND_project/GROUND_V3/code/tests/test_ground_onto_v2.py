"""Property-based / randomised oracle tests for GROUND-ONTO V2 (pytest). Each test states the proposition it checks
(numbering of MATHEMATICAL_PROOFS_V2.md). Random generators use fixed seeds; every test runs hundreds of random instances."""
import sys, os, random, itertools, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ground_onto.semantics import T, F, U, AND2, OR2, NOT, k_leq, VALUES
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, eval_formula, leaf_decision, concept_formula
from ground_onto.certificate import make_certificate, verify

V = [f"l{i}" for i in range(12)]

def rand_tbox(rng, n=8, p_edit=0.4, p_missing=0.1, scenes=0, allow_bad=False):
    names = [f"c{i}" for i in range(n)]; T_ = {}
    for i, q in enumerate(names):
        ops = rng.sample(V, rng.randint(1, 3)) + rng.sample(names[:i], min(i, rng.randint(0, 2)))   # acyclic: refer to earlier names only
        if rng.random() < p_missing: ops.append(f"ext{i}")
        rules = [{"type": "union", "of": ops}]
        if rng.random() < 0.2: rules.append({"type": "union", "of": rng.sample(V, 1)})               # multiple axioms
        if rng.random() < p_edit:
            r_, a_ = rng.sample(V, 2)
            rules += [{"type": "remove", "of": [r_]}, {"type": "add", "of": [a_]}]
        T_[q] = {"rules": rules}
    if allow_bad and rng.random() < 0.5:
        a, b = rng.sample(names, 2); T_[a]["rules"].append({"type": "union", "of": [b]}); T_[b]["rules"].append({"type": "union", "of": [a]})
    for j in range(scenes):
        def phi(d):
            if d == 0 or rng.random() < 0.3: return {"has": rng.choice(names + V)}
            k = rng.choice(["and", "or", "not"])
            return {"not": phi(d - 1)} if k == "not" else {k: [phi(d - 1) for _ in range(rng.randint(2, 3))]}
        T_[f"s{j}"] = {"formula": phi(3)}
    return T_

# ---------- brute-force reference semantics (model theory over V, disjoint leaves, closed under definitions) ----------
def ref_members(T_, q, stack=()):
    """set-theoretic extension over V obtained by unfolding definitions; None if cyclic/rejected; raises KeyError on missing."""
    if q in V: return {q}
    if q in stack: return None
    d = T_[q]; rem = {x for r in d["rules"] if r["type"] == "remove" for x in r["of"]}; add = {x for r in d["rules"] if r["type"] == "add" for x in r["of"]}
    if rem & add: return None
    L = set()
    for r in d["rules"]:
        if r["type"] != "union": continue
        for o in r["of"]:
            if o not in T_ and o not in V: continue                    # missing operand: lower bound only
            s = ref_members(T_, o, stack + (q,))
            if s is None: return None
            L |= s
    return (L - rem) | add

def test_truth_tables_and_lemmas():                                  # L1-L3
    for a in VALUES:
        for b in VALUES:
            for a2 in ([a] if a != U else [T, F, U]):
                for b2 in ([b] if b != U else [T, F, U]):
                    if AND2(a, b) != U: assert AND2(a2, b2) == AND2(a, b)      # L2 k-monotonicity
                    if OR2(a, b) != U: assert OR2(a2, b2) == OR2(a, b)
    assert AND2(T, U) == U and AND2(F, U) == F and OR2(T, U) == T and OR2(F, U) == U and NOT(U) == U

def test_P1_exact_compilation_against_reference():                    # P1
    rng = random.Random(1)
    for _ in range(500):
        T_ = rand_tbox(rng); C = Compiler(T_, V)
        for q in T_:
            ref = ref_members(T_, q)
            if ref is None: assert C.R[q].status == "rejected"
            else: assert C.R[q].status in ("ok", "partial") and set(C.R[q].leaves) == ref

def test_P1_rejections_are_explicit():                                # P1 (fragment boundary)
    rng = random.Random(2); n_rej = 0
    for _ in range(300):
        T_ = rand_tbox(rng, allow_bad=True); C = Compiler(T_, V)
        for q, r in C.R.items():
            if r.status == "rejected": n_rej += 1; assert r.reason
    assert n_rej > 0
    C = Compiler({"x": {"rules": [{"type": "union", "of": ["l1"]}, {"type": "not", "of": ["l2"]}]}}, V); assert C.R["x"].status == "rejected"
    C = Compiler({"x": {"rules": [{"type": "union", "of": ["l1"]}, {"type": "add", "of": ["l2"]}, {"type": "remove", "of": ["l2"]}]}}, V); assert C.R["x"].status == "rejected"

def test_incremental_equals_full():                                  # P10
    rng = random.Random(3)
    for _ in range(300):
        T_ = rand_tbox(rng, scenes=2); C = Compiler(T_, V)
        for _ in range(5):
            q = rng.choice(sorted(T_)); T2 = rand_tbox(rng, scenes=2)
            newdef = T2.get(q) if q in T2 and rng.random() < 0.8 else None
            if newdef is None or "formula" in newdef != ("formula" in C.T.get(q, {})):
                newdef = {"rules": [{"type": "union", "of": rng.sample(V, 2)}]} if "formula" not in C.T.get(q, {}) else {"formula": {"has": rng.choice(V)}}
            changed, affected = C.apply({"op": "set", "concept": q, "definition": newdef})
            ref = Compiler(C.T, V)
            assert ref.R == C.R and ref.formula == C.formula

def rand_dec(rng, leaves, p_u=0.3):
    return {c: (U if rng.random() < p_u else rng.choice([T, F])) for c in leaves}

def test_P5_sequential_equals_exhaustive():                          # P5 (incl. UNKNOWN and Boolean short-circuit)
    rng = random.Random(4)
    for _ in range(500):
        T_ = rand_tbox(rng, scenes=3); C = Compiler(T_, V); dec = rand_dec(rng, V)
        order = lambda x: rng.random()
        for q in C.R:
            a1, _ = decide(C, q, dec, sequential=False); a2, vis = decide(C, q, dec, sequential=True, order=order)
            assert a1 == a2

def test_P2_P8_agreement_with_two_valued_logic_on_complete_decisions():   # P2, P8 (conditional conformance)
    rng = random.Random(5)
    for _ in range(400):
        T_ = rand_tbox(rng, p_missing=0.0, scenes=3); C = Compiler(T_, V)
        truth = {c: rng.random() < 0.4 for c in V}; dec = {c: T if truth[c] else F for c in V}
        for q in C.R:
            ans, _ = decide(C, q, dec)
            if ans == "REJECTED": continue
            f = concept_formula(C, q)
            def bool_eval(g):
                k = next(iter(g))
                if k == "leaf": return truth[g["leaf"]]
                if k == "not": return not bool_eval(g["not"])
                if k == "and": return all(bool_eval(x) for x in g["and"])
                return any(bool_eval(x) for x in g["or"])
            assert ans == ("YES" if bool_eval(f) else "NO")

def test_P4_information_monotonicity():                              # P4(b): refining U leaves never flips a YES/NO
    rng = random.Random(6)
    for _ in range(500):
        T_ = rand_tbox(rng, scenes=3); C = Compiler(T_, V); dec = rand_dec(rng, V, 0.5)
        ref = {c: (rng.choice([T, F]) if v == U else v) for c, v in dec.items()}
        for q in C.R:
            a, _ = decide(C, q, dec); b, _ = decide(C, q, ref)
            if a in ("YES", "NO"): assert a == b

def test_P4_old_statement_counterexample():                          # old P4 is false in the three-valued system
    C = Compiler({"q": {"rules": [{"type": "union", "of": ["l1"]}]}}, V); dec = {"l1": F}
    assert decide(C, "q", dec)[0] == "NO"
    C.apply({"op": "set", "concept": "q", "definition": {"rules": [{"type": "union", "of": ["l1", "l2"]}]}})   # add a member WITHOUT evidence
    assert decide(C, "q", dec)[0] == "UNKNOWN"                       # NO -> UNKNOWN: adding a member is not monotone in the knowledge order
    dec2 = {"l1": F, "l2": F}; C2 = Compiler({"s": {"formula": {"not": {"has": "l1"}}}}, V)
    assert decide(C2, "s", {"l1": F})[0] == "YES" and decide(C2, "s", {"l1": T})[0] == "NO"   # negation reverses truth-monotonicity

def test_P3_renaming_invariance():                                   # P3 incl. nesting, edits, overlap, Boolean, missing, updates
    rng = random.Random(7)
    for _ in range(300):
        T_ = rand_tbox(rng, scenes=3); dec = rand_dec(rng, V)
        names = sorted(T_); perm = names[:]; rng.shuffle(perm); pi = {a: "zz_" + b for a, b in zip(names, perm)}
        def ren_phi(p):
            k = next(iter(p))
            if k in ("and", "or"): return {k: [ren_phi(x) for x in p[k]]}
            if k == "not": return {"not": ren_phi(p["not"])}
            return {k: pi.get(p[k], p[k])}
        T2 = {pi[k]: ({"formula": ren_phi(v["formula"])} if "formula" in v else {"rules": [dict(r, of=[pi.get(o, o) for o in r["of"]]) for r in v["rules"]]}) for k, v in T_.items()}
        C1, C2 = Compiler(T_, V), Compiler(T2, V)
        for q in T_: assert decide(C1, q, dec)[0] == decide(C2, pi[q], dec)[0]

def test_P7_unknown_semantics_cases():                               # P7
    C = Compiler({"q": {"rules": [{"type": "union", "of": ["l1", "l2", "outside"]}]}}, V)
    assert C.R["q"].status == "partial"
    assert decide(C, "q", {"l1": T, "l2": F})[0] == "YES"              # missing leaf but positive witness
    assert decide(C, "q", {"l1": F, "l2": F})[0] == "UNKNOWN"          # partial ontology, no positive evidence: never NO
    C = Compiler({"q": {"rules": [{"type": "union", "of": ["l1", "l2"]}]}}, V)
    assert decide(C, "q", {"l1": F})[0] == "UNKNOWN"                   # unobserved leaf, observed leaves negative
    assert decide(C, "q", {})[0] == "UNKNOWN"                          # completely unobserved query
    C = Compiler({"s": {"formula": {"and": [{"has": "l1"}, {"has": "l2"}]}}}, V)
    assert decide(C, "s", {"l1": F})[0] == "NO"                        # determined despite an unknown operand
    C = Compiler({"x": {"rules": [{"type": "union", "of": ["y"]}]}, "y": {"rules": [{"type": "union", "of": ["x"]}]}}, V)
    assert decide(C, "x", {})[0] == "REJECTED"                         # invalid (cyclic) ontology

def test_certificates_sound_and_tamper_evident():                    # P11
    rng = random.Random(8); n = {"YES": 0, "NO": 0, "UNKNOWN": 0, "REJECTED": 0}
    for _ in range(300):
        T_ = rand_tbox(rng, scenes=2, allow_bad=rng.random() < 0.2); C = Compiler(T_, V); dec = rand_dec(rng, V)
        for q in C.R:
            cert = make_certificate(C, q, dec); n[cert["answer"]] += 1
            assert verify(cert, C.T, V, dec), (q, cert)
            if cert["answer"] in ("YES", "NO") and cert["witness"]:
                bad = copy.deepcopy(dec); w = cert["witness"][0]["leaf"]; bad[w] = {T: F, F: T, U: T}[bad[w]]
                assert not verify(cert, C.T, V, bad)                  # tampered evidence is detected
            T_new = copy.deepcopy(C.T); T_new["__new"] = {"rules": [{"type": "union", "of": ["l0"]}]}
            if cert["answer"] != "REJECTED": assert verify(cert, T_new, V, dec)   # V3: an edit outside the concept's dependency closure keeps it valid
            T_bad = copy.deepcopy(C.T); T_bad[q] = dict(T_bad[q], note="edited")
            assert not verify(cert, T_bad, V, dec)                    # a changed definition in the closure is detected
    assert all(v > 0 for k, v in n.items() if k != "REJECTED")

def test_leaf_decision_band():
    assert leaf_decision(None, 0.5) == U and leaf_decision(0.6, 0.5) == T and leaf_decision(0.5, 0.5) == F
    assert leaf_decision(0.55, 0.4, 0.7) == U and leaf_decision(0.8, 0.4, 0.7) == T and leaf_decision(0.3, 0.4, 0.7) == F

def _completions(g, dec):
    from ground_onto.decide import literals, _miss_leaf
    g = _miss_leaf(g); und = sorted({c for c, _ in literals(g) if dec.get(c, U) == U}); vals = set()
    for bits in itertools.product((T, F), repeat=len(und)):
        a = dict(dec); a.update(zip(und, bits)); vals.add(eval_formula(g, a))
    return vals

def test_P8_kleene_sound_exact_complete_and_unate_equivalence():     # P8(b,c,d)
    from ground_onto.decide import eval3, is_unate, _miss_leaf
    rng = random.Random(9); incomplete = 0
    for _ in range(400):
        T_ = rand_tbox(rng, scenes=4); C = Compiler(T_, V); dec = rand_dec(rng, V, 0.4)
        for q, f in C.formula.items():
            if C.R[q].status == "rejected": continue
            comp = _completions(f, dec); k = eval3(f, dec, "kleene"); e = eval3(f, dec, "exact")
            if k != U: assert comp == {k}                                     # Kleene sound
            assert (e == U) == (len(comp) == 2) and (e == U or comp == {e})   # exact = supervaluation
            if is_unate(_miss_leaf(f)): assert k == e                        # Kleene complete on unate formulas
            incomplete += (k == U and e != U)
    assert incomplete > 0                                                    # Kleene IS incomplete on some non-unate formulas

def test_P12_goedel_threshold_equals_banded_kleene():                # P12: V1 fuzzy rule = Kleene over banded decisions, accept {T,U}
    rng = random.Random(10)
    def fz(f, p):
        k = next(iter(f))
        if k == "leaf": return p[f["leaf"]]
        if k == "not": return 1 - fz(f["not"], p)
        if k == "and": return min(fz(x, p) for x in f["and"])
        return max(fz(x, p) for x in f["or"])
    def rf(d):
        if d == 0 or rng.random() < 0.25: return {"leaf": rng.choice(V)}
        k = rng.choice(["and", "or", "not"])
        return {"not": rf(d - 1)} if k == "not" else {k: [rf(d - 1) for _ in range(rng.randint(2, 3))]}
    for _ in range(3000):
        f = rf(4); t = rng.uniform(0.01, 0.49); p = {c: rng.random() for c in V}
        dec = {c: (T if p[c] > 1 - t else F if p[c] <= t else U) for c in V}
        assert (fz(f, p) > t) == (eval_formula(f, dec) in (T, U))


def test_certificate_checks_score_against_band():
    """Added after review: the verifier rejects a certificate whose recorded leaf decision does not follow from its recorded score and band,
    and one whose recorded score differs from the evidence store."""
    from ground_onto.certificate import make_certificate, verify
    from ground_onto.compiler import Compiler
    from ground_onto.semantics import T, F, U
    V = ["a", "b", "c"]; tbox = {"Q": {"rules": [{"type": "union", "of": ["a", "b"]}]}}; C = Compiler(tbox, V)
    scores = {"a": 0.9, "b": 0.1, "c": 0.4}; band = (0.3, 0.6)
    dec = {k: (T if v > band[1] else F if v <= band[0] else U) for k, v in scores.items()}
    cert = make_certificate(C, "Q", dec, scores=scores, band=band)
    assert cert["answer"] == "YES" and verify(cert, tbox, V, dec, scores=scores)
    bad = {**cert, "witness": [dict(w, score=0.5) for w in cert["witness"]]}          # score inside the band cannot justify T
    assert not verify(bad, tbox, V, dec)
    assert not verify(cert, tbox, V, dec, scores={**scores, "a": 0.95})              # recorded score differs from the evidence store
    stripped = {**cert, "witness": [{k: v for k, v in w.items() if k not in ("score", "threshold")} for w in cert["witness"]]}
    assert not verify(stripped, tbox, V, dec, scores=scores)                         # score/threshold fields deleted


def test_rejected_certificates_verify_for_every_reason():
    """Added after review: the verifier must accept a REJECTED certificate for every rejection reason of the compiler, and must reject a
    certificate whose compile status was altered."""
    from ground_onto.certificate import make_certificate, verify
    from ground_onto.compiler import Compiler
    from ground_onto.semantics import T, F, U
    V = ["a", "b", "c"]
    cases = {
        "cycle": {"x": {"rules": [{"type": "union", "of": ["y", "a"]}]}, "y": {"rules": [{"type": "union", "of": ["x"]}]}},
        "contradictory edit": {"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "add", "of": ["b"]}, {"type": "remove", "of": ["b"]}]}},
        "edit outside V": {"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "add", "of": ["zzz"]}]}},
        "unknown rule": {"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "attribute", "of": ["red"]}]}},
        "no union": {"x": {"rules": [{"type": "add", "of": ["a"]}]}},
        "depends on rejected": {"x": {"rules": [{"type": "union", "of": ["y"]}]}, "y": {"rules": [{"type": "add", "of": ["a"]}]}},
        "has(scene)": {"s": {"formula": {"has": "a"}}, "x": {"formula": {"has": "s"}}},
        "empty connective": {"x": {"formula": {"and": []}}},
    }
    dec = {c: F for c in V}
    for name, tbox in cases.items():
        C = Compiler(tbox, V); cert = make_certificate(C, "x", dec)
        assert cert["answer"] == "REJECTED", name
        assert verify(cert, tbox, V, dec), name
    tbox = {"x": {"rules": [{"type": "union", "of": ["a", "ext"]}]}}; C = Compiler(tbox, V); cert = make_certificate(C, "x", {**dec, "a": T})
    assert cert["compile_status"] == "partial" and verify(cert, tbox, V, {**dec, "a": T})
    assert not verify({**cert, "compile_status": "ok"}, tbox, V, {**dec, "a": T})


def test_P6_large_union_false_positive_bounds():
    """Added after meta-review: for a truly negative flat concept, P(YES) lies between max_c q_c and min(1, sum_c q_c) (Frechet / Boole),
    checked by simulation under independent and under positively/negatively dependent leaf false positives."""
    import random
    rng = random.Random(0)
    for _ in range(200):
        k = rng.randint(1, 12); q = [rng.uniform(0, 0.2) for _ in range(k)]
        for mode in ("indep", "comon", "anti"):
            hits = 0; N = 4000
            for _ in range(N):
                if mode == "indep": fp = [rng.random() < x for x in q]
                elif mode == "comon": u = rng.random(); fp = [u < x for x in q]                      # maximal positive dependence
                else:
                    u = rng.random(); acc = 0.0; fp = []
                    for x in q: fp.append(acc <= u < acc + x); acc += x                                 # disjoint events (maximal negative dependence)
                hits += any(fp)
            p = hits / N; tol = 4 * (0.25 / N) ** 0.5
            assert max(q) - tol <= p <= min(1.0, sum(q)) + tol, (mode, q, p)
