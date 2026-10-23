"""Certificate audit for the frozen GROUND-ONTO V3 producer/verifier (certificate.py, verify_z3.py) and the V5 certified tier (ground_v5/decide.py).

Checks Theorem (certificate soundness) and Proposition (closure locality) of GROUND_V3/paper/full/sections/f04_theory.tex and the certified-tier
plumbing of paper_v5: valid YES / NO / UNKNOWN certificates verify; every listed tampering is rejected; the verifier re-derives the formula from
the raw definitions and decides entailment with Z3 (established both by reading the source and at run time by disabling the producer's SAT code).
Run: python3 -m pytest /home/tahirahmad/GROUND_project/GROUND_V5_ACL_Revision/tests/test_certificate_audit.py -q"""
import copy, inspect, itertools, random, sys
import pytest
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V5/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
import z3
from ground_onto.semantics import T, F, U
from ground_onto import certificate as CERT, exact_sat, verify_z3 as VZ, decide as D
from ground_onto.compiler import Compiler
from ground_onto.decide import decide, concept_formula, eval3
from ground_onto.certificate import make_certificate, verify, closure_hash, _v_closure_hash
from ground_onto.exact_sat import ExactSolverLimit

A3 = {T: "YES", F: "NO", U: "UNKNOWN"}
BAND = (0.3, 0.6)

def setup():
    V = [f"c{i}" for i in range(20)]
    tbox = {"Obj": {"rules": [{"type": "union", "of": ["c0", "c1", "Sub"]}]},
            "Sub": {"rules": [{"type": "union", "of": ["c2", "c3"]}, {"type": "remove", "of": ["c3"]}, {"type": "add", "of": ["c4"]}]},
            "Part": {"rules": [{"type": "union", "of": ["c5", "extX"]}]},
            "Other": {"rules": [{"type": "union", "of": ["c6"]}]},                                   # outside every closure used below
            "NU": {"formula": {"and": [{"or": [{"has": "c7"}, {"not": {"has": "c8"}}]}, {"or": [{"has": "c8"}, {"not": {"has": "c7"}}]}, {"or": [{"has": "Obj"}, {"has": "c9"}]}]}},
            "Big": {"formula": {"and": [{"or": [{"has": f"c{i}"}, {"not": {"has": f"c{i}"}}]} for i in range(10, 19)] + [{"scene": "NU"}, {"not": {"has": "Part"}}]}}}
    return V, tbox, Compiler(copy.deepcopy(tbox), V)

def dec_scores(V, rng, band=BAND):
    sc = {c: rng.random() for c in V}; return sc, {c: (T if sc[c] > band[1] else F if sc[c] <= band[0] else U) for c in V}

def ev2(f, total):
    """own two-valued evaluator for completions."""
    k = next(iter(f))
    if k == "leaf": return total[f["leaf"]]
    if k == "missing": return total["?" + f["missing"]]
    if k == "not": return not ev2(f["not"], total)
    return (all if k == "and" else any)(ev2(x, total) for x in f[k])

def find_cert(C, V, q, want, seed=0, tries=400):
    rng = random.Random(seed)
    for _ in range(tries):
        sc, dec = dec_scores(V, rng); cert = make_certificate(C, q, dec, scores=sc, band=BAND)
        if cert["answer"] == want: return cert, dec, sc
    raise AssertionError(f"no {want} certificate found for {q}")

# ----------------------------------------------------------------------------- valid certificates of every kind
@pytest.mark.parametrize("q,want", [("Obj", "YES"), ("Obj", "NO"), ("Part", "YES"), ("Part", "UNKNOWN"), ("NU", "YES"), ("NU", "NO"), ("NU", "UNKNOWN"),
                                    ("Big", "NO"), ("Big", "UNKNOWN")])
def test_valid_certificates_verify_and_match_decision(q, want):
    V, tbox, C = setup(); cert, dec, sc = find_cert(C, V, q, want)
    assert cert["answer"] == want == decide(C, q, dec)[0]
    assert verify(cert, tbox, V, dec, scores=sc, band=BAND)
    assert verify(cert, tbox, V, dec)                                                  # without evidence store / band: still valid
    f = concept_formula(C, q)
    if want in ("YES", "NO"):
        part = {w["leaf"]: w["value"] for w in cert["witness"]}
        assert all(dec[c] == v and v != U for c, v in part.items())
        # independent check of the entailment/refutation claim and of local minimality
        names = sorted(CERT._formula_vars(f)); free = [n for n in names if n not in part]
        vals = {ev2(f, {**{c: (v == T) for c, v in part.items()}, **dict(zip(free, bits))}) for bits in itertools.product((True, False), repeat=len(free))} if len(free) <= 18 else None
        if vals is not None: assert vals == ({True} if want == "YES" else {False})
        for w in cert["witness"]:
            smaller = {x: v for x, v in part.items() if x != w["leaf"]}
            assert eval3(f, smaller, "exact") != (T if want == "YES" else F)         # locally minimal: no single record can be dropped
    else:
        cT, cF = cert["completion_true"], cert["completion_false"]; kb = {r["leaf"]: (r["value"] == T) for r in cert["known"]}
        assert set(kb) == {c for c in CERT._formula_vars(f) if dec.get(c, U) in (T, F)}
        assert ev2(f, {**kb, **{c: (v == T) for c, v in cT.items()}}) is True and ev2(f, {**kb, **{c: (v == T) for c, v in cF.items()}}) is False
        assert set(cT) == set(cF) == set(cert["undetermined"]) and any(cT[c] != cF[c] for c in cT)   # two opposing completions

def test_big_unknown_certificate_has_more_than_16_undetermined_variables():
    V, tbox, C = setup(); dec = {c: U for c in V}
    cert = make_certificate(C, "Big", dec, scores={c: 0.5 for c in V}, band=BAND)
    assert cert["answer"] == "UNKNOWN" and len(cert["undetermined"]) > 16 and verify(cert, tbox, V, dec, scores={c: 0.5 for c in V}, band=BAND)

# ----------------------------------------------------------------------------- store / band / decision mismatches
def test_recorded_score_mismatch_rejected():
    V, tbox, C = setup(); cert, dec, sc = find_cert(C, "Obj" and V, "Obj", "YES")
    w = cert["witness"][0]["leaf"]
    assert not verify(cert, tbox, V, dec, scores={**sc, w: sc[w] + 1e-6})                    # evidence store differs from the recorded score
    c2 = copy.deepcopy(cert); c2["witness"][0]["score"] = 0.999
    assert not verify(c2, tbox, V, dec, scores=sc)                                            # recorded score differs from the store
    assert verify(c2, tbox, V, dec)                                                            # without a store: still follows from score & band (documented)

def test_band_or_threshold_change_rejected():
    V, tbox, C = setup(); cert, dec, sc = find_cert(C, V, "Obj", "YES")
    assert verify(cert, tbox, V, dec, scores=sc, band=BAND)
    assert not verify(cert, tbox, V, dec, scores=sc, band=(0.2, 0.7))                         # deployed band changed
    c2 = copy.deepcopy(cert)
    for w in c2["witness"]: w["threshold"] = [0.0, 0.01]
    assert not verify(c2, tbox, V, dec, scores=sc, band=BAND)                                 # recorded threshold tampered (band given)
    w0 = c2["witness"][0]; w0["threshold"] = [0.0, 0.01]; w0["score"] = 0.5                   # value T follows from 0.5 > 0.01 ...
    assert not verify(c2, tbox, V, dec, scores=sc)                                            # ... but the recorded score no longer matches the store

def test_incorrect_leaf_decision_rejected():
    V, tbox, C = setup()
    for want in ("YES", "NO"):
        cert, dec, sc = find_cert(C, V, "NU", want)
        for w in cert["witness"]:
            d2 = dict(dec); d2[w["leaf"]] = {T: F, F: T}[w["value"]]; assert not verify(cert, tbox, V, d2)         # flipped in the store
            d3 = dict(dec); d3[w["leaf"]] = U; assert not verify(cert, tbox, V, d3)                                # withdrawn in the store
    cert, dec, sc = find_cert(C, V, "NU", "UNKNOWN")
    for r in cert["known"]:
        d2 = dict(dec); d2[r["leaf"]] = {T: F, F: T}[r["value"]]; assert not verify(cert, tbox, V, d2)
    und = cert["undetermined"][0]; d4 = dict(dec); d4[und] = T
    assert not verify(cert, tbox, V, d4)                                                       # a new determined decision not listed in 'known'

def test_tampered_certificates_rejected():
    V, tbox, C = setup()
    cert, dec, sc = find_cert(C, V, "NU", "YES")
    def bad(mut):
        c = copy.deepcopy(cert); mut(c); return not verify(c, tbox, V, dec, scores=sc, band=BAND)
    assert bad(lambda c: c.update(answer="NO"))                                                # decision flip
    assert bad(lambda c: c.update(answer="UNKNOWN"))                                           # claim UNKNOWN without known/completions
    assert bad(lambda c: c["witness"][0].update(score=(BAND[0] + BAND[1]) / 2))                # score moved into the band
    assert bad(lambda c: c["witness"][0].update(value={T: F, F: T}[c["witness"][0]["value"]]))  # record value flipped
    assert bad(lambda c: c.update(closure_version="f" * 16))                                    # closure hash altered
    assert bad(lambda c: c.update(concept="Obj"))                                               # certificate re-pointed at another concept
    assert bad(lambda c: c.update(formula_vars=c["formula_vars"][:-1]))                         # variable set altered
    assert bad(lambda c: c.update(compile_status="partial"))                                    # status altered
    if len(cert["witness"]) > 1: assert bad(lambda c: c["witness"].pop())                      # witness truncated
    assert bad(lambda c: c.update(witness=[]))                                                  # witness emptied (NU is not a tautology)
    assert bad(lambda c: c.pop("witness"))                                                      # witness removed
    # definition altered inside the closure (object concept used by NU) -> stale
    t2 = copy.deepcopy(tbox); t2["Sub"]["rules"][0]["of"].append("c15")
    assert not verify(cert, t2, V, dec, scores=sc, band=BAND)
    # definition altered to an equivalent formula text (reordered operands) also invalidates: the binding is syntactic, by design
    t3 = copy.deepcopy(tbox); t3["Obj"]["rules"][0]["of"] = list(reversed(t3["Obj"]["rules"][0]["of"]))
    assert not verify(cert, t3, V, dec, scores=sc, band=BAND)
    # UNKNOWN tampering
    cu, du, su = find_cert(C, V, "NU", "UNKNOWN")
    def badu(mut):
        c = copy.deepcopy(cu); mut(c); return not verify(c, tbox, V, du, scores=su, band=BAND)
    assert badu(lambda c: c.update(completion_true=c["completion_false"]))                       # completion no longer makes f true
    assert badu(lambda c: c["completion_true"].pop(next(iter(c["completion_true"]))))            # completion truncated
    assert badu(lambda c: c["known"].pop() if c["known"] else c.update(known=None))              # known truncated / removed
    assert badu(lambda c: c.update(answer="YES", witness=[dict(r) for r in c["known"]]))         # UNKNOWN relabelled YES with 'known' as witness
    assert badu(lambda c: c.update(completion_true=None))

# ----------------------------------------------------------------------------- closure locality (Prop. closure)
def test_changed_dependency_closure_invalidates_and_unrelated_update_keeps_valid():
    V, tbox, C = setup()
    for q in ("Obj", "NU", "Big", "Part"):
        for want in ("YES", "NO", "UNKNOWN"):
            try: cert, dec, sc = find_cert(C, V, q, want, tries=200)
            except AssertionError: continue
            inside = CERT._v_closure_names(tbox, q)
            # unrelated updates: new concept, edit of 'Other', deletion of a concept outside the closure
            t_new = copy.deepcopy(tbox); t_new["Fresh"] = {"rules": [{"type": "union", "of": ["c0"]}]}
            t_oth = copy.deepcopy(tbox); t_oth["Other"]["rules"][0]["of"].append("c1")
            t_del = copy.deepcopy(tbox); t_del.pop("Other")
            for t in (t_new, t_oth, t_del):
                assert verify(cert, t, V, dec, scores=sc, band=BAND), (q, want)
            # updates inside the closure: edit a definition, define an external name, delete a dependency
            for n in sorted(inside):
                if n in V or n == q: continue
                t = copy.deepcopy(tbox)
                if n in t: t[n] = dict(t[n], note="edited")
                else: t[n] = {"rules": [{"type": "union", "of": ["c19"]}]}                   # external name becomes defined
                assert not verify(cert, t, V, dec, scores=sc, band=BAND), (q, want, n)
                if n in tbox:
                    t = copy.deepcopy(tbox); t.pop(n); assert not verify(cert, t, V, dec, scores=sc, band=BAND), (q, want, n)
            # the query concept itself
            t = copy.deepcopy(tbox); t[q] = dict(t[q], note="x"); assert not verify(cert, t, V, dec, scores=sc, band=BAND)

def test_producer_and_verifier_closure_hashes_agree_on_random_ontologies():
    rng = random.Random(3); V = [f"c{i}" for i in range(8)]
    for _ in range(300):
        tbox = {}
        for j in range(5):
            ops = rng.sample(V + [f"O{k}" for k in range(j)] + ["ext", "ext2"], rng.randint(1, 3)); tbox[f"O{j}"] = {"rules": [{"type": "union", "of": ops}]}
        tbox["S"] = {"formula": {"and": [{"has": "O4"}, {"not": {"scene": "S0"}}]}}; tbox["S0"] = {"formula": {"or": [{"has": rng.choice(V)}, {"has": "O1"}]}}
        for q in tbox: assert closure_hash(tbox, q) == _v_closure_hash(tbox, q)

# ----------------------------------------------------------------------------- invalid definitions / REJECTED certificates
def test_invalid_definitions_rejected_certificates_verify_and_cannot_be_upgraded():
    V = ["a", "b"]
    cases = {"cycle": {"x": {"rules": [{"type": "union", "of": ["y", "a"]}]}, "y": {"rules": [{"type": "union", "of": ["x"]}]}},
             "conflict": {"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "add", "of": ["b"]}, {"type": "remove", "of": ["b"]}]}},
             "unknown rule": {"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "colour", "of": ["red"]}]}},
             "scene in object": {"s": {"formula": {"has": "a"}}, "x": {"rules": [{"type": "union", "of": ["s"]}]}},
             "has(scene)": {"s": {"formula": {"has": "a"}}, "x": {"formula": {"not": {"has": "s"}}}},
             "empty connective": {"x": {"formula": {"or": []}}}}
    dec = {"a": T, "b": F}
    for name, tbox in cases.items():
        C = Compiler(tbox, V); cert = make_certificate(C, "x", dec, scores={"a": 0.9, "b": 0.1}, band=BAND)
        assert cert["answer"] == "REJECTED" and cert["reason"], name
        assert verify(cert, tbox, V, dec, scores={"a": 0.9, "b": 0.1}, band=BAND), name
        up = {**cert, "answer": "YES", "witness": [{"leaf": "a", "value": T, "score": 0.9, "source": "x", "threshold": list(BAND)}], "compile_status": "ok", "formula_vars": ["a"]}
        assert not verify(up, tbox, V, dec, scores={"a": 0.9, "b": 0.1}, band=BAND), name     # a rejected definition cannot carry a YES
        # fixing the definition makes the REJECTED certificate stale
        good = {"x": {"rules": [{"type": "union", "of": ["a"]}]}}
        assert not verify(cert, good, V, dec)
    # a REJECTED claim about a VALID definition is refused
    C = Compiler({"x": {"rules": [{"type": "union", "of": ["a"]}]}}, V)
    cert = make_certificate(C, "x", dec); fake = {**cert, "answer": "REJECTED", "compile_status": "rejected", "reason": "made up"}
    assert not verify(fake, {"x": {"rules": [{"type": "union", "of": ["a"]}]}}, V, dec)

def test_undefined_concept_certificate_is_rejected_but_unverifiable():
    """discrepancy (low): for a concept with no definition the producer emits REJECTED/'undefined concept', but the verifier returns False
    (its _expand returns a free variable instead of raising), so Theorem cert (iii) 'a REJECTED reason is confirmed' does not cover this case."""
    V = ["a"]; C = Compiler({"x": {"rules": [{"type": "union", "of": ["a"]}]}}, V)
    cert = make_certificate(C, "Nope", {"a": T}); assert cert["answer"] == "REJECTED"
    assert verify(cert, C.T, V, {"a": T}) is False

# ----------------------------------------------------------------------------- solver error handling
def test_solver_error_handling_producer_and_verifier(monkeypatch):
    V, tbox, C = setup(); rng = random.Random(1); sc, dec = dec_scores(V, rng)
    starved = lambda f, d, budget=1_000_000, want_models=False: exact_sat.exact_value(f, d, budget=1, want_models=want_models)
    php_tbox = {"S": {"formula": {"and": [{"or": [{"has": f"c{i*3+h}"} for h in range(3)]} for i in range(4)] +
                                          [{"not": {"and": [{"has": f"c{i*3+h}"}, {"has": f"c{j*3+h}"}]}} for h in range(3) for i in range(4) for j in range(4) if i < j]}}}
    Cp = Compiler(php_tbox, V)
    monkeypatch.setattr(CERT, "exact_value", starved); monkeypatch.setattr(D, "exact_value", starved)
    cert = make_certificate(Cp, "S", {}, scores={c: 0.5 for c in V}, band=BAND)
    assert cert["answer"] == "ERROR" and "witness" not in cert and "known" not in cert
    assert not verify(cert, php_tbox, V, {})                                                   # an operational failure is never a valid certificate
    monkeypatch.undo()
    # Z3 resource limit on the verifier side: verify_z3 raises RuntimeError; verify() does not catch it (recorded: the caller must)
    cert, dec, sc = find_cert(C, V, "NU", "YES")
    def unknown_check(expr, env, partial, timeout_ms): raise RuntimeError("z3 resource limit")
    monkeypatch.setattr(VZ, "_check", unknown_check)
    with pytest.raises(RuntimeError): verify(cert, tbox, V, dec, scores=sc, band=BAND)

# ----------------------------------------------------------------------------- verifier independence (source + run time)
def test_verifier_independence_by_source_inspection():
    src_verify = inspect.getsource(CERT.verify); src_expand = inspect.getsource(CERT._expand); src_vz = inspect.getsource(VZ)
    assert "verify_z3" in src_verify and "Z.entailed" in src_verify and "Z.refuted" in src_verify and "Z.evaluate" in src_verify
    import ast
    def calls(src):
        import textwrap; tree = ast.parse(textwrap.dedent(src))
        out = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                fn = n.func; out.add(fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "?"))
        return out
    used = calls(src_verify) | calls(src_expand)
    for banned in ("exact_value", "eval3", "eval_formula", "concept_formula", "Compiler", "closure_hash", "_closure_names", "_tseitin", "_sat"):
        assert banned not in used, banned                                                      # no call into producer / compiler / CaDiCaL code
    assert "pysat" not in src_vz and "Tseitin" not in src_vz.replace("no Tseitin code shared", "") and "z3.Solver" in src_vz
    assert "_expand(tbox, set(V), cert[\"concept\"])" in src_verify                           # formula re-derived from the RAW definitions
    assert "_v_closure_hash" in src_verify and "closure_hash(" not in src_verify.replace("_v_closure_hash(", "")
    # the producer, by contrast, uses the compiler's formula and the CaDiCaL evaluator
    src_make = inspect.getsource(CERT.make_certificate); assert "concept_formula" in src_make and "eval3" in src_make and "exact_value" in src_make
    # residual shared code: _formula_vars (variable listing) and the semantics constants T/F/U are shared by producer and verifier (recorded)
    assert "_formula_vars" in src_verify and "_formula_vars" in src_make

def test_verifier_runs_with_producer_sat_and_compiler_disabled(monkeypatch):
    V, tbox, C = setup(); certs = [find_cert(C, V, q, w) for q, w in (("NU", "YES"), ("NU", "NO"), ("NU", "UNKNOWN"), ("Part", "UNKNOWN"), ("Big", "NO"))]
    def dead(*a, **k): raise AssertionError("producer code must not be called by the verifier")
    for mod, name in ((exact_sat, "exact_value"), (exact_sat, "_sat"), (exact_sat, "_tseitin"), (CERT, "exact_value"), (CERT, "eval3"), (CERT, "eval_formula"),
                      (CERT, "concept_formula"), (CERT, "closure_hash"), (CERT, "_closure_names"), (D, "eval3"), (D, "eval_formula")):
        monkeypatch.setattr(mod, name, dead)
    import ground_onto.compiler as COMP; monkeypatch.setattr(COMP.Compiler, "__init__", dead); monkeypatch.setattr(COMP.Compiler, "_get", dead)
    for cert, dec, sc in certs: assert verify(cert, tbox, V, dec, scores=sc, band=BAND)
    # and Z3 IS what decides: with entailment forced to False a valid YES certificate is refused, with it forced True a bogus one is accepted
    cert, dec, sc = certs[0]
    monkeypatch.setattr(VZ, "entailed", lambda f, p, timeout_ms=60000: False); assert not verify(cert, tbox, V, dec, scores=sc, band=BAND)
    monkeypatch.setattr(VZ, "entailed", lambda f, p, timeout_ms=60000: True)
    bogus = copy.deepcopy(cert); bogus["witness"] = []; assert verify(bogus, tbox, V, dec, scores=sc, band=BAND)

def test_verifier_formula_is_rederived_not_read_from_certificate():
    """the certificate carries only variable names, never the formula: a certificate produced for a different (but same-variable) definition fails."""
    V = ["a", "b"]; dec = {"a": T, "b": T}
    t1 = {"S": {"formula": {"and": [{"has": "a"}, {"has": "b"}]}}}; t2 = {"S": {"formula": {"and": [{"has": "a"}, {"not": {"has": "b"}}]}}}
    cert = make_certificate(Compiler(t1, V), "S", dec); assert cert["answer"] == "YES" and verify(cert, t1, V, dec)
    assert "formula" not in cert and not verify(cert, t2, V, dec)                              # closure hash differs; even if it matched, Z3 would refute
    c2 = dict(cert, closure_version=_v_closure_hash(t2, "S")); assert not verify(c2, t2, V, dec)   # hash forged: Z3 check on the re-derived formula fails

# ----------------------------------------------------------------------------- V5 certified tier (per-leaf conformal thresholds)
def test_v5_certified_tier_certificates_and_threshold_binding():
    from ground_v5.decide import GroundV5, leaves_of
    V, tbox, C = setup(); rng = random.Random(11)
    cal_s, cal_y, cal_g = [], [], []
    for _ in range(300):                                                                       # synthetic calibration: separable scores
        for c in V:
            y = rng.random() < 0.4; s = min(1.0, max(0.0, rng.gauss(0.8 if y else 0.2, 0.12))); cal_s.append(s); cal_y.append(int(y)); cal_g.append(c)
    cfg = {"agg": "product", "a": 0.5, "b": 0.5, "t": 0.5, "alpha": 0.05, "tier_policy": "credal_first"}
    G = GroundV5(cfg); G.fit_crc(cal_s, cal_y, cal_g, V)
    G2 = GroundV5(dict(cfg, alpha=0.2)); G2.fit_crc(cal_s, cal_y, cal_g, V)
    n_cert = 0
    for _ in range(60):
        scores = {c: (rng.choice([0.02, 0.05, 0.95, 0.98]) if rng.random() < 0.7 else rng.random()) for c in V}
        for q in ("Obj", "NU", "Part", "Big"):
            out = G.answer(C, q, scores, mode="three")
            f = concept_formula(C, q)
            if out.get("tier") == "certified":
                n_cert += 1; cert = out["certificate"]
                assert out["answer"] == cert["answer"] and cert["answer"] in ("YES", "NO")
                assert abs(out["risk_bound"] - min(1.0, len(leaves_of(f)) * 0.05)) < 1e-12        # |leaves(f)| * alpha
                assert G.verify(cert, tbox, V, scores)
                assert not G2.verify(cert, tbox, V, scores)                                        # different deployed thresholds -> refused
                bad = copy.deepcopy(cert); bad["thresholds_version"] = "0" * 16; assert not G.verify(bad, tbox, V, scores)
                if cert["witness"]:
                    bad = copy.deepcopy(cert); bad["witness"][0]["threshold"] = [0.0, 0.01]; assert not G.verify(bad, tbox, V, scores)
                    bad = copy.deepcopy(cert); bad["witness"][0]["score"] = 0.5; assert not G.verify(bad, tbox, V, scores)
                    w = cert["witness"][0]["leaf"]; assert not G.verify(cert, tbox, V, {**scores, w: 0.5})   # evidence store changed
                t2 = copy.deepcopy(tbox); t2["Sub"]["rules"][0]["of"].append("c15")
                if "Sub" in CERT._v_closure_names(tbox, q): assert not G.verify(cert, t2, V, scores)
                else: assert G.verify(cert, t2, V, scores)
            elif out["answer"] == "UNKNOWN":
                assert out["unknown_kind"] in ("definitional", "perceptual")
                crisp = {c: (T if scores[c] > 0.5 else F) for c in leaves_of(f)}
                assert (out["unknown_kind"] == "definitional") == (eval3(f, crisp, "exact") == U)   # Prop. deffinal label
    assert n_cert > 0
