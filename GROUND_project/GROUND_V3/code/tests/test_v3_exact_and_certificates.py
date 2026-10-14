"""GROUND-ONTO V3 formal tests (Phase 1.2 and Phase 2.3 of the V3 revision plan).
Exact evaluator (ground_onto.exact_sat via decide.eval3 'exact') is checked against
  * brute-force enumeration of all completions (formulas with <= 14 undetermined variables), and
  * an independent Z3 supervaluation oracle (verify_z3; different solver, different encoding) for formulas up to 40 undetermined variables,
on deterministic random formulas (fixed seeds); any failing example is written to tests/failing_examples_v3.jsonl before the assertion fails.
Certificates: valid YES / NO / UNKNOWN certificates verify; every tampering listed in the plan is rejected."""
import itertools, json, os, random, copy, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ground_onto.semantics import T, F, U
from ground_onto.decide import eval3, eval_formula, decide, concept_formula, is_unate
from ground_onto.exact_sat import exact_value
from ground_onto.compiler import Compiler
from ground_onto.certificate import make_certificate, verify, ontology_hash
from ground_onto import verify_z3 as Z

FAIL_LOG = os.path.join(os.path.dirname(__file__), "failing_examples_v3.jsonl")
def _log_fail(kind, **kw):
    with open(FAIL_LOG, "a") as fh: fh.write(json.dumps({"kind": kind, **kw}, default=str) + "\n")

def _vars(f, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.add(f["leaf"])
    elif k == "missing": acc.add("?" + f["missing"])
    elif k == "not": _vars(f["not"], acc)
    else: [_vars(x, acc) for x in f[k]]
    return acc

def brute(f, dec):
    names = sorted(_vars(f)); und = [n for n in names if n.startswith("?") or dec.get(n, U) == U]
    seen = set()
    for bits in itertools.product((True, False), repeat=len(und)):
        tot = {n: (dec[n] == T) for n in names if n not in und}; tot.update(zip(und, bits)); seen.add(Z.evaluate(f, tot))
        if len(seen) == 2: return U
    return T if seen == {True} else F

def z3_oracle(f, dec):
    kb = {n: (v == T) for n, v in dec.items() if v in (T, F)}
    if Z.entailed(f, kb): return T
    if Z.refuted(f, kb): return F
    return U

def rand_formula(rng, names, depth, p_missing=0.0):
    if depth == 0 or rng.random() < 0.25:
        if p_missing and rng.random() < p_missing: return {"missing": rng.choice(["ext1", "ext2", "ext3"])}
        return {"leaf": rng.choice(names)}
    r = rng.random()
    if r < 0.2: return {"not": rand_formula(rng, names, depth - 1, p_missing)}
    k = "and" if r < 0.6 else "or"
    return {k: [rand_formula(rng, names, depth - 1, p_missing) for _ in range(rng.randint(2, 4))]}

# ---------------- Phase 1.2: exact evaluator ----------------
def test_tautology_17_variables():
    f = {"and": [{"or": [{"leaf": f"c{i}"}, {"not": {"leaf": f"c{i}"}}]} for i in range(17)]}
    assert eval3(f, {}, "exact") == T and eval3(f, {}, "kleene") == U and eval3(f, {}, "v2") == U   # V2 failure case, fixed

def test_contradictions_with_repeated_variables():
    for n in (1, 5, 20, 40):
        f = {"and": [{"leaf": "a"}, {"not": {"leaf": "a"}}] + [{"or": [{"leaf": f"d{i}"}, {"leaf": f"e{i}"}]} for i in range(n)]}
        assert eval3(f, {}, "exact") == F
        g = {"or": [{"leaf": "a"}, {"not": {"leaf": "a"}}, {"and": [{"leaf": f"d{i}"} for i in range(n)]}]}
        assert eval3(g, {}, "exact") == T

def test_double_negation_and_nesting():
    f = {"not": {"not": {"and": [{"leaf": "a"}, {"or": [{"leaf": "b"}, {"not": {"leaf": "c"}}]}]}}}
    for da, db, dc in itertools.product((T, F, U), repeat=3):
        dec = {"a": da, "b": db, "c": dc}; assert eval3(f, dec, "exact") == brute(f, dec)

def test_exact_vs_bruteforce_small_random():
    rng = random.Random(20261014)
    for it in range(1500):
        names = [f"x{i}" for i in range(rng.randint(2, 9))]
        f = rand_formula(rng, names, rng.randint(1, 5), p_missing=0.15)
        dec = {n: rng.choice((T, F, U, U)) for n in names}
        got, ref = eval3(f, dec, "exact"), brute(f, dec)
        if got != ref: _log_fail("exact_vs_brute", seed=20261014, it=it, f=f, dec=dec, got=got, ref=ref)
        assert got == ref

def test_exact_vs_z3_large_nonunate():
    """beyond the former 16-leaf cap: 17-40 undetermined variables, non-unate formulas"""
    rng = random.Random(7); checked = 0
    while checked < 120:
        names = [f"y{i}" for i in range(rng.randint(17, 40))]
        f = {"and": [rand_formula(rng, names, 3) for _ in range(rng.randint(3, 8))]}
        if is_unate(f): continue
        dec = {n: (U if rng.random() < 0.7 else rng.choice((T, F))) for n in names}
        if len([n for n in _vars(f) if dec.get(n, U) == U]) <= 16: continue
        got, ref = eval3(f, dec, "exact"), z3_oracle(f, dec)
        if got != ref: _log_fail("exact_vs_z3", seed=7, f=f, dec=dec, got=got, ref=ref)
        assert got == ref; checked += 1

def test_unate_shortcut_matches_exact():
    rng = random.Random(11)
    for _ in range(400):
        names = [f"u{i}" for i in range(rng.randint(2, 25))]
        f = {"or": [{"and": [{"leaf": rng.choice(names)} for _ in range(rng.randint(1, 3))]} for _ in range(rng.randint(1, 6))]}
        dec = {n: rng.choice((T, F, U)) for n in names}
        assert eval_formula(f, dec) == z3_oracle(f, dec)          # unate: Kleene is exact (P8c)

def test_mixed_known_false_unknown_assignments():
    f = {"and": [{"or": [{"leaf": "a"}, {"leaf": "b"}]}, {"not": {"and": [{"leaf": "a"}, {"leaf": "c"}]}}]}
    for vals in itertools.product((T, F, U), repeat=3):
        dec = dict(zip("abc", vals)); assert eval3(f, dec, "exact") == brute(f, dec)

def test_shared_variables_across_nested_scene_definitions():
    V = ["a", "b", "c"]
    tbox = {"s1": {"formula": {"or": [{"has": "a"}, {"not": {"has": "b"}}]}},
            "s2": {"formula": {"and": [{"scene": "s1"}, {"has": "b"}, {"not": {"has": "a"}}]}}}   # s2 = (a or not b) and b and not a = false
    C = Compiler(tbox, V)
    for dec in ({}, {"c": T}, {"a": U, "b": U}):
        assert decide(C, "s2", dec)[0] == "NO"                     # repeated a, b across the nested definition share one variable

def test_missing_external_operands_and_partial_definitions():
    V = ["a", "b"]
    tbox = {"P": {"rules": [{"type": "union", "of": ["a", "extThing"]}]},
            "S": {"formula": {"and": [{"has": "b"}, {"not": {"has": "P"}}]}}}
    C = Compiler(tbox, V)
    assert C.R["P"].status == "partial"
    assert decide(C, "P", {"a": F, "b": F})[0] == "UNKNOWN"         # never NO for a partial concept without a positive witness
    assert decide(C, "P", {"a": T})[0] == "YES"
    assert decide(C, "S", {"b": F, "a": U})[0] == "NO"              # determinate despite the unknown external operand
    assert decide(C, "S", {"b": T, "a": F})[0] == "UNKNOWN"
    assert decide(C, "S", {"b": T, "a": T})[0] == "NO"

def test_cyclic_and_unsupported_definitions_are_rejected():
    V = ["a"]
    for tbox in ({"x": {"rules": [{"type": "union", "of": ["y"]}]}, "y": {"rules": [{"type": "union", "of": ["x"]}]}},
                 {"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "attribute", "of": ["red"]}]}},
                 {"x": {"formula": {"and": []}}}):
        C = Compiler(tbox, V); assert decide(C, "x", {"a": T})[0] == "REJECTED"

def test_edits_introducing_new_dependencies():
    V = ["a", "b", "c"]
    tbox = {"Q": {"rules": [{"type": "union", "of": ["a", "R"]}]}, "R": {"rules": [{"type": "union", "of": ["b"]}]}}
    C = Compiler(copy.deepcopy(tbox), V)
    C.apply({"op": "set", "concept": "R", "definition": {"rules": [{"type": "union", "of": ["b", "N"]}]}})          # N: new, undefined -> partial
    C.apply({"op": "set", "concept": "N", "definition": {"rules": [{"type": "union", "of": ["c"]}]}})               # N defined -> new dependency
    full = Compiler({"Q": {"rules": [{"type": "union", "of": ["a", "R"]}]}, "R": {"rules": [{"type": "union", "of": ["b", "N"]}]},
                     "N": {"rules": [{"type": "union", "of": ["c"]}]}}, V)
    assert C.R == full.R
    assert decide(C, "Q", {"a": F, "b": F, "c": T})[0] == "YES" and decide(C, "Q", {"a": F, "b": F, "c": F})[0] == "NO"

def test_sequential_equals_exhaustive_beyond_cap():
    rng = random.Random(3)
    V = [f"l{i}" for i in range(30)]
    for _ in range(40):
        fm = {"and": [{"or": [{"has": rng.choice(V)}, {"not": {"has": rng.choice(V)}}]} for _ in range(rng.randint(9, 15))]}
        C = Compiler({"S": {"formula": fm}}, V); dec = {c: rng.choice((T, F, U, U, U)) for c in V}
        a1 = decide(C, "S", dec)[0]; a2 = decide(C, "S", dec, sequential=True, order=lambda x: rng.random())[0]
        assert a1 == a2

# ---------------- Phase 2.3: certificates ----------------
def _setup():
    V = [f"c{i}" for i in range(24)]
    tbox = {"Obj": {"rules": [{"type": "union", "of": ["c0", "c1", "Sub"]}]}, "Sub": {"rules": [{"type": "union", "of": ["c2", "c3"]}]},
            "Part": {"rules": [{"type": "union", "of": ["c4", "extX"]}]},
            "Big": {"formula": {"and": [{"or": [{"has": f"c{i}"}, {"not": {"has": f"c{i}"}}]} for i in range(5, 23)] + [{"has": "Obj"}]}},
            "Rep": {"formula": {"and": [{"has": "c0"}, {"not": {"has": "c0"}}, {"has": "c5"}]}}}
    return V, tbox, Compiler(copy.deepcopy(tbox), V)

def _dec_scores(V, rng, band=(0.3, 0.6)):
    sc = {c: rng.random() for c in V}; dec = {c: (T if sc[c] > band[1] else F if sc[c] <= band[0] else U) for c in V}
    return sc, dec

def test_certificates_valid_and_tamper_rejected():
    rng = random.Random(99); V, tbox, C = _setup(); band = (0.3, 0.6); counts = {"YES": 0, "NO": 0, "UNKNOWN": 0}
    for _ in range(60):
        sc, dec = _dec_scores(V, rng, band)
        for q in ("Obj", "Part", "Big", "Rep"):
            cert = make_certificate(C, q, dec, scores=sc, band=band)
            assert cert["answer"] in ("YES", "NO", "UNKNOWN") and verify(cert, tbox, V, dec, scores=sc, band=band), (q, cert)
            assert cert["answer"] == decide(C, q, dec)[0]
            counts[cert["answer"]] += 1
            if cert["answer"] in ("YES", "NO") and cert["witness"]:
                w = cert["witness"][0]
                d2 = dict(dec); d2[w["leaf"]] = F if w["value"] == T else T; assert not verify(cert, tbox, V, d2, scores=sc)     # tampered decision
                s2 = dict(sc); s2[w["leaf"]] = (band[0] + band[1]) / 2; assert not verify(cert, tbox, V, dec, scores=s2)        # tampered probability
                c2 = copy.deepcopy(cert); c2["witness"][0]["threshold"] = [0.0, 0.01]; assert not verify(c2, tbox, V, dec, scores=sc, band=band)  # tampered threshold
                c3 = copy.deepcopy(cert); del c3["witness"][0]["score"]; assert not verify(c3, tbox, V, dec, scores=sc)            # missing evidence
                c4 = copy.deepcopy(cert); c4["witness"] = c4["witness"][1:]
                if c4["witness"] != cert["witness"]: assert not verify(c4, tbox, V, dec, scores=sc)                                # incomplete witness
            if cert["answer"] == "UNKNOWN":
                c5 = copy.deepcopy(cert); c5["completion_true"], c5["completion_false"] = cert["completion_false"], cert["completion_true"]
                assert not verify(c5, tbox, V, dec, scores=sc)                                                                     # swapped completions
            t2 = copy.deepcopy(tbox); t2["Sub"] = {"rules": [{"type": "union", "of": ["c2"]}]}
            if q in ("Obj", "Big"): assert not verify(cert, t2, V, dec, scores=sc)                                                  # a definition in the closure changed
            else: assert verify(cert, t2, V, dec, scores=sc, band=band)                                                             # edit outside the closure
            c6 = copy.deepcopy(cert); c6["formula_vars"] = cert["formula_vars"][:-1]; assert not verify(c6, tbox, V, dec, scores=sc)  # compiled leaf set changed
            c7 = copy.deepcopy(cert); c7["answer"] = "YES" if cert["answer"] != "YES" else "NO"
            assert not verify(c7, tbox, V, dec, scores=sc)                                                                           # answer flipped
    assert all(v > 0 for v in counts.values()), counts

def test_malformed_certificates_rejected():
    V, tbox, C = _setup(); rng = random.Random(5); sc, dec = _dec_scores(V, rng)
    cert = make_certificate(C, "Obj", dec, scores=sc, band=(0.3, 0.6))
    for bad in ({**cert, "closure_version": "0" * 16}, {**cert, "concept": "Nope"}, {**cert, "answer": "ERROR"}):
        try: ok = verify(bad, tbox, V, dec, scores=sc)
        except Exception: ok = False
        assert not ok

def test_stale_certificate_after_edit_with_cached_evidence():
    V, tbox, C = _setup(); rng = random.Random(8); sc, dec = _dec_scores(V, rng)
    cert = make_certificate(C, "Obj", dec, scores=sc, band=(0.3, 0.6))
    C.apply({"op": "set", "concept": "Sub", "definition": {"rules": [{"type": "union", "of": ["c2", "c3", "c9"]}]}})
    t2 = copy.deepcopy(tbox); t2["Sub"] = {"rules": [{"type": "union", "of": ["c2", "c3", "c9"]}]}
    assert not verify(cert, t2, V, dec, scores=sc)                                                     # stale certificate is detected
    new = make_certificate(C, "Obj", dec, scores=sc, band=(0.3, 0.6)); assert verify(new, t2, V, dec, scores=sc)   # same cached evidence, new version
    cp = make_certificate(Compiler(copy.deepcopy(tbox), V), "Part", dec, scores=sc, band=(0.3, 0.6))
    assert verify(cp, t2, V, dec, scores=sc)                                                           # unrelated edit: certificate stays valid
    t3 = copy.deepcopy(tbox); t3["extX"] = {"rules": [{"type": "union", "of": ["c7"]}]}                  # a missing operand becomes defined
    assert not verify(cp, t3, V, dec, scores=sc)

def test_large_nonunate_unknown_certificate_has_real_completions():
    V, tbox, C = _setup(); dec = {c: U for c in V}; dec["c0"] = T
    cert = make_certificate(C, "Big", dec)
    assert cert["answer"] == "YES" and verify(cert, tbox, V, dec)                                       # tautological conjuncts + Obj witness
    dec2 = {c: U for c in V}; cert2 = make_certificate(C, "Big", dec2)
    assert cert2["answer"] == "UNKNOWN" and verify(cert2, tbox, V, dec2)
    assert len(cert2["undetermined"]) > 16                                                               # beyond the former enumeration cap

def test_exact_equivalence_beyond_sampling():
    """formulas over 30 variables that differ on exactly one assignment: the V2 sampling check is very unlikely to see the difference,
    the exact check must."""
    from ground_onto.exact_sat import equivalent
    names = [f"v{i}" for i in range(30)]
    f = {"or": [{"leaf": n} for n in names]}
    g = {"and": [f, {"not": {"and": [{"not": {"leaf": n}} for n in names[:-1]] + [{"leaf": names[-1]}]}}]}   # f minus one satisfying assignment
    assert not equivalent(f, g) and equivalent(f, {"or": list(reversed(f["or"]))})
    rng = random.Random(4)
    for _ in range(300):
        nm = [f"w{i}" for i in range(rng.randint(2, 8))]; a = rand_formula(rng, nm, 3); b = rand_formula(rng, nm, 3)
        tot_eq = all(Z.evaluate(a, dict(zip(nm, bits))) == Z.evaluate(b, dict(zip(nm, bits))) for bits in itertools.product((True, False), repeat=len(nm)))
        assert equivalent(a, b) == tot_eq

def test_acquisition_early_stop_is_exact_and_proof_choice_exists():
    """Theorem 2 / Lemma 3 (V3_FORMAL_VERIFICATION.md): every acquisition policy that stops when the exact value is determinate returns the
    full-evidence value; whenever the value is U, the SAT models of f and not-f differ on an undetermined variable."""
    rng = random.Random(2026)
    for it in range(400):
        names = [f"z{i}" for i in range(rng.randint(2, 20))]
        f = rand_formula(rng, names, rng.randint(1, 5), p_missing=0.1); g = f
        full = {n: rng.choice((T, F, U)) for n in names}; ref = eval3(f, full, "exact")
        for strat in ("prevalence", "random", "proof"):
            order = rng.sample(names, len(names)); acq = {}
            st = lambda: {c: acq.get(c, U) for c in names}
            v = eval3(f, st(), "exact")
            while v == U and len(acq) < len(names):
                if strat == "proof":
                    from ground_onto.decide import _miss_leaf
                    gg = _miss_leaf(f); _, mt, mf = exact_value(gg, st(), want_models=True)
                    und = [c for c in _vars(gg) if st().get(c, U) == U]
                    assert any(mt[c] != mf[c] for c in und)                                   # Lemma 3
                    diff = [c for c in names if c not in acq and mt.get(c) != mf.get(c)]
                    nxt = diff[0] if diff else next(c for c in order if c not in acq)
                else: nxt = next(c for c in order if c not in acq)
                acq[nxt] = full[nxt]; v = eval3(f, st(), "exact")
            assert v == ref, (it, strat)                                                     # Theorem 2

def test_unknown_certificate_is_self_contained():
    """(review round 1) an UNKNOWN certificate must list every determined decision of the formula; tampering with or deleting those records is
    rejected even when no evidence store (scores) is passed to the verifier."""
    V = [f"c{i}" for i in range(6)]
    tbox = {"S": {"formula": {"or": [{"and": [{"has": "c0"}, {"not": {"has": "c1"}}]}, {"and": [{"has": "c2"}, {"has": "c3"}]}]}, "scene": True}}
    C = Compiler(tbox, V); dec = {c: U for c in V}; dec["c0"] = T; dec["c3"] = F
    cert = make_certificate(C, "S", dec); assert cert["answer"] == "UNKNOWN" and verify(cert, tbox, V, dec)
    bad = copy.deepcopy(cert); bad["known"][0]["value"] = F if bad["known"][0]["value"] == T else T
    assert not verify(bad, tbox, V, dec)
    bad = copy.deepcopy(cert); del bad["known"]; assert not verify(bad, tbox, V, dec)
    bad = copy.deepcopy(cert); bad["known"] = bad["known"][1:]; assert not verify(bad, tbox, V, dec)
    bad = copy.deepcopy(cert); bad["known"].append(dict(bad["known"][0])); assert not verify(bad, tbox, V, dec)

def test_verifier_closure_hash_is_independent_and_agrees():
    """the verifier's own closure traversal yields the same hash as the producer's on random ontologies, and changes exactly when a
    definition inside the closure changes."""
    from ground_onto.certificate import closure_hash, _v_closure_hash
    rng = random.Random(11); V = [f"c{i}" for i in range(10)]
    for _ in range(200):
        tbox = {}
        for j in range(6):
            ops = rng.sample(V + [f"O{k}" for k in range(j)] + ["ext"], rng.randint(1, 3)); tbox[f"O{j}"] = {"rules": [{"type": "union", "of": ops}]}
        tbox["S"] = {"formula": {"and": [{"has": "O5"}, {"not": {"has": rng.choice(["O1", "O2", "c3"])}}]}, "scene": True}
        for q in tbox: assert closure_hash(tbox, q) == _v_closure_hash(tbox, q)
        out = [n for n in tbox if n != "S" and n not in __import__("ground_onto.certificate", fromlist=["_v_closure_names"])._v_closure_names(tbox, "S")]
        if out:
            t2 = copy.deepcopy(tbox); t2[out[0]]["rules"][0]["of"].append("c9"); assert _v_closure_hash(t2, "S") == _v_closure_hash(tbox, "S")
        t3 = copy.deepcopy(tbox); t3["O5"]["rules"][0]["of"].append("c9"); assert _v_closure_hash(t3, "S") != _v_closure_hash(tbox, "S")
