"""Semantic stress suite for the frozen GROUND-ONTO V3 exact evaluator and compiler (ACL revision audit, Agent B).

Code under audit (read-only): /home/tahirahmad/GROUND_project/GROUND_V3/code/ground_onto/{semantics,compiler,decide,exact_sat,certificate,verify_z3}.py
Oracles written here, sharing no code with the implementation:
  * `bf_value`  brute-force supervaluation by enumerating every completion with a Python-expression evaluator (<= ~20 undetermined variables);
  * `z3_value`  an independent Z3 encoding (own translation, not verify_z3.py) for larger formulas;
  * `raw_expand` an independent expansion of raw scene/object definitions (no compiler.py code) for deep compositions.
Known defects are recorded as @pytest.mark.xfail(strict=True) tests whose body is the minimal reproduction; the audit report lists them.
Run: python3 -m pytest /home/tahirahmad/GROUND_project/GROUND_V5_ACL_Revision/tests/test_stress_semantics.py -q -s   (-s prints the timing table)."""
import itertools, random, sys, time, json
import pytest
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code")
import z3
from ground_onto.semantics import T, F, U
from ground_onto import exact_sat, decide as D
from ground_onto.decide import eval3, eval_formula, decide, concept_formula, is_unate, _miss_leaf
from ground_onto.exact_sat import exact_value, ExactSolverLimit
from ground_onto.compiler import Compiler
from ground_onto.certificate import make_certificate, verify

# ----------------------------------------------------------------------------- independent oracles
def var_names(f, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.add(f["leaf"])
    elif k == "missing": acc.add("?" + f["missing"])
    elif k == "not": var_names(f["not"], acc)
    else: [var_names(x, acc) for x in f[k]]
    return acc

def to_pyexpr(f, env):
    """formula -> Python boolean expression string over env[name] (Python's own and/or/not are the two-valued oracle)."""
    k = next(iter(f))
    if k == "leaf": return env[f["leaf"]]
    if k == "missing": return env["?" + f["missing"]]
    if k == "not": return "(not %s)" % to_pyexpr(f["not"], env)
    op = " and " if k == "and" else " or "
    return "(" + op.join(to_pyexpr(x, env) for x in f[k]) + ")"

def bf_value(f, dec, max_und=22):
    """brute-force supervaluation value: T iff every completion satisfies f, F iff none does, U otherwise."""
    names = sorted(var_names(f)); env = {n: f"v[{i}]" for i, n in enumerate(names)}
    fn = eval("lambda v: " + to_pyexpr(f, env))
    und = [i for i, n in enumerate(names) if n.startswith("?") or dec.get(n, U) == U]
    assert len(und) <= max_und, "brute force limited to %d undetermined variables" % max_und
    base = [None] * len(names)
    for i, n in enumerate(names):
        if i not in und: base[i] = (dec[n] == T)
    seen = set()
    for bits in itertools.product((True, False), repeat=len(und)):
        v = list(base)
        for i, b in zip(und, bits): v[i] = b
        seen.add(bool(fn(v)))
        if len(seen) == 2: return U
    return T if seen == {True} else F

def _z3expr(f, env):
    k = next(iter(f))
    if k in ("leaf", "missing"):
        n = f["leaf"] if k == "leaf" else "?" + f["missing"]
        if n not in env: env[n] = z3.Bool("v_" + n)
        return env[n]
    if k == "not": return z3.Not(_z3expr(f["not"], env))
    kids = [_z3expr(x, env) for x in f[k]]
    return z3.And(kids) if k == "and" else z3.Or(kids)

def z3_value(f, dec):
    """independent Z3 oracle: val = T iff (not f) & fixed is unsat; F iff f & fixed is unsat."""
    env = {}; e = _z3expr(f, env)
    fixed = [env[n] if dec[n] == T else z3.Not(env[n]) for n in env if not n.startswith("?") and dec.get(n, U) in (T, F)]
    def sat(expr):
        s = z3.Solver(); s.add(expr); s.add(*fixed); r = s.check(); assert r != z3.unknown; return r == z3.sat
    can_true, can_false = sat(e), sat(z3.Not(e))
    assert can_true or can_false
    return T if not can_false else F if not can_true else U

def raw_expand(tbox, V, q, stack=()):
    """independent expansion of raw definitions into a leaf-level formula (object concepts -> OR of leaves/externals with edits; scenes by substitution)."""
    if q in V: return {"leaf": q}
    if q not in tbox: return {"missing": q}
    assert q not in stack, "cycle"
    d = tbox[q]
    if "formula" in d:
        def ex(p):
            k = next(iter(p))
            if k == "has": return raw_expand(tbox, V, p["has"], stack + (q,))
            if k == "scene": return raw_expand(tbox, V, p["scene"], stack + (q,))
            if k == "not": return {"not": ex(p["not"])}
            return {k: [ex(x) for x in p[k]]}
        return ex(d["formula"])
    rem = {x for r in d["rules"] if r["type"] == "remove" for x in r["of"]}; add = {x for r in d["rules"] if r["type"] == "add" for x in r["of"]}
    leaves, ext = set(), set()
    def collect(o, st):
        if o in V: leaves.add(o); return
        if o not in tbox: ext.add(o); return
        assert o not in st
        dd = tbox[o]; rr = {x for r in dd["rules"] if r["type"] == "remove" for x in r["of"]}; aa = {x for r in dd["rules"] if r["type"] == "add" for x in r["of"]}
        sub_leaves, sub_ext = set(), set()
        for r in dd["rules"]:
            if r["type"] == "union":
                for oo in r["of"]:
                    g = raw_expand(tbox, V, oo, st + (o,))
                    for n in var_names(g): (sub_ext if n.startswith("?") else sub_leaves).add(n.lstrip("?"))
        leaves.update((sub_leaves - rr) | aa); ext.update(sub_ext)
    for r in d["rules"]:
        if r["type"] == "union":
            for o in r["of"]: collect(o, stack + (q,))
    return {"or": [{"leaf": c} for c in sorted((leaves - rem) | add)] + [{"missing": m} for m in sorted(ext)]}

def rand_formula(rng, names, depth, p_missing=0.0, p_not=0.25, exts=("e1", "e2", "e3")):
    if depth == 0 or rng.random() < 0.2:
        if p_missing and rng.random() < p_missing: return {"missing": rng.choice(exts)}
        return {"leaf": rng.choice(names)}
    r = rng.random()
    if r < p_not: return {"not": rand_formula(rng, names, depth - 1, p_missing, p_not, exts)}
    k = "and" if r < (1 + p_not) / 2 else "or"
    return {k: [rand_formula(rng, names, depth - 1, p_missing, p_not, exts) for _ in range(rng.randint(2, 4))]}

def nonunate_formula(rng, names, depth=3, k=4, p_missing=0.0):
    """random formula guaranteed non-unate (some variable in both polarities)."""
    while True:
        f = {"and": [rand_formula(rng, names, depth, p_missing) for _ in range(rng.randint(2, k))]}
        if not is_unate(_miss_leaf(f)): return f

def php(n):
    """pigeonhole principle PHP(n+1 -> n) as a leaf-level formula: unsatisfiable, resolution-hard (exponential in n for CDCL without symmetry reasoning)."""
    P, H = range(n + 1), range(n)
    v = lambda i, h: {"leaf": f"p{i}_{h}"}
    return {"and": [{"or": [v(i, h) for h in H]} for i in P] + [{"not": {"and": [v(i, h), v(j, h)]}} for h in H for i in P for j in P if i < j]}

# ----------------------------------------------------------------------------- tautologies and contradictions
@pytest.mark.parametrize("n", [1, 2, 16, 17, 25, 40])
def test_tautology_x_or_not_x_over_leaves(n):
    f = {"and": [{"or": [{"leaf": f"x{i}"}, {"not": {"leaf": f"x{i}"}}]} for i in range(n)]}
    assert eval3(f, {}, "exact") == T
    assert eval3(f, {}, "kleene") == U                                     # Kleene is incomplete here (Prop. incomplete)
    assert eval3(f, {}, "v2") == (T if n <= 16 else U)                     # the V2 cap: UNKNOWN beyond 16 undetermined variables
    if n <= 20: assert bf_value(f, {}) == T
    assert z3_value(f, {}) == T
    rng = random.Random(n)
    dec = {f"x{i}": rng.choice((T, F, U)) for i in range(n)}
    assert eval3(f, dec, "exact") == T                                     # any evidence, consistent or not with anything, cannot break a tautology

@pytest.mark.parametrize("n", [1, 3, 17, 30])
def test_tautology_over_external_names(n):
    """x_m or not x_m over unresolved external names (never observable) is still T: externals are free variables, not 'absent'."""
    f = {"and": [{"or": [{"missing": f"ext{i}"}, {"not": {"missing": f"ext{i}"}}]} for i in range(n)]}
    assert eval3(f, {}, "exact") == T and eval3(f, {}, "kleene") == U
    assert z3_value(f, {}) == T
    V = ["a"]; tbox = {"S": {"formula": {"and": [{"or": [{"has": f"ext{i}"}, {"not": {"has": f"ext{i}"}}]} for i in range(n)]}}}
    C = Compiler(tbox, V); assert C.R["S"].status == "partial"
    assert decide(C, "S", {})[0] == "YES"                                  # a partial scene concept can still be determinate

def test_mixed_tautology_leaf_and_external_same_name_are_distinct_variables():
    """leaf 'a' and external 'a' cannot coexist (V takes precedence), but leaf 'a' and external named '?a' are different variables by construction."""
    f = {"or": [{"leaf": "a"}, {"not": {"missing": "a"}}]}                 # a or not ?a : not a tautology (two variables)
    assert eval3(f, {}, "exact") == U and bf_value(f, {}) == U
    assert eval3(f, {"a": T}, "exact") == T and eval3(f, {"a": F}, "exact") == U

@pytest.mark.parametrize("n", [1, 2, 17, 33])
def test_contradiction_x_and_not_x(n):
    f = {"or": [{"and": [{"leaf": f"x{i}"}, {"not": {"leaf": f"x{i}"}}]} for i in range(n)]}
    assert eval3(f, {}, "exact") == F and eval3(f, {}, "kleene") == U
    assert z3_value(f, {}) == F
    g = {"or": [{"and": [{"missing": f"m{i}"}, {"not": {"missing": f"m{i}"}}]} for i in range(n)]}
    assert eval3(g, {}, "exact") == F                                      # contradiction over externals is F, not UNKNOWN
    h = {"and": [{"leaf": "z"}, {"not": {"leaf": "z"}}, {"or": [{"leaf": f"y{i}"} for i in range(n)]}]}
    for dec in ({}, {"z": T}, {"z": F}, {f"y{i}": T for i in range(n)}):
        assert eval3(h, dec, "exact") == F

def test_contradiction_inside_compiled_scene_with_shared_variable():
    V = ["a", "b"]
    tbox = {"P": {"rules": [{"type": "union", "of": ["a", "b"]}]},
            "S1": {"formula": {"has": "P"}},
            "S2": {"formula": {"and": [{"scene": "S1"}, {"not": {"has": "a"}}, {"not": {"has": "b"}}]}}}   # (a or b) and not a and not b
    C = Compiler(tbox, V)
    for dec in ({}, {"a": U, "b": U}, {"a": T}, {"b": F}):
        assert decide(C, "S2", dec)[0] == "NO"

# ----------------------------------------------------------------------------- repeated variables / nested negations / non-unate
def test_repeated_variables_random_vs_bruteforce():
    rng = random.Random(1001); n_non_unate = 0
    for _ in range(600):
        names = [f"r{i}" for i in range(rng.randint(1, 4))]                 # few names, deep formula -> heavy repetition
        f = rand_formula(rng, names, rng.randint(2, 5), p_missing=0.2, exts=("m1", "m2"))
        dec = {n: rng.choice((T, F, U, U)) for n in names}
        assert eval3(f, dec, "exact") == bf_value(f, dec), (f, dec)
        n_non_unate += not is_unate(_miss_leaf(f))
    assert n_non_unate > 100

@pytest.mark.parametrize("depth", [3, 4, 5, 7, 10])
def test_nested_negations(depth):
    rng = random.Random(depth)
    core = {"and": [{"or": [{"leaf": "a"}, {"not": {"leaf": "b"}}]}, {"or": [{"leaf": "b"}, {"not": {"leaf": "a"}}, {"missing": "m"}]}]}
    f = core
    for _ in range(depth): f = {"not": f}
    for vals in itertools.product((T, F, U), repeat=2):
        dec = dict(zip("ab", vals)); assert eval3(f, dec, "exact") == bf_value(f, dec) == z3_value(f, dec)
    # negations interleaved with connectives, 3+ levels, through the compiler
    V = ["a", "b", "c"]
    tbox = {"S0": {"formula": {"not": {"not": {"not": {"has": "a"}}}}},                                     # = not a
            "S1": {"formula": {"not": {"and": [{"not": {"scene": "S0"}}, {"not": {"not": {"has": "b"}}}]}}},  # = not (a and b) = not a or not b
            "S2": {"formula": {"not": {"or": [{"not": {"scene": "S1"}}, {"not": {"not": {"not": {"has": "c"}}}}]}}}}  # = S1 and c
    C = Compiler(tbox, V); f2 = concept_formula(C, "S2")
    for vals in itertools.product((T, F, U), repeat=3):
        dec = dict(zip("abc", vals)); ans = decide(C, "S2", dec)[0]
        assert ans == {T: "YES", F: "NO", U: "UNKNOWN"}[bf_value(f2, dec)]
        assert bf_value(f2, dec) == bf_value({"and": [{"or": [{"not": {"leaf": "a"}}, {"not": {"leaf": "b"}}]}, {"leaf": "c"}]}, dec)

def test_nonunate_random_vs_bruteforce_up_to_20_undetermined():
    rng = random.Random(2026); sizes = []
    for it in range(500):
        names = [f"n{i}" for i in range(rng.randint(3, 12))]
        f = nonunate_formula(rng, names, depth=rng.randint(2, 4), p_missing=0.15)
        dec = {n: rng.choice((T, F, U, U)) for n in names}
        assert eval3(f, dec, "exact") == bf_value(f, dec), (it, f, dec)
    for und in (17, 18, 19, 20):                                                     # beyond the V2 cap, still brute-forceable
        names = [f"n{i}" for i in range(und)]
        f = nonunate_formula(rng, names, depth=3, k=6)
        dec = {n: U for n in names}
        got, ref = eval3(f, dec, "exact"), bf_value(f, dec)
        assert got == ref; sizes.append((und, got))
    assert len(sizes) == 4

def test_exact_is_total_and_kleene_sound_on_random_formulas():
    """Kleene determinate => exact equal (soundness); exact never raises on well-formed input; exact(T/F) agrees with every completion."""
    rng = random.Random(77)
    for _ in range(400):
        names = [f"s{i}" for i in range(rng.randint(2, 10))]
        f = rand_formula(rng, names, rng.randint(1, 5), p_missing=0.2)
        dec = {n: rng.choice((T, F, U)) for n in names}
        k, e = eval3(f, dec, "kleene"), eval3(f, dec, "exact")
        assert e in (T, F, U)
        if k != U: assert k == e

# ----------------------------------------------------------------------------- incomplete definitions / shared externals
def test_incomplete_category_definitions_external_names():
    V = ["a", "b", "c"]
    tbox = {"P": {"rules": [{"type": "union", "of": ["a", "unknownThing"]}]},
            "Q": {"rules": [{"type": "union", "of": ["P", "b"]}]},                       # external propagates upward
            "R": {"rules": [{"type": "union", "of": ["c"]}]},
            "S": {"formula": {"and": [{"has": "Q"}, {"not": {"has": "R"}}]}}}
    C = Compiler(tbox, V)
    assert C.R["P"].status == "partial" and C.R["Q"].status == "partial" and C.R["R"].status == "ok" and C.R["S"].status == "partial"
    assert C.R["Q"].missing == frozenset({"unknownThing"})
    assert decide(C, "P", {"a": F})[0] == "UNKNOWN" and decide(C, "P", {"a": T})[0] == "YES"      # never NO (Prop. partial)
    for dec in ({"a": F, "b": F, "c": F}, {"a": F, "b": F, "c": T}):
        assert decide(C, "Q", dec)[0] == "UNKNOWN"
    assert decide(C, "S", {"a": F, "b": F, "c": T})[0] == "NO"                                      # determinate despite the external
    assert decide(C, "S", {"a": T, "b": F, "c": F})[0] == "YES"
    assert decide(C, "S", {"a": F, "b": F, "c": F})[0] == "UNKNOWN"
    f = concept_formula(C, "S"); assert f == raw_expand(tbox, V, "S") or bf_value(f, {}) == bf_value(raw_expand(tbox, V, "S"), {})

def test_shared_unresolved_external_is_one_variable_across_concepts():
    V = ["a", "b"]
    tbox = {"P": {"rules": [{"type": "union", "of": ["a", "ext"]}]},
            "Q": {"rules": [{"type": "union", "of": ["b", "ext"]}]},
            "S_and": {"formula": {"and": [{"has": "P"}, {"not": {"has": "Q"}}]}},     # (a or ext) and not (b or ext) = a and not b and not ext
            "S_taut": {"formula": {"or": [{"not": {"has": "P"}}, {"has": "Q"}, {"has": "a"}]}},   # not(a or ext) or (b or ext) or a = T (only with ONE ext variable)
            "S_eq": {"formula": {"or": [{"and": [{"has": "P"}, {"has": "Q"}]}, {"and": [{"not": {"has": "P"}}, {"not": {"has": "Q"}}]}]}}}
    C = Compiler(tbox, V)
    assert decide(C, "S_and", {"a": T, "b": F})[0] == "UNKNOWN"             # ext present -> Q present -> NO; ext absent -> YES
    assert decide(C, "S_and", {"a": F})[0] == "NO"
    assert decide(C, "S_taut", {})[0] == "YES"                                 # determinate only because ext is ONE variable in both concepts
    assert eval3(concept_formula(C, "S_taut"), {}, "kleene") == U
    assert decide(C, "S_eq", {"a": F, "b": F})[0] == "YES"                     # ext shared: (ext and ext) or (not ext and not ext) = T
    assert decide(C, "S_eq", {"a": T, "b": F})[0] == "UNKNOWN"
    # the external appears in several concepts' missing sets and in the closure of each
    assert C.R["P"].missing == C.R["Q"].missing == frozenset({"ext"})

def test_shared_external_with_remove_edit_is_modelled_as_the_same_proposition():
    """Documented modelling limitation (not asserted as a bug): 'remove' edits act on leaves only; the external name keeps ONE variable, so
    has(ext \\ {a}) and has(ext) are the same proposition in the formula. The compiled answer below is NO; under a reading in which ext may
    contain a-objects, 'has(Q) and not has(P)' with only an a present would be satisfiable. The paper's A0/fresh-external interpretation makes
    externals disjoint from leaves, under which NO is correct. Recorded for the methodology note."""
    V = ["a", "b"]
    tbox = {"P": {"rules": [{"type": "union", "of": ["ext"]}, {"type": "remove", "of": ["a"]}]}, "Q": {"rules": [{"type": "union", "of": ["ext"]}]},
            "S": {"formula": {"and": [{"has": "Q"}, {"not": {"has": "P"}}]}}}
    C = Compiler(tbox, V)
    assert concept_formula(C, "P") == {"or": [{"missing": "ext"}]} and concept_formula(C, "Q") == {"or": [{"missing": "ext"}]}
    assert decide(C, "S", {"a": T, "b": T})[0] == "NO"

# ----------------------------------------------------------------------------- > 16 unresolved variables, deep compositions
@pytest.mark.parametrize("und", [17, 20, 24, 32, 48])
def test_more_than_16_unresolved_variables_vs_z3(und):
    rng = random.Random(und); n_v2_wrong = 0
    for _ in range(25):
        names = [f"q{i}" for i in range(und + rng.randint(0, 4))]
        f = nonunate_formula(rng, names, depth=3, k=6, p_missing=0.1)
        dec = {n: rng.choice((T, F, U, U, U)) for n in names}
        if len([n for n in var_names(f) if n.startswith("?") or dec.get(n, U) == U]) <= 16: continue
        got, ref = eval3(f, dec, "exact"), z3_value(f, dec)
        assert got == ref, (f, dec, got, ref)
        n_v2_wrong += (eval3(f, dec, "v2") == U and ref != U)
    # tautological block forcing a determinate value beyond the cap
    g = {"and": [{"or": [{"leaf": f"q{i}"}, {"not": {"leaf": f"q{i}"}}]} for i in range(und)] + [{"or": [{"leaf": "w"}, {"missing": "m"}]}]}
    assert eval3(g, {"w": T}, "exact") == T and eval3(g, {"w": T}, "v2") == U and eval3(g, {"w": F}, "exact") == U

def test_unresolved_externals_beyond_16_in_compiled_partial_concepts():
    """36 partial object concepts, each with its own external, combined in one scene formula: more than 16 unresolved externals."""
    V = [f"c{i}" for i in range(40)]
    tbox = {f"P{i}": {"rules": [{"type": "union", "of": [f"c{i}", f"ext{i}"]}]} for i in range(36)}
    tbox["S"] = {"formula": {"and": [{"or": [{"has": f"P{i}"}, {"not": {"has": f"P{i}"}}]} for i in range(36)] + [{"has": "P0"}]}}
    C = Compiler(tbox, V); f = concept_formula(C, "S")
    assert len([n for n in var_names(f) if n.startswith("?")]) == 36
    assert decide(C, "S", {"c0": T})[0] == "YES" and decide(C, "S", {"c0": F})[0] == "UNKNOWN"
    assert eval3(f, {"c0": T}, "kleene") == U and eval3(f, {"c0": T}, "v2") == U

def test_deep_boolean_compositions_through_scene_chain():
    """depth >= 6 chain of scene concepts referencing object concepts and each other; compiled formula vs independent raw expansion."""
    rng = random.Random(606); V = [f"l{i}" for i in range(14)]
    for trial in range(40):
        tbox = {}
        for j in range(6):
            ops = rng.sample(V, rng.randint(1, 3)) + ([f"O{k}" for k in rng.sample(range(j), min(j, rng.randint(0, 1)))] if j else [])
            if rng.random() < 0.3: ops.append(f"ext{j}")
            rules = [{"type": "union", "of": ops}]
            if rng.random() < 0.3:
                r_, a_ = rng.sample(V, 2); rules += [{"type": "remove", "of": [r_]}, {"type": "add", "of": [a_]}]
            tbox[f"O{j}"] = {"rules": rules}
        def phi(d, allow_scene):
            if d == 0 or rng.random() < 0.15: return {"has": rng.choice(list(V) + [f"O{k}" for k in range(6)])}
            k = rng.choice(["and", "or", "not", "not"])
            if k == "not": return {"not": phi(d - 1, allow_scene)}
            kids = [phi(d - 1, allow_scene) for _ in range(rng.randint(2, 3))]
            if allow_scene: kids.append({"scene": allow_scene})
            return {k: kids}
        tbox["S0"] = {"formula": phi(2, None)}
        for s in range(1, 7): tbox[f"S{s}"] = {"formula": phi(2, f"S{s-1}")}       # S6 references S5 ... S0: depth >= 6
        C = Compiler(tbox, V)
        assert C.R["S6"].status in ("ok", "partial"), C.R["S6"]
        f = concept_formula(C, "S6"); g = raw_expand(tbox, V, "S6")
        assert exact_sat.equivalent(f, g)                                            # same function over the same variables
        for _ in range(3):
            dec = {c: rng.choice((T, F, U)) for c in V}
            got = decide(C, "S6", dec)[0]
            ref = z3_value(g, dec)
            assert got == {T: "YES", F: "NO", U: "UNKNOWN"}[ref], (trial, got, ref)

# ----------------------------------------------------------------------------- invalid definitions -> REJECTED with a reason
INVALID = {
    "self_cycle": ({"x": {"rules": [{"type": "union", "of": ["x", "a"]}]}}, "x"),
    "two_cycle": ({"x": {"rules": [{"type": "union", "of": ["y"]}]}, "y": {"rules": [{"type": "union", "of": ["x"]}]}}, "x"),
    "three_cycle": ({"x": {"rules": [{"type": "union", "of": ["y"]}]}, "y": {"rules": [{"type": "union", "of": ["z"]}]}, "z": {"rules": [{"type": "union", "of": ["x", "a"]}]}}, "z"),
    "scene_cycle": ({"s": {"formula": {"and": [{"has": "a"}, {"scene": "t"}]}}, "t": {"formula": {"not": {"scene": "s"}}}}, "s"),
    "conflicting_add_remove": ({"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "add", "of": ["b"]}, {"type": "remove", "of": ["b"]}]}}, "x"),
    "unknown_rule_type": ({"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "attribute", "of": ["red"]}]}}, "x"),
    "no_union_axiom": ({"x": {"rules": [{"type": "add", "of": ["a"]}]}}, "x"),
    "edit_operand_not_leaf": ({"x": {"rules": [{"type": "union", "of": ["a"]}, {"type": "remove", "of": ["notALeaf"]}]}}, "x"),
    "object_uses_scene": ({"s": {"formula": {"has": "a"}}, "x": {"rules": [{"type": "union", "of": ["s", "a"]}]}}, "x"),
    "has_applied_to_scene": ({"s": {"formula": {"has": "a"}}, "t": {"formula": {"has": "s"}}}, "t"),
    "empty_and": ({"t": {"formula": {"and": []}}}, "t"),
    "empty_or_nested": ({"t": {"formula": {"not": {"or": []}}}}, "t"),
    "unknown_operator": ({"t": {"formula": {"xor": [{"has": "a"}, {"has": "b"}]}}}, "t"),
    "depends_on_rejected": ({"x": {"rules": [{"type": "union", "of": ["y"]}]}, "y": {"rules": [{"type": "add", "of": ["a"]}]}}, "x"),
    "scene_depends_on_rejected": ({"x": {"rules": [{"type": "union", "of": ["x"]}]}, "t": {"formula": {"not": {"has": "x"}}}}, "t"),
}
@pytest.mark.parametrize("name", sorted(INVALID))
def test_invalid_definitions_rejected_with_reason(name):
    tbox, q = INVALID[name]; V = ["a", "b"]
    C = Compiler(tbox, V)
    assert C.R[q].status == "rejected" and C.R[q].reason, (name, C.R[q])
    assert decide(C, q, {"a": T, "b": T})[0] == "REJECTED"
    cert = make_certificate(C, q, {"a": T, "b": T})
    assert cert["answer"] == "REJECTED" and verify(cert, tbox, V, {"a": T, "b": T})

CRASHES = {
    "scene_ref_to_object_concept": {"O": {"rules": [{"type": "union", "of": ["a"]}]}, "S": {"formula": {"scene": "O"}}},
    "scene_ref_to_leaf": {"S": {"formula": {"scene": "a"}}},
    "scene_ref_to_undefined_name": {"S": {"formula": {"scene": "Nowhere"}}},
    "rule_without_type": {"O": {"rules": [{"of": ["a"]}]}},
    "rule_without_of": {"O": {"rules": [{"type": "union"}]}},
    "non_string_operand": {"O": {"rules": [{"type": "union", "of": [["a"]]}]}},
    "has_with_dict_argument": {"S": {"formula": {"has": {"has": "a"}}}},
}
@pytest.mark.xfail(strict=True, reason="BUG-1: the compiler raises (KeyError/TypeError) instead of returning REJECTED on these type errors; "
                                       "the verifier's _expand rejects 'scene() applied to an object concept' so producer and verifier disagree")
@pytest.mark.parametrize("name", sorted(CRASHES))
def test_BUG1_type_errors_should_be_rejected_not_crash(name):
    C = Compiler(CRASHES[name], ["a", "b"])                           # minimal reproduction: this line raises
    q = "S" if "S" in CRASHES[name] else "O"
    assert C.R[q].status == "rejected"

def test_BUG1_minimal_repro_records_exception_types():
    seen = {}
    for name, tbox in CRASHES.items():
        try: Compiler(tbox, ["a", "b"]); seen[name] = "no exception"
        except Exception as e: seen[name] = type(e).__name__
    assert all(v != "no exception" for v in seen.values()), seen
    print("\nBUG-1 exception types:", json.dumps(seen))

def test_object_concept_with_both_formula_and_rules_is_silently_treated_as_scene():
    """discrepancy (low): a definition carrying both 'formula' and 'rules' is compiled as a scene concept (formula wins) without a rejection."""
    V = ["a", "b"]; tbox = {"O": {"rules": [{"type": "union", "of": ["b"]}], "formula": {"has": "a"}}}
    C = Compiler(tbox, V); assert C.R["O"].status == "ok"
    assert decide(C, "O", {"a": T, "b": F})[0] == "YES" and decide(C, "O", {"a": F, "b": T})[0] == "NO"

# ----------------------------------------------------------------------------- SAT budget exhaustion -> ERROR
def test_sat_budget_exhaustion_is_error_not_unknown():
    f = php(6); assert exact_value(f, {}) == F                                        # within the default budget
    with pytest.raises(ExactSolverLimit): exact_value(f, {}, budget=1)                   # forced exhaustion (1 conflict)
    with pytest.raises(ExactSolverLimit): exact_value(f, {}, budget=3)
    # budget=0 is NOT 'zero conflicts': PySAT/CaDiCaL treat it as no limit (documented in the audit)
    assert exact_value(f, {}, budget=0) == F
    # the budget is not a parameter of eval3/decide/make_certificate: it is only reachable by calling exact_value directly or by patching
    import inspect
    assert "budget" not in inspect.signature(eval3).parameters and "budget" not in inspect.signature(decide).parameters

def test_decide_and_certificate_report_error_under_budget_exhaustion(monkeypatch):
    V = [f"p{i}_{h}" for i in range(7) for h in range(6)]
    tbox = {"S": {"formula": {"and": [{"or": [{"has": f"p{i}_{h}"} for h in range(6)]} for i in range(7)]
                                      + [{"not": {"and": [{"has": f"p{i}_{h}"}, {"has": f"p{j}_{h}"}]}} for h in range(6) for i in range(7) for j in range(7) if i < j]}}}
    C = Compiler(tbox, V)
    assert decide(C, "S", {})[0] == "NO"
    orig = exact_sat.exact_value
    def starved(f, dec, budget=1_000_000, want_models=False): return orig(f, dec, budget=1, want_models=want_models)
    monkeypatch.setattr(D, "exact_value", starved)                                    # decide.py imported the name: patch there
    import ground_onto.certificate as CERT
    monkeypatch.setattr(CERT, "exact_value", starved)
    assert decide(C, "S", {})[0] == "ERROR"                                              # never UNKNOWN
    with pytest.raises(ExactSolverLimit): eval3(concept_formula(C, "S"), {}, "exact")
    cert = make_certificate(C, "S", {})
    assert cert["answer"] == "ERROR" and not verify(cert, tbox, V, {})
    assert decide(C, "S", {}, semantics="kleene")[0] == "UNKNOWN"                        # Kleene alone is sound but incomplete here

def test_v5_entry_points_propagate_solver_limit_as_exception(monkeypatch):
    """V5 decide.GroundV5.answer and family.Family.band_answers call eval3 without catching ExactSolverLimit: a budget overrun surfaces as an
    exception (a crash), not as ERROR and never as UNKNOWN. Recorded for the audit."""
    sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V5/code")
    from ground_v5 import family as FAM
    V = ["a", "b", "c"]
    tbox = {"S": {"formula": {"and": [{"or": [{"has": "a"}, {"not": {"has": "b"}}]}, {"or": [{"has": "b"}, {"not": {"has": "a"}}]}, {"or": [{"has": "a"}, {"has": "b"}]}]}}}
    C = Compiler(tbox, V)
    def boom(f, dec, budget=1_000_000, want_models=False): raise ExactSolverLimit("forced")
    monkeypatch.setattr(D, "exact_value", boom)
    fam = FAM.Family({"agg_candidates": [{"kind": "product"}], "family_order": ["product"]}, lambda i, c: 0.5, {"S": concept_formula(C, "S")}, V)
    with pytest.raises(ExactSolverLimit): fam.band_answers([{"category": "S", "image_id": 0}], 0.3, 0.6)

# ----------------------------------------------------------------------------- consistent vs inconsistent evidence assignments
def test_consistent_vs_inconsistent_evidence_assignments():
    V = ["a", "b", "c"]
    tbox = {"S": {"formula": {"and": [{"or": [{"has": "a"}, {"has": "b"}]}, {"not": {"and": [{"has": "a"}, {"has": "c"}]}}]}}}
    C = Compiler(tbox, V); f = concept_formula(C, "S")
    for vals in itertools.product((T, F, U), repeat=3):                                   # every store, consistent or not with any gold
        dec = dict(zip("abc", vals)); assert decide(C, "S", dec)[0] == {T: "YES", F: "NO", U: "UNKNOWN"}[bf_value(f, dec)]
    assert decide(C, "S", {"a": T, "c": T, "b": T})[0] == "NO"                           # evidence 'inconsistent' with the concept: refutation
    assert decide(C, "S", {"a": T, "c": F})[0] == "YES"
    assert decide(C, "S", {"zzz": T, "a": F, "b": F})[0] == "NO"                           # evidence for leaves outside the formula is ignored
    assert decide(C, "S", {"a": "bogus"})[0] == decide(C, "S", {"a": U})[0]                # non T/F values are treated as U by Kleene and SAT

def test_decision_store_keys_for_external_names_are_inconsistently_read():
    """edge case (low severity): a store entry keyed '?ext' is read by the Kleene pass (dec.get('?ext')) but ignored by the SAT pass
    (exact_sat forces every '?'-prefixed name to U). On a unate formula the Kleene value wins; on a non-unate one SAT does."""
    f_unate = {"missing": "ext"}
    f_nonunate = {"and": [{"or": [{"missing": "ext"}, {"leaf": "a"}]}, {"or": [{"not": {"missing": "ext"}}, {"leaf": "b"}]}, {"or": [{"leaf": "a"}, {"leaf": "b"}]}]}
    assert eval3(f_unate, {"?ext": T}, "exact") == T                                       # Kleene read the store entry
    assert exact_value(_miss_leaf(f_unate), {"?ext": T}) == U                              # SAT ignores it
    assert eval3(f_nonunate, {"?ext": T, "a": F, "b": F}, "exact") == F                    # (SAT) consistent with ext free: a=F,b=F -> F regardless
    print("\nnote: '?'-prefixed store keys are never produced by the pipeline; recorded as a robustness remark only")

# ----------------------------------------------------------------------------- strong Kleene vs exact disagreement counts
def test_kleene_vs_exact_disagreement_count_on_random_nonunate_formulas():
    rng = random.Random(4242); n = 1500; dis = 0; unsound = 0; by_und = {}
    for _ in range(n):
        names = [f"k{i}" for i in range(rng.randint(2, 8))]
        f = nonunate_formula(rng, names, depth=rng.randint(2, 3), k=4)
        dec = {v: rng.choice((T, F, U, U)) for v in names}
        k, e = eval3(f, dec, "kleene"), eval3(f, dec, "exact")
        assert e == bf_value(f, dec)
        if k != U and k != e: unsound += 1
        if k == U and e != U:
            dis += 1; u = len([v for v in var_names(f) if dec.get(v, U) == U]); by_und[u] = by_und.get(u, 0) + 1
    assert unsound == 0                                                                  # Kleene never contradicts the exact value
    assert dis > 0
    print(f"\nKleene-vs-exact: {dis}/{n} random non-unate (formula, store) pairs have Kleene=U but exact determinate ({100*dis/n:.1f}%); by #undetermined: {dict(sorted(by_und.items()))}")

# ----------------------------------------------------------------------------- wall-clock behaviour vs number of undetermined variables
def test_timing_vs_undetermined_variables():
    """random non-unate conjunctions of random depth-3 formulas (all variables undetermined), and the PHP family as a hard instance.
    Prints a table; asserts only that every value agrees with Z3 and that the random family stays well under a second per call."""
    rng = random.Random(9); rows = []
    for und in (8, 16, 24, 32, 48, 64):
        ts = []; vals = {"T": 0, "F": 0, "U": 0}
        for _ in range(20):
            names = [f"t{i}" for i in range(und)]
            f = nonunate_formula(rng, names, depth=3, k=max(3, und // 4))
            while len(var_names(f)) < und: f["and"].append(rand_formula(rng, names, 3))
            dec = {v: U for v in names}
            t0 = time.perf_counter(); v = eval3(f, dec, "exact"); ts.append(time.perf_counter() - t0)
            assert v == z3_value(f, dec); vals[v] += 1
        rows.append((und, 1000 * sum(ts) / len(ts), 1000 * max(ts), vals))
    hard = []
    for n in (4, 5, 6, 7, 8):
        f = php(n); t0 = time.perf_counter(); v = exact_value(f, {}); dt = time.perf_counter() - t0
        assert v == F; hard.append((n, len(var_names(f)), 1000 * dt))
        if dt > 20: break
    print("\nexact value wall-clock vs #undetermined variables (random non-unate, 20 formulas each):")
    print("  #und  mean_ms  max_ms  values")
    for und, m, mx, vals in rows: print(f"  {und:4d}  {m:7.2f}  {mx:6.2f}  {vals}")
    print("  hard family PHP(n+1->n) (unsat, non-unate, all undetermined): n, #vars, ms:", [(n, k, round(ms, 1)) for n, k, ms in hard])
    assert all(mx < 1000 for _, _, mx, _ in rows)
