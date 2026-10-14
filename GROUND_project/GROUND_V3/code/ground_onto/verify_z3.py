"""Independent exact backend for certificate verification (GROUND-ONTO V3).

Written separately from decide.py / exact_sat.py and using a different solver (Z3 via its native Boolean API, no Tseitin code shared):
  entailed(f, partial)  -> True iff every assignment extending `partial` (leaf -> True/False) makes f true
  refuted(f, partial)   -> True iff every such assignment makes f false
  evaluate(f, total)    -> two-valued value of f under a total assignment (plain recursion; used to check completions)
Missing operands '?name' / {"missing": name} are free variables. Repeated names are one Z3 variable."""
import z3

def _z(f, env):
    k = next(iter(f))
    if k == "leaf": n = f["leaf"]
    elif k == "missing": n = "?" + f["missing"]
    elif k == "not": return z3.Not(_z(f["not"], env))
    elif k == "and": return z3.And([_z(x, env) for x in f["and"]]) if f["and"] else z3.BoolVal(True)
    elif k == "or": return z3.Or([_z(x, env) for x in f["or"]]) if f["or"] else z3.BoolVal(False)
    else: raise ValueError(f"unknown node {k}")
    if n not in env: env[n] = z3.Bool(n)
    return env[n]

def _check(expr, env, partial, timeout_ms):
    s = z3.Solver(); s.set("timeout", timeout_ms); s.add(expr)
    for n, b in partial.items():
        if n in env: s.add(env[n] if b else z3.Not(env[n]))
    r = s.check()
    if r == z3.unknown: raise RuntimeError("z3 resource limit")
    return r == z3.sat

def entailed(f, partial, timeout_ms=60000):
    env = {}; e = _z(f, env); return not _check(z3.Not(e), env, partial, timeout_ms)

def refuted(f, partial, timeout_ms=60000):
    env = {}; e = _z(f, env); return not _check(e, env, partial, timeout_ms)

def evaluate(f, total):
    k = next(iter(f))
    if k == "leaf": return bool(total[f["leaf"]])
    if k == "missing": return bool(total["?" + f["missing"]])
    if k == "not": return not evaluate(f["not"], total)
    if k == "and": return all(evaluate(x, total) for x in f["and"])
    return any(evaluate(x, total) for x in f["or"])
