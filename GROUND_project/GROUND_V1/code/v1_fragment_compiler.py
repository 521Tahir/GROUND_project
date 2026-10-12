"""Reference compiler for the supported fragment F (W6), with explicit validation and three-valued compilation.

Fragment F (FORMAL_DEFINITIONS.md): a user T-Box is a dict  name -> {"rules": [ {"type": "union", "of": [...]},
{"type": "remove", "of": [...]}, {"type": "add", "of": [...]} ]}. Operands of a union are leaves (in V) or user names; operands of
remove/add must be leaves. Semantics: L(Q) = (U_i L(C_i) \\ R) U A, restricted to V.

compile_tbox(T, V) returns, per user concept, a CompileResult:
  status  "ok"        L(Q) is exactly defined over V
          "partial"   some operand (transitively) is neither in V nor a user name: L(Q) is a lower bound; answers that rely on
                      the missing part are UNKNOWN (P7)
          "invalid"   the definition is outside F or inconsistent: cyclic, an edit that both adds and removes the same leaf,
                      an add/remove operand that is not a leaf, or an unknown rule type. No answer is produced.
  leaves  the compiled leaf set (lower bound when partial)
  missing operands that could not be resolved (partial)
  reason  diagnostic for invalid
Answering (decide): given leaf decisions ŷ_c in {1, 0, None (no evidence)} returns "yes" / "no" / "unknown":
  yes      if some compiled leaf has ŷ_c = 1                          (monotone: true in every completion)
  no       if status ok and every compiled leaf has ŷ_c = 0           (closed over V)
  unknown  otherwise (a missing operand or an unscored leaf could make it true)
Edits are applied to the union of the members after the union is closed; removal of a leaf that is not a member is a no-op (recorded).
"""
from dataclasses import dataclass, field

@dataclass
class CompileResult:
    status: str
    leaves: frozenset = frozenset()
    missing: frozenset = frozenset()
    reason: str = ""
    notes: list = field(default_factory=list)

def compile_tbox(T, V):
    V = set(V); memo, onstack = {}, set()
    def go(q):
        if q in memo: return memo[q]
        if q in V: return CompileResult("ok", frozenset([q]))
        if q not in T: return CompileResult("partial", frozenset(), frozenset([q]))
        if q in onstack: return CompileResult("invalid", reason=f"cycle through {q}")
        onstack.add(q); L, miss, status, notes = set(), set(), "ok", []
        rules = T[q].get("rules", [])
        rem = set().union(*[set(r["of"]) for r in rules if r["type"] == "remove"]) if rules else set()
        add = set().union(*[set(r["of"]) for r in rules if r["type"] == "add"]) if rules else set()
        bad = [r["type"] for r in rules if r["type"] not in ("union", "remove", "add")]
        if bad: onstack.discard(q); memo[q] = CompileResult("invalid", reason=f"unsupported rule type(s) {bad} in {q}"); return memo[q]
        if rem & add: onstack.discard(q); memo[q] = CompileResult("invalid", reason=f"contradictory edit in {q}: add and remove {sorted(rem & add)}"); return memo[q]
        if (rem | add) - V: onstack.discard(q); memo[q] = CompileResult("invalid", reason=f"edit operand(s) {sorted((rem | add) - V)} in {q} are not groundable leaves"); return memo[q]
        if not any(r["type"] == "union" for r in rules): onstack.discard(q); memo[q] = CompileResult("invalid", reason=f"{q} has no union definition"); return memo[q]
        for r in rules:
            if r["type"] != "union": continue
            for o in r["of"]:
                s = go(o)
                if s.status == "invalid": onstack.discard(q); memo[q] = CompileResult("invalid", reason=s.reason); return memo[q]
                L |= s.leaves; miss |= s.missing
                if s.status == "partial": status = "partial"
        for x in rem - L: notes.append(f"remove of non-member {x} is a no-op")
        L = (L - rem) | add
        onstack.discard(q); memo[q] = CompileResult(status, frozenset(L), frozenset(miss), notes=notes); return memo[q]
    return {q: go(q) for q in T}

def decide(res, leaf_decision):
    """leaf_decision: dict leaf -> 1 / 0 / None (no evidence). Returns 'yes', 'no', 'unknown' or 'invalid'."""
    if res.status == "invalid": return "invalid"
    vals = [leaf_decision.get(c) for c in res.leaves]
    if any(v == 1 for v in vals): return "yes"
    if res.status == "ok" and all(v == 0 for v in vals): return "no"
    return "unknown"
