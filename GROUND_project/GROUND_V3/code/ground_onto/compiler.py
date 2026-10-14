"""Versioned, validating, incremental compiler for GROUND-ONTO V2.

Supported language (FORMAL_SEMANTICS_V2.md, Def. 1-3):
  object concepts   Q: rules = list of {"type": "union", "of": [...]} (one or more axioms; their union is taken),
                       optional {"type": "remove"|"add", "of": [leaves]}; operands are leaves (in V) or object concepts;
  scene concepts    S: {"formula": phi}, phi ::= {"has": C} | {"not": phi} | {"and": [phi..]} | {"or": [phi..]} | {"scene": S'};
  leaves V are pairwise disjoint atomic classes (axiom c ⊓ c' ⊑ ⊥).
Statuses: "ok" (extension over V exactly defined), "partial" (some operand is neither in V nor defined: the extension is only a lower bound),
"rejected" (outside the implemented fragment or not evaluable: cycle, add∩remove ≠ ∅, edit operand outside V, unknown rule type, no union axiom,
reference to a rejected concept). NOTE: "rejected" is an implementation decision, not a claim that the definition is logically inconsistent
in general description logic (e.g. a cyclic definition can be satisfiable); the reason string says which case applies.
Compilation output for object concepts: CompileResult(status, leaves L(Q), missing operands, reason).
For scene concepts: a leaf-level formula (has(C) -> OR over L(C); scene refs expanded), plus status (worst status of its operands).

Incremental updates: `Compiler.apply(edit)` changes the definition of one concept (add/replace/delete) and recompiles only the concepts in
the reverse-dependency closure of the edited concept; `Compiler.full()` recompiles everything. Tests assert both give identical results.
Complexity (MATHEMATICAL_PROOFS_V2.md, P9): full compilation is O(|E| + sum_Q |L(Q)|) set operations where |E| is the number of operand
occurrences; materialising the output alone costs sum_Q |L(Q)| which can be Θ(|N_u|·|V|), so the bound is linear in input PLUS output size,
not in input size alone. An edit to Q costs O(sum over the reverse-dependency closure R(Q) of (operands + |L|)).
"""
from dataclasses import dataclass, field
import collections, copy

@dataclass(frozen=True)
class CompileResult:
    status: str
    leaves: frozenset = frozenset()
    missing: frozenset = frozenset()
    reason: str = ""

def _operands(defn):
    if "formula" in defn:
        out = []
        def walk(p):
            k = next(iter(p))
            if k in ("and", "or"): [walk(x) for x in p[k]]
            elif k == "not": walk(p["not"])
            else: out.append(p[k])
        walk(defn["formula"]); return out
    return [o for r in defn.get("rules", []) for o in r.get("of", [])]

class Compiler:
    def __init__(self, tbox, V):
        self.V = frozenset(V); self.T = copy.deepcopy(tbox); self.version = 0; self.R = {}; self.formula = {}
        self.full()
    # ---------------- dependency graph ----------------
    def deps(self, q): return [o for o in _operands(self.T[q]) if o in self.T]
    def rdeps_closure(self, q):
        rev = collections.defaultdict(set)
        for k in self.T:
            for d in self.deps(k): rev[d].add(k)
        out, st = {q}, [q]
        while st:
            x = st.pop()
            for y in rev.get(x, ()):
                if y not in out: out.add(y); st.append(y)
        return out
    # ---------------- compilation ----------------
    def full(self):
        self.R, self.formula = {}, {}
        for q in sorted(self.T): self._get(q, set())
        return self.R
    def _get(self, q, stack):
        if q in self.V: return CompileResult("ok", frozenset([q]))
        if q not in self.T: return CompileResult("partial", frozenset(), frozenset([q]), f"'{q}' is neither a leaf nor defined")
        if q in self.R: return self.R[q]
        if q in stack: return CompileResult("rejected", reason=f"cycle through '{q}' (cyclic definitions are not supported)")
        stack.add(q); d = self.T[q]
        res = self._scene(q, d, stack) if "formula" in d else self._object(q, d, stack)
        stack.discard(q); self.R[q] = res; return res
    def _object(self, q, d, stack):
        rules = d.get("rules", [])
        bad = [r["type"] for r in rules if r["type"] not in ("union", "remove", "add")]
        if bad: return CompileResult("rejected", reason=f"unsupported rule type(s) {bad} in '{q}'")
        if not any(r["type"] == "union" for r in rules): return CompileResult("rejected", reason=f"'{q}' has no union axiom")
        rem = set().union(*[set(r["of"]) for r in rules if r["type"] == "remove"] or [set()])
        add = set().union(*[set(r["of"]) for r in rules if r["type"] == "add"] or [set()])
        if rem & add: return CompileResult("rejected", reason=f"edit both adds and removes {sorted(rem & add)} in '{q}'")
        if (rem | add) - self.V: return CompileResult("rejected", reason=f"edit operand(s) {sorted((rem | add) - self.V)} in '{q}' are not leaves")
        L, miss, st = set(), set(), "ok"
        for r in rules:
            if r["type"] != "union": continue
            for o in r["of"]:
                s = self._get(o, stack)
                if s.status == "rejected": return CompileResult("rejected", reason=f"depends on rejected '{o}': {s.reason}")
                if "formula" in self.T.get(o, {}): return CompileResult("rejected", reason=f"object concept '{q}' uses scene concept '{o}'")
                L |= s.leaves; miss |= s.missing
                if s.status == "partial": st = "partial"
        return CompileResult(st, frozenset((L - rem) | add), frozenset(miss))
    def _scene(self, q, d, stack):
        st = ["ok"]; miss = set()
        def comp(p):
            k = next(iter(p))
            if k == "has":
                s = self._get(p["has"], stack)
                if s.status == "rejected": raise ValueError(f"depends on rejected '{p['has']}': {s.reason}")
                if "formula" in self.T.get(p["has"], {}): raise ValueError(f"has() applied to scene concept '{p['has']}'")
                if s.status == "partial": st[0] = "partial"; miss.update(s.missing)
                return {"or": [{"leaf": c} for c in sorted(s.leaves)] + ([{"missing": m} for m in sorted(s.missing)])}
            if k == "not": return {"not": comp(p["not"])}
            if k in ("and", "or"):
                if not p[k]: raise ValueError(f"empty '{k}' in '{q}'")
                return {k: [comp(x) for x in p[k]]}
            if k == "scene":
                s = self._get(p["scene"], stack)
                if s.status == "rejected": raise ValueError(f"depends on rejected scene '{p['scene']}': {s.reason}")
                if s.status == "partial": st[0] = "partial"; miss.update(s.missing)
                return self.formula[p["scene"]]
            raise ValueError(f"unsupported operator '{k}' in '{q}'")
        try: f = comp(d["formula"])
        except ValueError as e: return CompileResult("rejected", reason=str(e))
        self.formula[q] = f
        return CompileResult(st[0], frozenset(_formula_leaves(f)), frozenset(miss))
    # ---------------- incremental updates ----------------
    def apply(self, edit):
        """edit = {"op": "set"|"delete", "concept": q, "definition": {...}}. Recompiles the reverse-dependency closure of q only.
        Returns the set of concepts whose CompileResult changed."""
        q = edit["concept"]; affected = self.rdeps_closure(q) if q in self.T else {q}
        if edit["op"] == "delete": self.T.pop(q, None)
        else: self.T[q] = copy.deepcopy(edit["definition"])
        affected |= self.rdeps_closure(q) if q in self.T else set()
        old = {k: self.R.get(k) for k in affected}; oldf = {k: self.formula.get(k) for k in affected}
        for k in affected: self.R.pop(k, None); self.formula.pop(k, None)
        for k in sorted(affected):
            if k in self.T: self._get(k, set())
        self.version += 1
        return {k for k in affected if self.R.get(k) != old[k] or self.formula.get(k) != oldf[k]}, affected

def _formula_leaves(f):
    k = next(iter(f))
    if k == "leaf": return {f["leaf"]}
    if k == "missing": return set()
    if k == "not": return _formula_leaves(f["not"])
    return set().union(*[_formula_leaves(x) for x in f[k]])
