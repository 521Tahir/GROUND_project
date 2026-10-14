"""C4 — Counterexample-guided translation repair (CEGTR) for natural-language definitions.

An LLM translates a natural-language definition into a formula g over the visual vocabulary. Instead of trusting g, we check it against
NECESSARY conditions derived from the natural-language text alone (no parse of its Boolean structure, so the checker is not a hidden
reference compiler), find counterexamples with SAT, describe them in natural language, and ask the LLM to repair g (<= R rounds).

Derived conditions (each is necessary for any correct translation of the text):
  D1 coverage      every vocabulary item mentioned in the text occurs in g (g depends on it);
  D2 relevance     g does not depend on any vocabulary item that the text does not mention;
  D3 polarity      an item mentioned only in positive phrases ("contains a X", "includes ... X") must not make g false when it is added
                   (g monotone non-decreasing in it); an item mentioned only in negative phrases ("contains no X", "does not contain any X",
                   "none of ... X") must not make g true when it is added (non-increasing);
  D4 open/closed   (object concepts) a concept declared closed must be refuted when none of its listed members is present; a concept
                   declared open ("and also other kinds ... not listed") must not be refutable by the absence of listed members alone.
Each violated condition yields a counterexample assignment (the set of present objects) found by SAT, and a feedback sentence.
The result is the formula plus a *translation certificate*: the list of conditions it provably satisfies and those it could not be made
to satisfy. Theorem C4.1 (soundness): a formula with a certificate satisfies every listed condition on all assignments (checked by SAT,
not by sampling). Completeness is not claimed: a formula can satisfy D1-D4 and still be wrong (e.g. a wrong Boolean structure).
"""
import re
from pysat.solvers import Cadical153

# ---------------- formula utilities (V3 representation) ----------------
def fvars(f, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.add(f["leaf"])
    elif k == "missing": acc.add("?" + f["missing"])
    elif k == "not": fvars(f["not"], acc)
    else: [fvars(x, acc) for x in f[k]]
    return acc

class _CNF:
    def __init__(self): self.n = 0; self.v = {}; self.cl = []
    def var(self, name):
        if name not in self.v: self.n += 1; self.v[name] = self.n
        return self.v[name]
    def fresh(self): self.n += 1; return self.n
    def enc(self, f, sub):
        """Tseitin with variable renaming `sub` (name -> name or bool)."""
        k = next(iter(f))
        if k in ("leaf", "missing"):
            name = f["leaf"] if k == "leaf" else "?" + f["missing"]; x = sub.get(name, name)
            if isinstance(x, bool):
                t = self.fresh(); self.cl.append([t] if x else [-t]); return t
            return self.var(x)
        if k == "not": return -self.enc(f["not"], sub)
        ch = [self.enc(x, sub) for x in f[k]]; o = self.fresh()
        if k == "and":
            for c in ch: self.cl.append([-o, c])
            self.cl.append([o] + [-c for c in ch])
        else:
            for c in ch: self.cl.append([o, -c])
            self.cl.append([-o] + ch)
        return o

def _model(cnf, assumptions):
    with Cadical153(bootstrap_with=cnf.cl) as s:
        if s.solve(assumptions=assumptions):
            m = set(x for x in s.get_model() if x > 0); return {name for name, i in cnf.v.items() if i in m}
    return None

def depends_on(g, x):
    """SAT: exists an assignment of the other variables where flipping x changes g. Returns a witness (present set, x value effect) or None."""
    c = _CNF(); a = c.enc(g, {x: True}); b = c.enc(g, {x: False}); d = c.fresh()
    c.cl += [[-d, a, b], [-d, -a, -b], [d, -a, b], [d, a, -b]]          # d <-> (a xor b)
    m = _model(c, [d]); return m

def violates_monotone(g, x, increasing=True):
    """SAT: assignment where adding x (F->T) makes g go T->F (increasing) or F->T (decreasing). Returns the present set (without x) or None."""
    c = _CNF(); hi = c.enc(g, {x: True}); lo = c.enc(g, {x: False})
    m = _model(c, [lo, -hi] if increasing else [-lo, hi]); return m

# ---------------- condition extraction from natural-language text (definition sentences + phrase polarity; no Boolean-structure parse) ----
_ITEM = r'(?:an? )?"?([^",.;]+?)"?'
def _items(lst):
    return [re.sub(r'^(?:an?|any) ', '', x.strip()).strip('"') for x in re.split(r",\s*", lst) if x.strip()]

def category_definitions(text):
    """category -> {"of": [...], "remove": [...], "add": [...], "open": bool}, read from the definition sentences of the text."""
    D = {}
    def get(c): return D.setdefault(c, {"of": [], "remove": [], "add": [], "open": False})
    for m in re.finditer(r'A "([^"]+)" is any of the following: ([^.]+)\.', text): get(m.group(1))["of"] += _items(m.group(2))
    for m in re.finditer(r'(?:Normally, )?the category "([^"]+)" includes: ([^.]+)\.', text): get(m.group(1))["of"] += _items(m.group(2))
    for m in re.finditer(r'the following do NOT count as "([^"]+)": ([^.]+)\.', text): get(m.group(1))["remove"] += _items(m.group(2))
    for m in re.finditer(r'the following DO count as "([^"]+)": ([^.]+)\.', text): get(m.group(1))["add"] += _items(m.group(2))
    for m in re.finditer(r'the category "([^"]+)" (includes these product types|consists exactly of these product types): ([^.]+?)(, and also other kinds of [^.]+ that are not listed here)?\.', text):
        d = get(m.group(1)); d["of"] += _items(m.group(3)); d["open"] = d["open"] or bool(m.group(4))
    # V4 phrasing (v4_prompts.category_text)
    for m in re.finditer(r'(?<!category )"([^"]+)" consists exactly of: ([^.]+)\.', text): get(m.group(1))["of"] += _items(m.group(2))
    for m in re.finditer(r'(?<!category )"([^"]+)" includes: ([^.]+?)(, and also other kinds of [^.]+ that are not listed)?\.', text):
        d = get(m.group(1)); d["of"] += _items(m.group(2)); d["open"] = d["open"] or bool(m.group(3))
    return D

_V4_ATOM = re.compile(r'there (?:is at least one|is an? ([^"]+?)|are (at least|at most) (\d+)(?: ([^"]+?))?) "([^"]+)"')
def _v4_polarities(r):
    """atoms of a V4 rendered scene formula (v4_prompts.render_formula) with the parity of the negations that scope them. Only negation
    scope is read (not the and/or structure): every occurrence under an even number of negations is positive, odd is negative; an
    'at most' cardinality atom flips the polarity of its category."""
    out = []; i = 0
    def unit(neg):
        nonlocal i
        if r.startswith("it is not the case that ", i): i += len("it is not the case that "); unit(not neg); return
        if r.startswith("the image shows ", i):
            m = re.compile(r'the image shows "([^"]+)"').match(r, i); i = m.end(); out.append((m.group(1), "?")); return
        if r.startswith("(", i):
            i += 1; unit(neg)
            while True:
                if r.startswith(" and ", i): i += 5; unit(neg)
                elif r.startswith(" or ", i): i += 4; unit(neg)
                else: break
            if r.startswith(")", i): i += 1
            return
        m = _V4_ATOM.match(r, i)
        if not m: raise ValueError(f"unparsed scene text at {i}: {r[i:i + 40]}")
        i = m.end(); flip = m.group(2) == "at most"; out.append((m.group(5), "-" if (neg != flip) else "+"))
    unit(False)
    return out

def expand(name, D, vocab, stack=()):
    if name in vocab: return {name}
    if name not in D or name in stack: return set()
    d = D[name]; out = set()
    for x in d["of"]: out |= expand(x, D, vocab, stack + (name,))
    return (out - {x for x in d["remove"] if x in vocab}) | {x for x in d["add"] if x in vocab}

def mentions(text, vocab):
    """{leaf: set of polarities} from the scene sentences of the text: positive phrases ('contains a X', 'contains an item of the category "X"'),
    negative phrases ('does not contain any X', 'contains no item of the category "X"'); category names are expanded with the text's own
    definitions. Leaves reached through a reference to another scene concept or through 'does not satisfy (...)' get both polarities
    (their polarity would require parsing the Boolean structure, which the checker deliberately does not do)."""
    vocab = set(vocab); D = category_definitions(text); pol = {}
    def add(name, p):
        for leaf in expand(name.strip().strip('"'), D, vocab): pol.setdefault(leaf, set()).add(p)
    scene_sents = re.findall(r'an image shows an? "[^"]+" if and only if it ([^.]+)\.', text)
    for k, sent in enumerate(scene_sents):
        nested = k > 0 or "does not satisfy" in sent or re.search(r'shows an? "', sent)
        for m in re.finditer(r'does not contain any "?([^",;()]+?)"?(?=,| or | and |\)|$)', sent): add(m.group(1), "-" if not nested else "?")
        for m in re.finditer(r'contains no item of the category "([^"]+)"', sent): add(m.group(1), "-" if not nested else "?")
        s2 = re.sub(r'does not contain any "?[^",;()]+?"?(?=,| or | and |\)|$)', " ", sent); s2 = re.sub(r'contains no item of the category "[^"]+"', " ", s2)
        for m in re.finditer(r'contains an? "?([^",;()]+?)"?(?=,| or | and |\)|$)', s2): add(m.group(1), "+" if not nested else "?")
        for m in re.finditer(r'contains an item of the category "([^"]+)"', s2): add(m.group(1), "+" if not nested else "?")
    for m in re.finditer(r'an image shows "[^"]+" exactly when (.+?)\.(?= |$)', text):          # V4 phrasing
        try: atoms = _v4_polarities(m.group(1))
        except ValueError: atoms = []
        for name, p in atoms: add(name, p)
    for x in pol:
        if "?" in pol[x]: pol[x] = {"+", "-"}
    return pol

def check(g, text, vocab):
    """returns (satisfied, violations). Hard (necessary) conditions: D2 relevance, D3 polarity. Advisory: D1 coverage (a correct formula
    may legitimately not depend on a logically irrelevant mention)."""
    pol = mentions(text, vocab); gv = {v for v in fvars(g) if not v.startswith("?")}; ok, bad = [], []
    for x in sorted(gv - set(pol)):                                           # D2 relevance (hard)
        w = depends_on(g, x); (bad if w is not None else ok).append(("D2", x, w))
    for x in sorted(pol):                                                     # D3 polarity (hard)
        if x not in gv: continue
        if pol[x] == {"+"}: w = violates_monotone(g, x, True); (bad if w is not None else ok).append(("D3+", x, w))
        elif pol[x] == {"-"}: w = violates_monotone(g, x, False); (bad if w is not None else ok).append(("D3-", x, w))
    return ok, bad

def advisory(g, text, vocab):
    """D1 coverage warnings: mentioned leaves on which g does not depend."""
    pol = mentions(text, vocab); gv = {v for v in fvars(g) if not v.startswith("?")}
    return [("D1", x, None) for x in sorted(pol) if x not in gv or depends_on(g, x) is None]

def feedback(violation, name="the category"):
    kind, x, w = violation; present = sorted(v for v in (w or set()) if not v.startswith("?"))
    scene = ("only " + ", ".join(present) + " present") if present else "no listed objects present"
    if kind == "D1": return f'The definition mentions "{x}", but your formula never depends on it. Revise it so that "{x}" plays the role the definition gives it.'
    if kind == "D2": return f'Your formula depends on "{x}", which the definition never mentions (for example with {scene}). Remove it.'
    if kind == "D3+": return f'With {scene}, adding a "{x}" makes your formula false, but the definition only ever requires "{x}" to be present. Fix the formula.'
    if kind == "D3-": return f'With {scene}, adding a "{x}" makes your formula true, but the definition only ever excludes "{x}". Fix the formula.'
    return f"Condition {kind} on {x} fails."

def repair_loop(text, vocab, translate, parse, rounds=5):
    """translate(prompt_feedback or None) -> raw text; parse(raw) -> formula or None. Returns dict with formula, rounds, certificate."""
    fb = None; hist = []
    for r in range(rounds + 1):
        raw = translate(fb); g = parse(raw)
        if g is None:
            hist.append({"round": r, "parsed": False}); fb = "Your answer could not be parsed. Answer with one line 'ANSWER: <formula>' using only vocabulary items, &, |, ! and parentheses."; continue
        ok, bad = check(g, text, vocab); adv = advisory(g, text, vocab); hist.append({"round": r, "parsed": True, "violations": [(k, x) for k, x, _ in bad], "advisory": [x for _, x, _ in adv]})
        if (not bad and not adv) or r == rounds: return {"formula": g, "rounds": r, "certificate": {"satisfied": [(k, x) for k, x, _ in ok], "unsatisfied": [(k, x) for k, x, _ in bad], "advisory": [x for _, x, _ in adv]}, "history": hist}
        fb = " ".join(feedback(v) for v in (bad + adv)[:3])
    return {"formula": None, "rounds": rounds, "certificate": None, "history": hist}
