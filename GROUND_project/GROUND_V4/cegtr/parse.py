"""Parsers for translator outputs (shared by every translator baseline and by CEGTR, so parsing never differs between methods).

parse_bool(raw, vocab): the text after the last 'ANSWER:' (else the whole text) as a Boolean formula over vocabulary items with & | ! and
parentheses (also accepts AND/OR/NOT, &&, ||, ~, quotes and backticks); vocabulary items are matched longest-first. Returns
{"leaf"|"and"|"or"|"not": ...} or None (unparseable / unknown item).
parse_fragment(raw): JSON after the last 'ANSWER:' for the counting/attribute fragment; None if not valid JSON of the fragment's forms.
program_to_formula(src, vocab): ViperGPT-style program `def shows(exists): ...` -> DNF formula by exhaustive execution over the vocabulary
items the program queries (at most 16); None on any error, timeout or more than 16 queried items."""
import itertools, json, re, signal

def _answer_part(raw):
    if raw is None: return None
    raw = raw.split("</think>")[-1]
    return raw.rsplit("ANSWER:", 1)[-1].strip() if "ANSWER:" in raw else raw.strip()

def _tokens(s, vocab):
    s = s.replace("&&", "&").replace("||", "|").replace("~", "!").replace("¬", "!").replace("∧", "&").replace("∨", "|")
    s = re.sub(r"\bAND\b", "&", s); s = re.sub(r"\bOR\b", "|", s); s = re.sub(r"\bNOT\b", "!", s)
    s = s.replace("`", " ").replace('"', " ").replace("'", " ").replace("*", " ")
    voc = sorted(vocab, key=len, reverse=True); low = s.lower(); out = []; i = 0
    while i < len(low):
        ch = low[i]
        if ch.isspace(): i += 1; continue
        if ch in "&|!()": out.append(ch); i += 1; continue
        for v in voc:
            if low.startswith(v, i) and (i + len(v) == len(low) or not low[i + len(v)].isalnum()) and (i == 0 or not low[i - 1].isalnum()):
                out.append(("V", v)); i += len(v); break
        else:
            return None
    return out

def parse_bool(raw, vocab):
    s = _answer_part(raw)
    if not s: return None
    s = s.splitlines()[0] if "\n" in s.strip() else s
    s = s.strip().rstrip(".")
    toks = _tokens(s, vocab)
    if not toks: return None
    pos = [0]
    def peek(): return toks[pos[0]] if pos[0] < len(toks) else None
    def eat(): pos[0] += 1; return toks[pos[0] - 1]
    def expr():
        a = term(); xs = [a]
        while peek() == "|": eat(); xs.append(term())
        return xs[0] if len(xs) == 1 else {"or": xs}
    def term():
        a = factor(); xs = [a]
        while peek() == "&": eat(); xs.append(factor())
        return xs[0] if len(xs) == 1 else {"and": xs}
    def factor():
        t = peek()
        if t == "!": eat(); return {"not": factor()}
        if t == "(":
            eat(); e = expr()
            if peek() != ")": raise ValueError("unbalanced")
            eat(); return e
        if isinstance(t, tuple): eat(); return {"leaf": t[1]}
        raise ValueError("unexpected token")
    try:
        f = expr()
        return f if pos[0] == len(toks) else None
    except (ValueError, RecursionError):
        return None

_ATOMS = {"has", "count", "has_attr", "count_attr", "not", "and", "or"}
def _valid_fragment(f):
    if not isinstance(f, dict) or len(f) == 0: return False
    k = next(iter(f))
    if k not in _ATOMS: return False
    if k == "has": return isinstance(f["has"], str) and len(f) == 1
    if k == "has_attr": return isinstance(f["has_attr"], str) and isinstance(f.get("attr"), str) and set(f) == {"has_attr", "attr"}
    if k in ("count", "count_attr"):
        need = {"count", "op", "k"} if k == "count" else {"count_attr", "attr", "op", "k"}
        return set(f) == need and f["op"] in (">=", "<=") and isinstance(f["k"], int) and isinstance(f[k], str)
    if k == "not": return len(f) == 1 and _valid_fragment(f["not"])
    return len(f) == 1 and isinstance(f[k], list) and len(f[k]) >= 1 and all(_valid_fragment(x) for x in f[k])

def parse_fragment(raw):
    s = _answer_part(raw)
    if not s: return None
    m = re.search(r"\{.*\}", s, re.S)
    if not m: return None
    try: f = json.loads(m.group(0))
    except json.JSONDecodeError: return None
    return f if _valid_fragment(f) else None

class _Timeout(Exception):
    pass

def program_to_formula(src, vocab, max_items=16, seconds=5):
    m = re.search(r"```(?:python)?\s*(.*?)```", src or "", re.S); code = (m.group(1) if m else (src or "")).split("</think>")[-1]
    if "def shows" not in code: return None
    if re.search(r"\b(import|open|exec|eval|__|globals|locals|getattr|setattr|compile|input|while)\b", code): return None
    vocab = set(vocab); ns = {}
    safe = {"any": any, "all": all, "len": len, "True": True, "False": False, "None": None, "bool": bool, "sum": sum, "range": range, "list": list, "set": set, "tuple": tuple}
    def handler(*a): raise _Timeout()
    old = signal.signal(signal.SIGALRM, handler); signal.alarm(seconds)
    try:
        exec(code, {"__builtins__": safe}, ns); fn = ns.get("shows")
        if fn is None: return None
        items = set()
        def run(assign):
            def exists(name):
                name = str(name).strip().lower()
                if name not in vocab: raise KeyError(name)
                items.add(name); return assign.get(name, False)
            return bool(fn(exists))
        # discover queried items by iterating to a fixed point over assignments of the items seen so far
        for _ in range(4):
            before = set(items)
            for bits in itertools.product((False, True), repeat=len(items)) if len(items) <= max_items else []:
                run(dict(zip(sorted(before), bits)))
            if not items - before and before: break
            if len(items) > max_items: return None
        if not items: run({})
        if len(items) > max_items: return None
        names = sorted(items); rows = []
        for bits in itertools.product((False, True), repeat=len(names)):
            a = dict(zip(names, bits))
            if run(a): rows.append({"and": [({"leaf": n} if a[n] else {"not": {"leaf": n}}) for n in names]} if names else None)
        if not names: return {"or": [{"leaf": "__true__"}, {"not": {"leaf": "__true__"}}]} if rows else {"and": [{"leaf": "__true__"}, {"not": {"leaf": "__true__"}}]}
        if not rows: return {"and": [{"leaf": names[0]}, {"not": {"leaf": names[0]}}]}
        return {"or": rows} if len(rows) > 1 else rows[0]
    except (_Timeout, Exception):
        return None
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
