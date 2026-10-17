"""Shared prompt text for every GROUND-V4 baseline (fixed before any baseline output exists).
Every baseline sees (i) the definitions in natural language (and/or compiled form), (ii) an explicit specification of the three-state
semantics with three worked examples. Few-shot variants add three solved demonstrations from DEV CAL-FIT images (never TEST)."""
import json

SEMANTICS = (
    "How to answer. Use only the definitions given in this task, even if they differ from the usual meaning of the words. "
    "Answer YES if the definitions together with what is visible make the statement true no matter what any unlisted or unseen kind might be. "
    "Answer NO if they make it false no matter what. Answer UNKNOWN if the answer depends on something the definitions leave open, for example "
    "whether some kind of thing that a category includes but does not list is present.")
EXAMPLES = (
    "Worked example 1. Definitions: \"Decor\" includes clocks and vases, and also other kinds of decor that are not listed. Visible: a clock. "
    "Question: is there Decor? Answer: YES (the clock is listed decor).\n"
    "Worked example 2. Definitions: \"Electronics\" consists exactly of cell phones, keyboards, laptops and remotes. Visible: a dog and a chair. "
    "Question: is there Electronics? Answer: NO (none of the listed kinds is present and the category is closed).\n"
    "Worked example 3. Definitions: \"Decor\" includes clocks and vases, and also other kinds of decor that are not listed. Visible: a dog and a chair, "
    "no clock and no vase. Question: is there Decor? Answer: UNKNOWN (an unlisted kind of decor could be present; the definitions do not let us decide).")

# evidence statements for the reasoning-only baselines
def evidence_corrected(present, uncertain, n_vocab):
    return (f"Visual evidence for this image, over the {n_vocab} vocabulary object types: present: {', '.join(present) or 'none'}; "
            f"uncertain: {', '.join(uncertain) or 'none'}; every other vocabulary object type is absent. Objects outside this vocabulary may be present. "
            "The image itself is not shown.")
def evidence_original(present, uncertain, n_vocab):   # the earlier (closed-world) wording, kept as a separate row
    return (f"Visual evidence for this image, over the {n_vocab} COCO object types: present: {', '.join(present) or 'none'}; uncertain: "
            f"{', '.join(uncertain) or 'none'}; every other object type is absent. Use only this evidence and the definitions below; the image itself is not shown.")

ANSWER_3 = "Finish with exactly one line: 'Final answer: YES', 'Final answer: NO' or 'Final answer: UNKNOWN'."
ANSWER_2 = "Finish with exactly one line: 'Final answer: YES' or 'Final answer: NO'."
SCORED_3 = " Answer with one word: yes, no, or unknown."
SCORED_2 = " Answer with one word: yes or no."

def render_formula(f, names):
    """plain-English rendering of a scene formula over category names (display names via `names`)."""
    k = next(iter(f))
    if k == "has": return f'there is at least one "{f["has"]}"'
    if k == "count": return f'there are {"at least" if f["op"] == ">=" else "at most"} {f["k"]} "{f["count"]}"'
    if k == "has_attr": return f'there is a {f["attr"]} "{f["has_attr"]}"'
    if k == "count_attr": return f'there are {"at least" if f["op"] == ">=" else "at most"} {f["k"]} {f["attr"]} "{f["count_attr"]}"'
    if k == "not": return "it is not the case that " + render_formula(f["not"], names)
    if k == "scene": return f'the image shows "{names.get(f["scene"], f["scene"])}"'
    j = " and " if k == "and" else " or "
    return "(" + j.join(render_formula(x, names) for x in f[k]) + ")"

def category_text(onto, x, seen=None):
    """natural-language definitions of x and of every category it uses (the policies' own NL; GPT/Bool categories rendered)."""
    seen = set() if seen is None else seen
    if x in seen or x not in onto: return []
    seen.add(x); v = onto[x]; out = []
    if "formula" in v: return out
    if v.get("nl"): out.append(v["nl"])
    else:
        ops = []
        for r in v.get("rules", []):
            if r["type"] == "union": ops += r["of"]
        listed = [o for o in ops if not o.startswith("other kinds of")]
        if v.get("declared") == "open" or any(o.startswith("other kinds of") for o in ops):
            out.append(f'"{x}" includes: {", ".join(listed)}, and also other kinds of {x} that are not listed.')
        else:
            out.append(f'"{x}" consists exactly of: {", ".join(listed)}.')
        rem = [y for r in v.get("rules", []) if r["type"] == "remove" for y in r["of"]]; add = [y for r in v.get("rules", []) if r["type"] == "add" for y in r["of"]]
        if rem: out.append(f'In this task, the following do NOT count as "{x}": {", ".join(rem)}.')
        if add: out.append(f'In this task, the following DO count as "{x}": {", ".join(add)}.')
    for r in v.get("rules", []):
        for o in r.get("of", []):
            if o in onto: out += category_text(onto, o, seen)
    return out

def definitions(onto, names, k, link=True):
    """(display name, list of definition sentences) for a question about concept k. link (harness fix 2026-10-17, all methods): when a
    renamed scene concept's natural-language rule does not contain its key (e.g. "A sports scene is supervised if ..." for "supervised
    sports"), the rule is introduced by a sentence naming the displayed name; link=False reproduces the earlier text (used only to find
    the affected prompts)."""
    v = onto[k]; disp = (names.get(k) or [k])[0] if isinstance(names.get(k), (list, tuple)) else k
    if "formula" in v:
        out = [v["nl"]] if v.get("nl") else [f'In this task, an image shows "{disp}" exactly when {render_formula(v["formula"], {kk: (vv[0] if isinstance(vv, (list, tuple)) else vv) for kk, vv in names.items()})}.']
        cats = set()
        def coll(f):
            t = next(iter(f))
            if t in ("has", "count", "has_attr", "count_attr"): cats.add(f[t])
            elif t == "not": coll(f["not"])
            elif t == "scene": coll(onto[f["scene"]]["formula"])
            else: [coll(y) for y in f[t]]
        coll(v["formula"]); seen = set()
        for c in sorted(cats): out += category_text(onto, c, seen)
        if v.get("nl") and disp != k:
            if k in out[0]: out[0] = out[0].replace(k, disp)
            elif link: out[0] = f'In this task, an image shows "{disp}" exactly when the following holds. {out[0]}'
        return disp, out
    return k, category_text(onto, k)

def question(onto, k, disp):
    return f'Does this image show "{disp}"?' if "formula" in onto[k] else f'Does this image contain any "{disp}"?'

# ---------------- translator baselines (B2, B2-CoT, Logic-LM-style, ViperGPT-style, CEGTR) ----------------
def translate_bool(defs_text, disp, vocab, cot):
    """Bool-V4: full compilation of the scene definition into a formula over vocabulary items (as in the V3 translator task)."""
    base = (f'{defs_text} Using only these definitions (they may differ from the usual meaning of the words), rewrite the statement "the image shows '
            f'\u201c{disp}\u201d" as a logical formula over the following vocabulary, where an item name means "the image contains at least one such object". '
            f"Use only vocabulary items, & (and), | (or), ! (not) and parentheses. Vocabulary: {', '.join(vocab)}.")
    return base + (" Think step by step: expand every category defined in terms of other categories, apply every removal and addition, then check "
                   "the formula against each definition once more. Finish with one line of the form 'ANSWER: <formula>'." if cot else
                   " Answer with one line of the form 'ANSWER: <formula>' and nothing else.")
FRAGMENT_SYNTAX = ('Write the formula as JSON using only these forms: {"has": C} (at least one object of category C), {"count": C, "op": ">=" or "<=", '
                   '"k": n}, {"has_attr": C, "attr": A} (at least one object of category C with attribute A), {"count_attr": C, "attr": A, "op": ">=" or "<=", "k": n}, '
                   '{"not": F}, {"and": [F, ...]}, {"or": [F, ...]}, where C is a category or vocabulary item named in the definitions.')
def translate_fragment(defs_text, disp, cot):
    """Count-V4 / Attr-V4: the scene definition as a formula of the counting/attribute fragment over the defined categories."""
    base = f'{defs_text} Using only these definitions, write the condition under which the image shows \u201c{disp}\u201d as a formula. {FRAGMENT_SYNTAX}'
    return base + (" Think step by step, then finish with one line of the form 'ANSWER: <json>'." if cot else " Answer with one line of the form 'ANSWER: <json>' and nothing else.")
def translate_viper(defs_text, disp, vocab):
    """ViperGPT-style: a Python program over a detection API."""
    return (f'{defs_text} Using only these definitions (they may differ from the usual meaning of the words), write a Python function '
            f'`def shows(exists):` that returns True exactly when the image shows "{disp}". `exists(name)` returns True if the image contains at least '
            f"one object of the vocabulary item `name`. Use only `exists` with vocabulary items, `and`, `or`, `not`, `if`, `any`, `all` and literals. "
            f"Vocabulary: {', '.join(vocab)}. Answer with the function inside one ```python code block.")
LOGICLM_FEEDBACK = "The solver could not execute your formula: {err}. Fix it and answer again with one line of the form 'ANSWER: <formula>'."
