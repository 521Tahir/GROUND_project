"""OntoControl-Bool analysis (V1 fragment extension F_B: scene-level has/and/or/not over compiled o1 concepts).
Exact semantics: every scene concept compiles (reasoner) to a Boolean formula over leaves: has(C) -> OR of L(C); scene refs expanded.
Scoring with calibrated leaf probabilities (Goedel / min-max fuzzy logic): OR = max, AND = min, NOT = 1 - p; one DEV-fitted threshold per method.
With exact leaf decisions this equals the Boolean value (P2 generalised); NOT turns a leaf false negative into a concept false positive.
Methods: B0/B1/B1-c (Qwen2.5-VL-7B margins, DEV thresholds); B2 compilers (7B, 32B, 32B-CoT) whose generated formula is parsed (same parser for all:
vocabulary items longest-match, & | ! ( ), also AND/OR/NOT words) and scored with the SAME evidence and rule; GROUND-ONTO with A1 (MLLM-only calibrated)
and A4 (V1) evidence; direct CoT (pre-registered 800 subset). Compiler correctness = semantic equivalence to the reasoner formula (truth table over
the leaves involved, exhaustive up to 2^16 assignments, else 50,000 random assignments + all 450 benchmark images).
Writes results/TABLE_DATA/bool.json."""
import json, os, re, random, itertools, collections
import numpy as np
V1 = "/home/tahirahmad/GROUND_project/GROUND_V1"
exec(open(V1 + "/code/v1_aggregation.py").read().split("# ---------------- query-level evaluation ----------------")[0])
src = open(V1 + "/code/v1_name_intervention.py").read(); exec(src[src.index("def fit_tau"):src.index("OUT = {}")])
src = open(V1 + "/code/v1_paired_vs_compiler.py").read(); exec(src[src.index("def mcnemar"):src.index("OUT = {}")])
UB = json.load(open(f"{O}/user_ontology_bool.json")); OBJ = {k: v for k, v in UB.items() if not v.get("scene")}; SCN = {k: v for k, v in UB.items() if v.get("scene")}
def to_leaf(phi):
    k = next(iter(phi))
    if k == "has": c = phi["has"]; return {"or": [{"leaf": x} for x in (OBJ[c]["members"] if c in OBJ else [c])]}
    if k == "not": return {"not": to_leaf(phi["not"])}
    if k in ("and", "or"): return {k: [to_leaf(x) for x in phi[k]]}
    if k == "scene": return to_leaf(SCN[phi["scene"]]["formula"])
REF = {k: to_leaf(v["formula"]) for k, v in SCN.items()}
def leaves_of(f):
    k = next(iter(f))
    return {f["leaf"]} if k == "leaf" else (leaves_of(f["not"]) if k == "not" else set().union(*[leaves_of(x) for x in f[k]]) if f[k] else set())
def bev(f, P):
    k = next(iter(f))
    if k == "leaf": return f["leaf"] in P
    if k == "not": return not bev(f["not"], P)
    if k == "and": return all(bev(x, P) for x in f["and"])
    return any(bev(x, P) for x in f["or"])
def fz(f, p):
    k = next(iter(f))
    if k == "leaf": return p(f["leaf"])
    if k == "not": return 1.0 - fz(f["not"], p)
    if k == "and": return min(fz(x, p) for x in f["and"]) if f["and"] else 1.0
    return max(fz(x, p) for x in f["or"]) if f["or"] else 0.0
# ---- parser (identical for every compiler) ----
VOC = sorted(LEAVES, key=len, reverse=True)
def parse(text):
    s = text.lower().replace("’", "'"); s = re.sub(r"\band\b", "&", s); s = re.sub(r"\bor\b", "|", s); s = re.sub(r"\bnot\b", "!", s)
    toks, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch in "&|!()": toks.append(ch); i += 1; continue
        if ch.isspace() or ch in ",.;:'\"`*": i += 1; continue
        m = next((v for v in VOC if s.startswith(v, i) and (i + len(v) == len(s) or not s[i + len(v)].isalpha())), None)
        if m is None: return None
        toks.append(("ITEM", m)); i += len(m)
    pos = [0]
    def peek(): return toks[pos[0]] if pos[0] < len(toks) else None
    def eat(): pos[0] += 1; return toks[pos[0] - 1]
    def expr():
        t = [term()]
        while peek() == "|": eat(); t.append(term())
        return t[0] if len(t) == 1 else {"or": t}
    def term():
        t = [factor()]
        while peek() == "&": eat(); t.append(factor())
        return t[0] if len(t) == 1 else {"and": t}
    def factor():
        t = peek()
        if t == "!": eat(); return {"not": factor()}
        if t == "(":
            eat(); e = expr()
            if peek() != ")": raise ValueError("paren")
            eat(); return e
        if isinstance(t, tuple): eat(); return {"leaf": t[1]}
        raise ValueError("token")
    try:
        f = expr()
        if pos[0] != len(toks): return None
        return f
    except (ValueError, IndexError): return None
def normalise(text):
    # 2026-10-12 harness fix (found while inspecting compiler outputs, before the Bool results were written up; applied to every compiler):
    # compilers often wrap the formula in code fences or LaTeX (\text{x}, \lor, \land, \neg). Map these to the parser's syntax.
    s = text.replace("```", "\n")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s); s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    for a_, b_ in (("\\lor", "|"), ("\\vee", "|"), ("\\land", "&"), ("\\wedge", "&"), ("\\lnot", "!"), ("\\neg", "!"), ("∨", "|"), ("∧", "&"), ("¬", "!"),
                   ("||", "|"), ("&&", "&"), ("~", "!"), ("\\left", ""), ("\\right", ""), ("\\[", ""), ("\\]", ""), ("\\(", ""), ("\\)", ""), ("$", ""), ("{", ""), ("}", ""), ("\\text", ""), ("`", ""), ("_", " "), ("\\ ", " "), ("\\&", "&"), ("\\|", "|")):
        s = s.replace(a_, b_)
    return s
def parse_robust(text):
    s = normalise(text); f = parse(s)
    if f is not None: return f
    for line in reversed([l for l in s.split("\n") if l.strip()]):
        line = line.split("=")[-1] if "=" in line else line
        f = parse(line)
        if f is not None: return f
    return None
ALLIMG = sorted(GOLD.keys() & (set(dev_imgs) | set(test_imgs)))
def equivalent(f, g):
    L = sorted(leaves_of(f) | leaves_of(g))
    if len(L) <= 16: assigns = (set(x for x, b in zip(L, bits) if b) for bits in itertools.product([0, 1], repeat=len(L)))
    else:
        rr = random.Random(0); assigns = itertools.chain((set(x for x in L if rr.random() < 0.5) for _ in range(50000)), (GOLD[i] for i in ALLIMG))
    return all(bev(f, A) == bev(g, A) for A in assigns)
# ---- data ----
BL = {sp: {(q["image_id"], q["category"]): q for q in (json.loads(l) for l in open(f"{O}/baselines_{sp}_user_bool.jsonl"))} for sp in ("dev", "test")} if os.path.exists(f"{O}/baselines_test_user_bool.jsonl") else None
qd = [q for q in (json.loads(l) for l in open(f"{O}/dev_user_bool.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
qt = [q for q in (json.loads(l) for l in open(f"{O}/test_user_bool.jsonl")) if q["image_id"] in LF and q["image_id"] in OW]
assert all(bev(REF[q["category"]], GOLD[q["image_id"]]) == q["gold"] for q in qd + qt), "reference formula disagrees with gold"
P1 = lambda i: (lambda c: prob(CAL1, feat1, i, c)); P4 = lambda i: (lambda c: prob(CAL2, feat2, i, c))
PRED, INFO = {}, {}
def pred_formula(F, ev):
    sc = lambda q: (fz(F[q["category"]], ev(q["image_id"])) if F.get(q["category"]) is not None else -1.0)
    t = fit_tau([sc(q) for q in qd], [q["gold"] for q in qd]); return [sc(q) > t for q in qt]
PRED["GROUND-ONTO (A1 evidence)"] = pred_formula(REF, P1); PRED["GROUND-ONTO (A4, V1)"] = pred_formula(REF, P4)
if BL and all((q["image_id"], q["category"]) in BL["test"] for q in qt) and all((q["image_id"], q["category"]) in BL["dev"] for q in qd):
    for m, fld in (("B0 (no definition)", "m_B0"), ("B1 (rules in context)", "m_B1_rules"), ("B1-c (compiled formula in context)", "m_B1_compiled")):
        t = fit_tau([BL["dev"][(q["image_id"], q["category"])][fld] for q in qd], [q["gold"] for q in qd]); PRED[m] = [BL["test"][(q["image_id"], q["category"])][fld] > t for q in qt]
else: print("Bool baselines incomplete")
for tag, suf in (("B2-7B", ""), ("B2-32B", "_32b"), ("B2-32B-CoT", "_32b_cot")):
    p = f"{O}/llm_compiled_bool{suf}.json"
    if not os.path.exists(p): print(tag, "compile missing"); continue
    C = json.load(open(p)); F = {k[5:]: parse_robust(v["raw"]) for k, v in C.items()}
    ex = {k: (f is not None and equivalent(f, REF[k])) for k, f in F.items()}
    INFO[tag] = {"parsed": sum(f is not None for f in F.values()), "equivalent": sum(ex.values()), "n": len(F),
                 "by_family": {fam: f"{sum(ex[k] for k in F if SCN[k]['family'] == fam)}/{sum(SCN[k]['family'] == fam for k in F)}" for fam in ("SC", "SN", "SX")},
                 "gen_s_mean": float(np.mean([v["gen_s"] for v in C.values()])), "not_equivalent": sorted(k for k, e in ex.items() if not e)}
    PRED[f"{tag} + A4 evidence"] = pred_formula(F, P4)
DC = None
if os.path.exists(f"{O}/direct_cot_bool.jsonl"):
    DC = {(r["image_id"], r["category"]): r for r in load(f"{O}/direct_cot_bool.jsonl")}       # load() overlays the truncation retry file
gold = [q["gold"] for q in qt]; imgs = [q["image_id"] for q in qt]; fam = [q["family"] for q in qt]
ref = [a == g for a, g in zip(PRED["GROUND-ONTO (A4, V1)"], gold)]
ims = sorted(set(imgs)); ix = {x: j for j, x in enumerate(ims)}; kk = np.array([ix[x] for x in imgs]); nn = np.bincount(kk, minlength=len(ims))
R_ = np.random.default_rng(0).integers(0, len(ims), size=(10000, len(ims)))
OUT = {"n_test": len(qt), "n_dev": len(qd), "n_scene_concepts": len(SCN), "families": dict(collections.Counter(v["family"] for v in SCN.values())), "compilers": INFO, "methods": {}}
pv = {}
for m, p in PRED.items():
    c = [a == g for a, g in zip(p, gold)]
    r = {"acc": 100 * np.mean(c), "by_family": {f: 100 * np.mean([c[i] for i in range(len(c)) if fam[i] == f]) for f in ("SC", "SN", "SX")}}
    if m != "GROUND-ONTO (A4, V1)":
        d = np.bincount(kk, weights=np.array(ref, float) - np.array(c, float), minlength=len(ims)); bs = 100 * d[R_].sum(1) / nn[R_].sum(1)
        p_ = max(1e-4, min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))))
        r.update({"delta_onto_minus": 100 * d.sum() / nn.sum(), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": p_,
                  "mcnemar_p": mcnemar(sum(a and not b for a, b in zip(ref, c)), sum(b and not a for a, b in zip(ref, c)))}); pv[m] = p_
    OUT["methods"][m] = r
# two-way (image x category) cluster bootstrap for the strongest compiler (categories are where compilation differs)
if "B2-32B-CoT + A4 evidence" in PRED:
    cc_ = [a == g for a, g in zip(PRED["B2-32B-CoT + A4 evidence"], gold)]; d2 = np.array(ref, float) - np.array(cc_, float)
    cats = sorted({q["category"] for q in qt}); ci_ = np.array([cats.index(q["category"]) for q in qt]); rng2 = np.random.default_rng(0); rr = []
    for _ in range(10000):
        w = np.bincount(rng2.integers(0, len(ims), len(ims)), minlength=len(ims))[kk] * np.bincount(rng2.integers(0, len(cats), len(cats)), minlength=len(cats))[ci_]
        rr.append(100 * (w * d2).sum() / w.sum())
    OUT["cot_twoway"] = {"delta": 100 * d2.mean(), "ci95": [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))], "ci90": [float(np.percentile(rr, 5)), float(np.percentile(rr, 95))]}
    print("CoT two-way", OUT["cot_twoway"])
run = 0.0
for i, m in enumerate(sorted(pv, key=pv.get)): run = max(run, min(1.0, (len(pv) - i) * pv[m])); OUT["methods"][m]["p_holm"] = run
if DC:
    ks = [(q["image_id"], q["category"]) for q in qt if (q["image_id"], q["category"]) in DC]
    SUBN = len(json.load(open(f"{O}/direct_cot_subset_bool.json"))) if os.path.exists(f"{O}/direct_cot_subset_bool.json") else -1
    if len(ks) < SUBN: print("direct CoT incomplete", len(ks), SUBN); ks = []
    if ks:
        idx = {(q["image_id"], q["category"]): i for i, q in enumerate(qt)}
        cd = [DC[k]["answer"] is not None and DC[k]["answer"] == qt[idx[k]]["gold"] for k in ks]; co = [ref[idx[k]] for k in ks]
        OUT["direct_cot_7b_subset"] = {"n": len(ks), "acc": 100 * np.mean(cd), "onto_v1_acc_same_subset": 100 * np.mean(co), "unparsed": sum(DC[k]["answer"] is None for k in ks),
                                       "mcnemar_p": mcnemar(sum(a and not b for a, b in zip(co, cd)), sum(b and not a for a, b in zip(co, cd))),
                                       "seconds_per_q": float(np.mean([DC[k]["seconds"] for k in ks])), "gen_tokens_per_q": float(np.mean([DC[k]["gen_tokens"] for k in ks]))}
# ---- missing coverage under negation (Kleene three-valued vs closed world), V1 evidence, leaf decisions at the leaf-level DEV threshold ----
def kleene(f, d):          # d: leaf -> 1 / 0 / None
    k = next(iter(f))
    if k == "leaf": return d.get(f["leaf"])
    if k == "not": v = kleene(f["not"], d); return None if v is None else 1 - v
    vs = [kleene(x, d) for x in f[k]]
    if k == "and": return 0 if 0 in vs else (None if None in vs else 1)
    return 1 if 1 in vs else (None if None in vs else 0)
tl = fit_tau([prob(CAL2, feat2, i, c) for i in dev_imgs for c in LEAVES], [c in GOLD[i] for i in dev_imgs for c in LEAVES])   # leaf-level DEV threshold
MC = {}
for rho in (0.0, 0.1, 0.2, 0.3):
    acc_cw, uy, un, cov, acc_tv, tuy, tun = [], [], [], [], [], [], []
    for j in range(20 if rho else 1):
        miss = set(random.Random(f"boolmiss|{rho}|{j}").sample(LEAVES, round(rho * 80)))
        a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0
        for q in qt:
            i = q["image_id"]; f = REF[q["category"]]; g = q["gold"]
            d = {c: (None if c in miss else int(prob(CAL2, feat2, i, c) > tl)) for c in leaves_of(f)}
            cw = bev(f, {c for c, v in d.items() if v == 1}); a1 += (cw == g); a2 += (cw and not g); a3 += ((not cw) and g)
            kv = kleene(f, d)
            if kv is None: continue
            a4 += 1; a5 += (bool(kv) == g); a6 += (kv == 1 and not g); a7 += (kv == 0 and g)
        n = len(qt); acc_cw.append(100 * a1 / n); uy.append(100 * a2 / n); un.append(100 * a3 / n); cov.append(100 * a4 / n); acc_tv.append(100 * a5 / max(1, a4)); tuy.append(100 * a6 / n); tun.append(100 * a7 / n)
    MC[str(rho)] = {k: float(np.mean(v)) for k, v in (("cw_acc", acc_cw), ("cw_false_yes", uy), ("cw_false_no", un), ("tv_coverage", cov), ("tv_acc_answered", acc_tv), ("tv_false_yes", tuy), ("tv_false_no", tun))}
OUT["missing_coverage_kleene"] = MC; OUT["leaf_threshold_dev"] = tl
json.dump(OUT, open(V1 + "/results/TABLE_DATA/bool.json", "w"), indent=1)
for r, v in MC.items(): print("missing", r, {k: round(x, 1) for k, x in v.items()})
print({k: v for k, v in OUT.items() if k != "methods"})
for m, r in OUT["methods"].items():
    print(f"  {m:40s} acc {r['acc']:.1f} " + " ".join(f"{f}:{v:.1f}" for f, v in r["by_family"].items()) + (f"  Δ {r['delta_onto_minus']:+.2f} {[round(x, 2) for x in r['ci']]} p_holm {r['p_holm']:.3g}" if "ci" in r else ""))
