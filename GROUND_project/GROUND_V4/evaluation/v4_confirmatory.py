"""GROUND-V4 confirmatory analysis (locked with PREREGISTRATION.md before any V4 model output exists). Run exactly once after all outputs
exist; stdout is archived. Set OC_V4_DIR to point at another directory for the synthetic dry run.

Inputs (schemas fixed here; the GPU scripts write exactly these):
  <OV>/evidence/m7_coco.jsonl   {"image_id", "m": {coco_leaf: yes-no margin}}           Qwen2.5-VL-7B
  <OV>/evidence/q3_coco.jsonl   {"image_id", "m": {...}}                                  Qwen3-VL-8B (ablation source)
  <OV>/evidence/owl_coco.jsonl  {"image_id", "s": {coco_leaf: max score}, "b": {coco_leaf: [box scores after NMS]}}   OWLv2-large
  <OV>/evidence/gdino_coco.jsonl{"image_id", "s": {...}, "b": {...}}                       Grounding-DINO-base
  <OV>/evidence/owl_tiles.jsonl {"image_id", "s": {coco_leaf: max over a 2x2 tiling}}
  <OV>/evidence/owl_lvis.jsonl  {"image_id", "s": {lvis_leaf: max score}}
  <OV>/evidence/m7_lvis.jsonl   {"image_id", "m": {lvis_leaf: margin}}                   (leaves needed by the image's questions)
  <OV>/evidence/m7_attr.jsonl   {"image_id", "m": {"<colour>|<coco_leaf>": margin}}
  <OV>/evidence/m7_hypo.jsonl   {"image_id", "m": {hyponym: margin}};  owl_hypo.jsonl {"image_id", "s": {hyponym: score}}
  <OV>/hyponyms_v4.json         {open concept: [hyponym, ...]}
  <OV>/outputs/*.jsonl|json     baseline outputs (schemas in load_baselines)
Writes GROUND_V4/results/v4_confirmatory.json."""
import json, os, sys, hashlib, collections, math, glob, re
import numpy as np
sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V3/code"); sys.path.insert(0, "/home/tahirahmad/GROUND_project/GROUND_V4")
from ground_onto.compiler import Compiler
from ground_onto.decide import eval3, concept_formula
from ground_onto.semantics import T, F, U
from credal.credal import credal_bounds, decide_credal, external_interval, wmc, frechet_bounds, CredalBudgetError
from conformal.conformal import mondrian_thresholds, crc_thresholds, leaf_decision, answer_risk_bound, venn_abers_table
from fragment_v4.smt import thorough_value
OV = os.environ.get("OC_V4_DIR", "/home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/ontocontrol/v4")
EV, BLD = f"{OV}/evidence", f"{OV}/outputs"; RES = os.environ.get("OC_V4_RES", "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_confirmatory.json")
ALPHA = 0.05; RNG = np.random.default_rng(0); NB = int(os.environ.get("OC_V4_NB", 10000))   # override only for dry runs
J = json.load(open(f"{OV}/images.json")); LB = json.load(open(f"{OV}/labels.json")); VOC = json.load(open(f"{OV}/vocab.json")); COCO, LVIS = VOC["COCO"], VOC["LVIS"]
DEV, TEST = J["dev"], J["test"]
CALFIT = [i for i in DEV if int(hashlib.sha1(f"v4cal|{i}".encode()).hexdigest(), 16) % 2 == 0]; CALCONF = [i for i in DEV if i not in set(CALFIT)]
def jl(p): return {json.loads(l)["image_id"]: json.loads(l) for l in open(p)} if os.path.exists(p) else {}
E = {k: jl(f"{EV}/{k}.jsonl") for k in ("m7_coco", "q3_coco", "owl_coco", "gdino_coco", "owl_tiles", "owl_lvis", "m7_lvis", "m7_attr", "m7_hypo", "owl_hypo")}
HYPO = json.load(open(f"{OV}/hyponyms_v4.json")) if os.path.exists(f"{OV}/hyponyms_v4.json") else {}
def onto(b): return json.load(open(f"{OV}/ontology_{'partialmix_h' if b == 'partialmix_w' else b}.json"))
def qs(b, sp): return [json.loads(l) for l in open(f"{OV}/{sp}_{b}.jsonl")]
def tb(o): return {k: ({"formula": v["formula"]} if "formula" in v else {"rules": v["rules"]}) for k, v in o.items()}
OUT = {"protocol": "PREREGISTRATION.md", "alpha": ALPHA, "n_calfit": len(CALFIT), "n_calconf": len(CALCONF), "n_test_images": len(TEST)}
# =============================== calibration (CAL-FIT) ===============================
from sklearn.linear_model import LogisticRegression
SOURCES_FULL = ("m7", "owl", "gdino", "tile")
def feats(i, c, sources):
    x = []
    if "m7" in sources: x.append(E["m7_coco"].get(i, {}).get("m", {}).get(c, 0.0))
    if "q3" in sources: x.append(E["q3_coco"].get(i, {}).get("m", {}).get(c, 0.0))
    if "owl" in sources: x.append(E["owl_coco"].get(i, {}).get("s", {}).get(c, 0.0))
    if "gdino" in sources: x.append(E["gdino_coco"].get(i, {}).get("s", {}).get(c, 0.0))
    if "tile" in sources: x.append(E["owl_tiles"].get(i, {}).get("s", {}).get(c, 0.0))
    return x
def fit_calibrator(sources, leaves=COCO, label=lambda i, c: c in set(LB["coco_labels"][str(i)])):
    X, Y, Lf = [], [], []
    for i in CALFIT:
        for c in leaves: X.append(feats(i, c, sources)); Y.append(int(label(i, c))); Lf.append(c)
    X = np.array(X); Y = np.array(Y); oh = np.zeros((len(Lf), len(leaves))); idx = {c: k for k, c in enumerate(leaves)}
    for r, c in enumerate(Lf): oh[r, idx[c]] = 1.0
    m = LogisticRegression(C=1.0, max_iter=2000).fit(np.hstack([X, oh]), Y)
    def p(i, c):
        o = np.zeros(len(leaves)); o[idx[c]] = 1.0; z = np.hstack([feats(i, c, sources), o])
        return float(m.predict_proba(z[None, :])[0, 1])
    return p
CAL = {}
def P(sources=SOURCES_FULL):
    key = tuple(sources)
    if key not in CAL:
        p = fit_calibrator(sources); cache = {}
        def pc(i, c):
            if (i, c) not in cache: cache[(i, c)] = p(i, c)
            return cache[(i, c)]
        CAL[key] = pc
    return CAL[key]
# =============================== conformal (CAL-CONF) ===============================
def coco_y(i, c): return int(c in set(LB["coco_labels"][str(i)]))
def crc_per_leaf(p, alpha):
    s, y, g = [], [], []
    for i in CALCONF:
        for c in COCO: s.append(p(i, c)); y.append(coco_y(i, c)); g.append(c)
    thr = mondrian_thresholds(s, y, g, alpha); return thr
def va_per_leaf(p):
    cal = collections.defaultdict(lambda: ([], []))
    for i in CALCONF:
        for c in COCO: cal[c][0].append(p(i, c)); cal[c][1].append(coco_y(i, c))
    pooled = ([x for c in COCO for x in cal[c][0]], [y for c in COCO for y in cal[c][1]])
    memo = {}
    def iv(i, c):
        if (i, c) not in memo:
            s_, y_ = cal[c] if sum(cal[c][1]) >= 20 else pooled
            memo[(i, c)] = venn_abers_table(s_, y_, [p(i, c)])[0]
        return memo[(i, c)]
    return iv
# =============================== residual openness rho (DEV, LVIS) ===============================
EXTL = json.load(open(f"{OV}/ext_lvis_partialmix_h.json")) if os.path.exists(f"{OV}/ext_lvis_partialmix_h.json") else {}
def norm(s): return s.lower().replace("_", " ").strip()
def rho_hat(concept):
    ext = set(EXTL.get(concept, [])); hyp = {norm(h) for h in HYPO.get(concept, [])}
    beyond = {l for l in ext if norm(l) not in hyp}
    if not ext: return 1.0, (1.0, 1.0)
    hits = sum(bool(set(LB["lvis_pos"][str(i)]) & beyond) for i in DEV); n = len(DEV); ph = hits / n
    z = 1.96; den = 1 + z * z / n; c = (ph + z * z / (2 * n)) / den; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return ph, (max(0.0, c - h), min(1.0, c + h))
# =============================== GROUND-V4 decision ===============================
def hyp_interval(i, h, iv_fn):
    """interval for a hyponym from the MLLM + open-vocabulary detector (same pooled calibration as leaves, via Venn-Abers on pooled leaves)."""
    m = E["m7_hypo"].get(i, {}).get("m", {}).get(h); s = E["owl_hypo"].get(i, {}).get("s", {}).get(h)
    if m is None and s is None: return (0.0, 1.0)
    return HYP_VA(m or 0.0, s or 0.0)
def make_hyp_va():
    """pooled hyponym calibration: logistic on (margin, owl) fitted on CAL-FIT COCO leaves (hyponyms have no labels), Venn-Abers on CAL-CONF."""
    X, Y = [], []
    for i in CALFIT:
        for c in COCO: X.append([E["m7_coco"].get(i, {}).get("m", {}).get(c, 0.0), E["owl_coco"].get(i, {}).get("s", {}).get(c, 0.0)]); Y.append(coco_y(i, c))
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(np.array(X), np.array(Y))
    s_, y_ = [], []
    for i in CALCONF:
        for c in COCO:
            s_.append(float(lr.predict_proba([[E["m7_coco"].get(i, {}).get("m", {}).get(c, 0.0), E["owl_coco"].get(i, {}).get("s", {}).get(c, 0.0)]])[0, 1])); y_.append(coco_y(i, c))
    memo = {}
    def va(m, s):
        if (m, s) not in memo: memo[(m, s)] = venn_abers_table(s_, y_, [float(lr.predict_proba([[m, s]])[0, 1])])[0]
        return memo[(m, s)]
    return va
HYP_VA = None
_GV_MEMO, _ALIVE = {}, []
def ground_v4(formula, i, ctx, rho_fn, a, b, forced=False, t=None, tier="hybrid", frechet=False):
    """returns (answer, certified, bound). ctx: dict with thr (CRC), iv (VA), p. The (a, b, t)-independent part is memoised (pure
    performance: the operating-point grid searches re-threshold the same certified values and credal bounds)."""
    key = (id(ctx["thr"]), id(ctx["iv"]), id(rho_fn), tier, frechet, json.dumps(formula, sort_keys=True), i)
    if key not in _GV_MEMO: _ALIVE.extend((ctx["thr"], ctx["iv"], rho_fn)); _GV_MEMO[key] = _ground_v4_core(formula, i, ctx, rho_fn, tier, frechet)
    kind, x = _GV_MEMO[key]
    if kind == "cert": return x
    if kind == "uncert": return ("UNKNOWN" if not forced else ("YES" if t is not None and t < 0 else "NO"), False, None)
    if kind == "error": return ("ERROR", False, None)
    lo, hi = x
    if forced: return ("YES" if (lo + hi) / 2 > t else "NO", False, None)
    return ("YES" if lo > a else "NO" if hi <= b else "UNKNOWN", False, None)
def _ground_v4_core(formula, i, ctx, rho_fn, tier, frechet):
    dec = {}
    for v in _vars(formula):
        if v.startswith("?"): continue
        dec[v] = {"T": T, "F": F, "U": U}[leaf_decision(ctx["p"](i, v), ctx["thr"][v])]
    val = eval3(formula, dec, "exact")
    if val != U: return ("cert", ({T: "YES", F: "NO"}[val], True, answer_risk_bound(len([v for v in _vars(formula) if not v.startswith("?")]), ALPHA)))
    if tier == "certified": return ("uncert", None)
    iv = {}
    for v in _vars(formula):
        if v.startswith("?"):
            concept = v[1:].replace("other kinds of ", "").replace(" not listed", "")
            hs = HYPO.get(concept, []); iv[v] = external_interval([hyp_interval(i, h, None) for h in hs], rho_fn(concept))
        else: iv[v] = ctx["iv"](i, v)
    try:
        return ("bounds", frechet_bounds(formula, iv) if frechet else credal_bounds(formula, iv))
    except CredalBudgetError: return ("error", None)
def _vars(f, acc=None):
    acc = set() if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.add(f["leaf"])
    elif k == "missing": acc.add("?" + f["missing"])
    elif k == "not": _vars(f["not"], acc)
    else: [_vars(x, acc) for x in f[k]]
    return acc
# =============================== metrics and bootstrap ===============================
def metrics3(pred, gold):
    n = len(gold); acc = float(np.mean([p_ == g for p_, g in zip(pred, gold)]))
    rec = {s: (float(np.mean([p_ == s for p_, g in zip(pred, gold) if g == s])) if any(g == s for g in gold) else None) for s in ("YES", "NO", "UNKNOWN")}
    unj = float(np.mean([p_ == "NO" and g != "NO" for p_, g in zip(pred, gold)])); cov = float(np.mean([p_ in ("YES", "NO") for p_ in pred]))
    det = [k for k, p_ in enumerate(pred) if p_ in ("YES", "NO")]; sel = float(np.mean([pred[k] == gold[k] for k in det])) if det else None
    mr = [v for v in rec.values() if v is not None]
    return {"acc": 100 * acc, "macro_recall": 100 * float(np.mean(mr)) if mr else None, "recall": {k: (None if v is None else 100 * v) for k, v in rec.items()}, "unjustified_no": 100 * unj, "coverage": 100 * cov,
            "selective_acc": None if sel is None else 100 * sel, "n": n}
def boot2(imgs, cats, d, n=NB):
    imgs = np.asarray(imgs); cats = np.asarray(cats); d = np.asarray(d, float)
    ui, ii = np.unique(imgs, return_inverse=True); uc, ic = np.unique(cats, return_inverse=True); out = np.empty(n)
    for b in range(n):
        wi = np.bincount(RNG.integers(0, len(ui), len(ui)), minlength=len(ui)); wc = np.bincount(RNG.integers(0, len(uc), len(uc)), minlength=len(uc))
        w = wi[ii] * wc[ic]; out[b] = (w * d).sum() / w.sum() if w.sum() else 0.0
    return out
def pdiff(imgs, cats, a_ok, b_ok):
    d = np.asarray(a_ok, float) - np.asarray(b_ok, float); bs = boot2(imgs, cats, d)
    return {"delta": 100 * float(d.mean()), "ci95": [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))], "p_one_sided": float(max(1.0 / NB, np.mean(bs <= 0)))}
# =============================== run GROUND-V4 on the three-state propositional benchmarks ===============================
def run_bench(b, gold_key="gold3", ctx=None, rho_mode="hat", a=None, b_=None, frechet=False, tier="hybrid"):
    o = onto(b)["ontology"]; C = Compiler(tb(o), COCO if b != "partialmix_lvis" else LVIS)
    rho_fn = (lambda c: rho_hat(c)[0]) if rho_mode == "hat" else ((lambda c: 1.0) if rho_mode == "one" else (lambda c, r=rho_mode: min(1.0, r * rho_hat(c)[0]) if isinstance(r, float) else 1.0))
    res = []
    for q in qs(b, "test"):
        f = concept_formula(C, q["category"])
        if f is None: res.append(("REJECTED", False, None)); continue
        res.append(ground_v4(f, q["image_id"], ctx, rho_fn, a, b_, frechet=frechet, tier=tier))
    return res
def macro_w(gold):
    """per-item weights N / (S * n_state): the weighted mean of per-item correctness is the macro-averaged recall over the S gold states present."""
    c = collections.Counter(gold); S = len(c); N = len(gold); return np.array([N / (S * c[g]) for g in gold])
def pdiff_macro(imgs, cats, a_ok, b_ok, gold):
    w = macro_w(gold); return pdiff(imgs, cats, np.asarray(a_ok, float) * w, np.asarray(b_ok, float) * w)
def select_ab(b, ctx, rho_mode="hat", gold_key="gold3", metric="acc"):
    o = onto(b)["ontology"]; C = Compiler(tb(o), COCO); qd = [q for q in qs(b, "dev") if q["image_id"] in set(CALCONF)]
    grid = [k / 20 for k in range(21)]; best = None
    forms = {q["category"]: concept_formula(C, q["category"]) for q in qd}
    rho_fn = (lambda c: rho_hat(c)[0]) if rho_mode == "hat" else (lambda c: 1.0)
    for a in grid:
        for b_ in grid:
            if b_ > a: continue
            qq = [q for q in qd if forms[q["category"]] is not None]; ok = np.array([ground_v4(forms[q["category"]], q["image_id"], ctx, rho_fn, a, b_)[0] == q[gold_key] for q in qq], float)
            acc = float(np.mean(ok * macro_w([q[gold_key] for q in qq]))) if metric == "macro" else float(np.mean(ok))
            if best is None or acc > best[0] + 1e-12: best = (acc, a, b_)
    return best[1], best[2]
import time as _time
_T0 = _time.time()
def log(*a): print(f"[{_time.time() - _T0:7.0f}s]", *a, file=sys.stderr, flush=True)
def main():
    global HYP_VA
    if not E["m7_coco"]: print("no evidence yet"); return
    p = P(); thr = crc_per_leaf(p, ALPHA); iv = va_per_leaf(p); ctx = {"p": p, "thr": thr, "iv": iv}; HYP_VA = make_hyp_va()
    OUT["rho_hat"] = {c: {"rho": rho_hat(c)[0], "wilson95": rho_hat(c)[1]} for c in EXTL}
    log("calibrated; selecting (a,b)")
    a, b_ = select_ab("partialmix_h", ctx); OUT["ab_selected"] = [a, b_]
    T_ = qs("partialmix_h", "test"); imgs = [q["image_id"] for q in T_]; cats = [q["category"] for q in T_]
    v4 = run_bench("partialmix_h", ctx=ctx, a=a, b_=b_); pred = [r[0] for r in v4]
    OUT["partialmix_h"] = {"formal": metrics3(pred, [q["gold3"] for q in T_]), "world": metrics3(pred, [q.get("gold3_world") for q in T_]),
                           "fixed_ab": metrics3([r[0] for r in run_bench("partialmix_h", ctx=ctx, a=1 - ALPHA, b_=ALPHA)], [q["gold3"] for q in T_])}
    log("partialmix_h done")
    # H2: certified answers vs bound
    cert = [(r, q) for r, q in zip(v4, T_) if r[1]]
    err = sum(r[0] != q["gold3"] for r, q in cert); bound = float(np.mean([r[2] for r, _ in cert])) if cert else None
    from scipy.stats import binomtest
    ok_b = bool(cert and bound and bound < 1)
    OUT["H2"] = {"n_certified": len(cert), "errors": err, "realised": err / max(1, len(cert)), "mean_bound": bound,
                 "p_below_bound": float(binomtest(err, len(cert), bound, alternative="less").pvalue) if ok_b else None,
                 "p_exceeds_bound": float(binomtest(err, len(cert), bound, alternative="greater").pvalue) if ok_b else None}
    log("H2 done")
    # H4 (PartialMix-W, world gold): rho_hat vs rho=1 accuracy; unjustified NO vs WMC at matched coverage
    W_ = qs("partialmix_w", "test"); wi = [q["image_id"] for q in W_]; wc = [q["category"] for q in W_]; gw = [q["gold3_world"] for q in W_]
    # operating points for the credal tier on world questions: selected on PartialMix-W CAL-CONF against WORLD gold, separately for each rho
    # (each variant gets its own best point); the fixed point (1 - alpha, alpha) is reported as well
    ah, bh = select_ab("partialmix_w", ctx, "hat", "gold3_world", "macro"); a1, b1 = select_ab("partialmix_w", ctx, "one", "gold3_world", "macro"); OUT["ab_world"] = {"rho_hat": [ah, bh], "rho_one": [a1, b1]}
    w_hat = [r[0] for r in run_bench("partialmix_w", ctx=ctx, a=ah, b_=bh)]; w_one = [r[0] for r in run_bench("partialmix_w", ctx=ctx, rho_mode="one", a=a1, b_=b1)]
    w_hat_fx = [r[0] for r in run_bench("partialmix_w", ctx=ctx, a=1 - ALPHA, b_=ALPHA)]; w_one_fx = [r[0] for r in run_bench("partialmix_w", ctx=ctx, rho_mode="one", a=1 - ALPHA, b_=ALPHA)]
    cov = np.mean([x in ("YES", "NO") for x in w_hat]); wm = wmc_three("partialmix_w", ctx, cov)
    unj = lambda pr: [p_ == "NO" and g != "NO" for p_, g in zip(pr, gw)]
    OUT["partialmix_w"] = {"rho_hat": metrics3(w_hat, gw), "rho_one": metrics3(w_one, gw), "wmc_matched": metrics3(wm, gw),
                           "fixed_ab": {"rho_hat": metrics3(w_hat_fx, gw), "rho_one": metrics3(w_one_fx, gw)}}
    gws = [q["gold3_world_strict"] for q in W_]
    OUT["partialmix_w"]["strict_gold"] = {"rho_hat": metrics3(w_hat, gws), "rho_one": metrics3(w_one, gws), "wmc_matched": metrics3(wm, gws)}
    # residual-openness sensitivity (pre-registered rho in {0, 0.5 rho_hat, rho_hat, 2 rho_hat, 1}) on PartialMix-W against world gold, at the
    # rho_hat operating point selected above and at the fixed point (1 - alpha, alpha)
    OUT["rho_sensitivity"] = {}
    for lab, mode in (("0", 0.0), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("one", "one")):
        for pt, (aa, bb) in (("selected", (ah, bh)), ("fixed", (1 - ALPHA, ALPHA))):
            pr = [r[0] for r in run_bench("partialmix_w", ctx=ctx, rho_mode=mode, a=aa, b_=bb)]
            OUT["rho_sensitivity"][f"{lab}|{pt}"] = metrics3(pr, gw)
    OUT["wmc_info"] = WMC_INFO
    OUT["H4"] = {"rho_hat_vs_one_world_macro": pdiff_macro(wi, wc, [x == g for x, g in zip(w_hat, gw)], [x == g for x, g in zip(w_one, gw)], gw),
                 "rho_hat_vs_one_world_acc": pdiff(wi, wc, [x == g for x, g in zip(w_hat, gw)], [x == g for x, g in zip(w_one, gw)]),
                 "unjustified_no_wmc_minus_v4": pdiff(wi, wc, unj(wm), unj(w_hat))}
    log("H4 done")
    # ablations and baselines are appended by run_ablations / load_baselines (see below)
    OUT["ablations"] = run_ablations(ctx, a, b_, T_)
    log("ablations done")
    OUT["baselines"] = load_baselines()
    OUT["H1"] = h1(pred, T_)
    global ATTR_P, ATTR_THR
    ATTR_P, ATTR_THR = fit_attr()
    log("attr fitted; bool")
    t = select_t_bool(ctx); bv = run_bool(ctx, t); Tb = qs("bool_v4", "test")
    OUT["bool_v4"] = {"t": t, "acc": 100 * float(np.mean([(x == "YES") == q["gold"] for x, q in zip(bv, Tb)]))}
    log("bool done; smt")
    for b in ("count_v4", "attr_v4"):
        Tq = qs(b, "test"); OUT[b] = metrics3(run_smt(b, ctx), [q["gold3"] for q in Tq])
    if E["owl_lvis"]: log("lvis"); OUT["partialmix_lvis"] = run_lvis(lvis_ctx())
    log("smt done; H3/H5")
    OUT["H3"] = h3(); OUT["H3"]["tost"] = h3_tost(ctx, t); OUT["H5"] = h5()
    OUT["holm"] = holm({k: v for k, v in (("H1", (OUT["H1"] or {}).get("p_one_sided")), ("H2", OUT["H2"]["p_below_bound"]),
                                         ("H4", max(OUT["H4"]["rho_hat_vs_one_world_macro"]["p_one_sided"], OUT["H4"]["unjustified_no_wmc_minus_v4"]["p_one_sided"])),
                                         ("H3", (OUT["H3"].get("qwen25_32b_cegtr_vs_qwen25_32b_b2cot") or {}).get("p_one_sided"))) if v is not None})

# =============================== PartialMix-LVIS (1,203 LVIS leaves) ===============================
def lvis_ctx(alpha=ALPHA):
    """pooled calibrator on (m7_lvis margin, owl_lvis score) fitted on CAL-FIT pairs with a federated LVIS label (positive / verified
    negative; unlabelled pairs are not used); pooled CRC thresholds and pooled Venn-Abers on the labelled CAL-CONF pairs (1,203 leaves are
    too many for per-leaf calibration)."""
    def x(i, l): return [E["m7_lvis"].get(i, {}).get("m", {}).get(l, 0.0), E["owl_lvis"].get(i, {}).get("s", {}).get(l, 0.0)]
    def labelled(imgs):
        for i in imgs:
            pos, neg = set(LB["lvis_pos"][str(i)]), set(LB["lvis_neg"][str(i)])
            for l in sorted(pos | neg): yield i, l, int(l in pos)
    X, Y = [], []
    for i, l, y in labelled(CALFIT): X.append(x(i, l)); Y.append(y)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(np.array(X), np.array(Y)); memo = {}
    def p(i, l):
        if (i, l) not in memo: memo[(i, l)] = float(lr.predict_proba([x(i, l)])[0, 1])
        return memo[(i, l)]
    cs, cy = [], []
    for i, l, y in labelled(CALCONF): cs.append(p(i, l)); cy.append(y)
    thr = crc_thresholds(cs, cy, alpha); vm = {}
    def iv(i, l):
        if (i, l) not in vm: vm[(i, l)] = venn_abers_table(cs, cy, [p(i, l)])[0]
        return vm[(i, l)]
    return {"p": p, "thr": collections.defaultdict(lambda: thr), "iv": iv}
def run_lvis(ctx):
    o = onto("partialmix_lvis")["ontology"]; C = Compiler(tb(o), LVIS); one = lambda c: 1.0
    form = lambda q: concept_formula(C, q["category"])
    qd = [q for q in qs("partialmix_lvis", "dev") if q["image_id"] in set(CALCONF)]; best = None; grid = [k / 20 for k in range(21)]
    fd = {id(q): form(q) for q in qd}
    for a in grid:
        for b_ in grid:
            if b_ > a: continue
            acc = np.mean([(ground_v4(fd[id(q)], q["image_id"], ctx, one, a, b_)[0] if fd[id(q)] is not None else "REJECTED") == q["gold3"] for q in qd])
            if best is None or acc > best[0] + 1e-12: best = (acc, a, b_)
    T_ = qs("partialmix_lvis", "test"); out = {"ab_selected": [best[1], best[2]]}
    for tier in ("hybrid", "certified"):
        pr = [(ground_v4(f, q["image_id"], ctx, one, best[1], best[2], tier=tier)[0] if (f := form(q)) is not None else "REJECTED") for q in T_]
        out[tier] = metrics3(pr, [q["gold3"] for q in T_])
    return out
# =============================== other benchmarks ===============================
def run_bool(ctx, t):
    o = onto("bool_v4")["ontology"]; C = Compiler(tb(o), COCO); out = []
    for q in qs("bool_v4", "test"):
        f = concept_formula(C, q["category"]); out.append(ground_v4(f, q["image_id"], ctx, lambda c: 1.0, None, None, forced=True, t=t)[0] if f is not None else "REJECTED")
    return out
def select_t_bool(ctx):
    o = onto("bool_v4")["ontology"]; C = Compiler(tb(o), COCO); qd = [q for q in qs("bool_v4", "dev") if q["image_id"] in set(CALCONF)]; best = None
    for t in [k / 20 for k in range(1, 20)]:
        acc = np.mean([(ground_v4(concept_formula(C, q["category"]), q["image_id"], ctx, lambda c: 1.0, None, None, forced=True, t=t)[0] == "YES") == q["gold"] for q in qd])
        if best is None or acc > best[0] + 1e-12: best = (acc, t)
    return best[1]
def count_intervals(i, thr_box, q_lo, q_hi):
    """per COCO leaf: [max(0, k - q_lo), k + q_hi] where k = # OWLv2-large boxes >= thr_box; conformal residual quantiles from CAL-CONF."""
    b = E["owl_coco"].get(i, {}).get("b", {}); out = {}
    for c in COCO:
        k = sum(x >= thr_box for x in b.get(c, [])); out[c] = (max(0, k - q_lo[k > 0]), k + q_hi[k > 0])
    return out
def fit_counts():
    """box threshold on CAL-FIT (min mean abs error vs COCO counts); split-conformal residual quantiles on CAL-CONF, stratified by k>0."""
    def k_of(i, c, t): return sum(x >= t for x in E["owl_coco"].get(i, {}).get("b", {}).get(c, []))
    cnt = lambda i, c: LB["counts"][str(i)].get(c, 0)
    ts = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    t = min(ts, key=lambda t: np.mean([abs(k_of(i, c, t) - cnt(i, c)) for i in CALFIT for c in COCO]))
    res = {False: ([], []), True: ([], [])}
    for i in CALCONF:
        for c in COCO:
            if c in LB["crowd"][str(i)]: continue
            k = k_of(i, c, t); r = cnt(i, c) - k; res[k > 0][0].append(max(0, -r)); res[k > 0][1].append(max(0, r))
    def q(xs):
        n = len(xs); return int(np.sort(xs)[min(n - 1, int(math.ceil((n + 1) * (1 - ALPHA / 2))) - 1)]) if n else 0
    return t, {g: q(res[g][0]) for g in res}, {g: q(res[g][1]) for g in res}
def run_smt(b, ctx):
    o = onto(b)["ontology"]; T_ = tb(o); tbox_t, q_lo, q_hi = fit_counts(); out = []
    for q in qs(b, "test"):
        i = q["image_id"]; ev = count_intervals(i, tbox_t, q_lo, q_hi)
        for c in COCO:   # tighten with the leaf decision: a leaf decided F has count 0; decided T has count >= 1
            d = leaf_decision(ctx["p"](i, c), ctx["thr"][c])
            if d == "F": ev[c] = (0, 0)
            elif d == "T": ev[c] = (max(1, ev[c][0]), max(1, ev[c][1]))
        aev = {}
        if b == "attr_v4":
            for key, m in E["m7_attr"].get(i, {}).get("m", {}).items():
                col, c = key.split("|", 1); d = leaf_decision(ATTR_P(m), ATTR_THR)
                aev[(c, col)] = (1, None) if d == "T" else ((0, 0) if d == "F" else (0, None))
        out.append(thorough_value(T_, COCO, o[q["category"]]["formula"], ev, aev))
    return out
ATTR_P = None; ATTR_THR = (None, None)
def fit_attr():
    """attribute probes: logistic on margin (CAL-FIT, VG/COCO attribute gold where determinate), CRC on CAL-CONF."""
    def lab(i, key):
        col, c = key.split("|", 1); objs = [set(cs) for cc, cs in LB["vg_colours"][str(i)] if cc == c and LB["counts"][str(i)].get(c, 0) > 0]
        if any(col in cs for cs in objs): return 1
        n = LB["counts"][str(i)].get(c, 0)
        if n == 0 and c not in LB["crowd"][str(i)]: return 0
        if len(objs) >= n and all(objs): return 0
        return None
    X, Y = [], []
    for i in CALFIT:
        for key, m in E["m7_attr"].get(i, {}).get("m", {}).items():
            y = lab(i, key)
            if y is not None: X.append([m]); Y.append(y)
    if not X: return (lambda m: 0.5), (None, None)
    lr = LogisticRegression(max_iter=1000).fit(np.array(X), np.array(Y)); pf = lambda m: float(lr.predict_proba([[m]])[0, 1])
    s, y = [], []
    for i in CALCONF:
        for key, m in E["m7_attr"].get(i, {}).get("m", {}).items():
            yy = lab(i, key)
            if yy is not None: s.append(pf(m)); y.append(yy)
    return pf, crc_thresholds(s, y, ALPHA)
# =============================== H3: translators ===============================
def h3():
    """outputs/translate_<model>_<method>.json: {concept: {"formula": formula or null}} over Bool-V4, Count-V4, Attr-V4 concepts."""
    from ground_onto.exact_sat import equivalent
    refs = {}
    for b in ("bool_v4",):
        o = onto(b)["ontology"]; C = Compiler(tb(o), COCO)
        for k, v in o.items():
            if v.get("scene"): refs[k] = concept_formula(C, k)
    res = {}
    for p_ in sorted(glob.glob(f"{BLD}/translate_*.json")):
        name = os.path.basename(p_)[len("translate_"):-5]; tr = json.load(open(p_))
        res[name] = {k: (tr.get(k, {}).get("formula") is not None and refs[k] is not None and equivalent(tr[k]["formula"], refs[k])) for k in refs}
    out = {k: {"correct": sum(v.values()), "n": len(v)} for k, v in res.items()}
    for p_ in sorted(glob.glob(f"{BLD}/translate_*.json")):
        name = os.path.basename(p_)[len("translate_"):-5]; tr = json.load(open(p_))
        if name in out:
            out[name]["parsed"] = sum(tr.get(k, {}).get("formula") is not None for k in refs)
            out[name]["mean_rounds"] = float(np.mean([tr.get(k, {}).get("rounds", 0) or 0 for k in refs]))
            out[name]["gen_tokens_mean"] = float(np.mean([tr.get(k, {}).get("gen_tokens", 0) or 0 for k in refs]))
    # descriptive (not in the H3 test): Count-V4 / Attr-V4 fragment translations, exact SMT equivalence under the T-box
    from fragment_v4.smt import equivalent_smt
    for p_ in sorted(glob.glob(f"{BLD}/fragtranslate_*__*.json")):
        name, b = os.path.basename(p_)[len("fragtranslate_"):-5].split("__"); o = onto(b)["ontology"]; T_ = tb(o); tr = json.load(open(p_))
        ks = [k for k, v in o.items() if "formula" in v]
        ok = [tr.get(k, {}).get("formula") is not None and equivalent_smt(T_, COCO, tr[k]["formula"], o[k]["formula"]) for k in ks]
        out[f"fragment:{b}:{name}"] = {"correct": int(sum(ok)), "n": len(ks), "parsed": sum(tr.get(k, {}).get("formula") is not None for k in ks)}
    pairs = [(a, b) for a in res for b in res if a.endswith("_cegtr") and b == a.replace("_cegtr", "_b2cot")]
    from scipy.stats import binomtest
    for a, b in pairs:
        n01 = sum(res[a][k] and not res[b][k] for k in refs); n10 = sum(res[b][k] and not res[a][k] for k in refs)
        out[f"{a}_vs_{b}"] = {"cegtr_only": n01, "b2cot_only": n10, "p_one_sided": float(binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue) if n01 + n10 else 1.0}
    return out
# =============================== H5: panel / human agreement ===============================
def h5():
    items = json.load(open("/home/tahirahmad/GROUND_project/GROUND_V4/benchmarks_v4/annotation/items.json")); gold = {it["item_id"]: it["formal_gold"] for it in items}
    mp = {"YES": "YES", "NO": "NO", "CANNOT_DECIDE": "UNKNOWN"}; out = {}
    for p_ in sorted(glob.glob(f"{BLD}/panel_*.jsonl")) + sorted(glob.glob(f"{OV}/human_*.json")):
        name = os.path.basename(p_).split(".")[0]
        A = {json.loads(l)["item_id"]: json.loads(l)["answer"] for l in open(p_)} if p_.endswith(".jsonl") else {k: v["answer"] for k, v in json.load(open(p_)).items()}
        ks = [k for k in gold if k in A]; g = [gold[k] for k in ks]; a = [mp.get(A[k], "UNPARSED") for k in ks]
        cm = collections.Counter(zip(g, a)); out[name] = {"n": len(ks), "confusion": {f"{x}->{y}": n for (x, y), n in cm.items()}, "kappa_all": kappa(g, a),
                                                          "kappa_determinate": kappa([x for x in g if x != "UNKNOWN"], [y for x, y in zip(g, a) if x != "UNKNOWN"]),
                                                          "agreement_unknown": float(np.mean([y == "UNKNOWN" for x, y in zip(g, a) if x == "UNKNOWN"])) if "UNKNOWN" in g else None}
    return out
def kappa(a, b):
    if not a: return None
    labs = sorted(set(a) | set(b)); n = len(a); po = np.mean([x == y for x, y in zip(a, b)]); pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return float((po - pe) / (1 - pe)) if pe < 1 else None
def wmc_three(b, ctx, target_cov):
    """WMC baseline with the SAME information as GROUND-V4 but as point probabilities: calibrated leaf probabilities; each external name gets
    p_m = 1 - (1 - rho_hat_X) * prod_h (1 - pbar_h), pbar_h the midpoint of hyponym h's Venn-Abers interval; exact weighted model count;
    symmetric thresholds (YES if P > 0.5 + d, NO if P <= 0.5 - d) with d chosen so that its coverage matches target_cov (predictions only,
    never labels)."""
    o = onto(b)["ontology"]; C = Compiler(tb(o), COCO); Q = qs(b, "test"); B = []
    for q in Q:
        f = concept_formula(C, q["category"]); i = q["image_id"]
        if f is None: B.append(None); continue
        iv = {}
        for v in _vars(f):
            if v.startswith("?"):
                concept = v[1:].replace("other kinds of ", "").replace(" not listed", ""); prod = 1.0
                for h in HYPO.get(concept, []): lo, hi = hyp_interval(i, h, None); prod *= 1.0 - (lo + hi) / 2
                pm = 1.0 - (1.0 - rho_hat(concept)[0]) * prod; iv[v] = (pm, pm)
            else: iv[v] = (ctx["p"](i, v),) * 2
        try: B.append(credal_bounds(f, iv))
        except CredalBudgetError: B.append(None)
    best = None
    for d in np.linspace(0, 0.5, 501):
        pr = ["ERROR" if x is None else ("YES" if x[0] > 0.5 + d else "NO" if x[1] <= 0.5 - d else "UNKNOWN") for x in B]
        c = np.mean([p_ in ("YES", "NO") for p_ in pr])
        if best is None or abs(c - target_cov) < best[0]: best = (abs(c - target_cov), pr, float(d), float(c))
    WMC_INFO[b] = {"d": best[2], "coverage": best[3], "target": float(target_cov)}
    return best[1]
WMC_INFO = {}
def leafwise(b, p, decide, semantics="exact", split="test", only=None):
    """answers from per-leaf decisions decide(prob) in {T, F, U} (external names undetermined), evaluated with eval3(semantics)."""
    o = onto(b)["ontology"]; C = Compiler(tb(o), COCO); out = []
    for q in (only if only is not None else qs(b, split)):
        f = concept_formula(C, q["category"])
        if f is None: out.append("REJECTED"); continue
        dec = {v: decide(p(q["image_id"], v)) for v in _vars(f) if not v.startswith("?")}
        out.append({T: "YES", F: "NO", U: "UNKNOWN"}[eval3(f, dec, semantics)])
    return out
def leafwise_crc_kleene(ctx):
    """certified tier with plain strong-Kleene evaluation instead of the exact supervaluation (same CRC leaf decisions)."""
    o = onto("partialmix_h")["ontology"]; C = Compiler(tb(o), COCO); out = []
    for q in qs("partialmix_h", "test"):
        f = concept_formula(C, q["category"])
        if f is None: out.append("REJECTED"); continue
        dec = {v: {"T": T, "F": F, "U": U}[leaf_decision(ctx["p"](q["image_id"], v), ctx["thr"][v])] for v in _vars(f) if not v.startswith("?")}
        out.append({T: "YES", F: "NO", U: "UNKNOWN"}[eval3(f, dec, "kleene")])
    return out
def run_ablations(ctx, a, b_, T_):
    gold = [q["gold3"] for q in T_]; out = {}
    # pre-registered ablations implemented after the lock and before any model output (V4_PROGRESS, 2026-10-14)
    out["crisp_0.5"] = metrics3(leafwise("partialmix_h", ctx["p"], lambda x: T if x > 0.5 else F), gold)
    qd = [q for q in qs("partialmix_h", "dev") if q["image_id"] in set(CALCONF)]; best = None
    for t in [k / 100 for k in range(5, 50, 5)]:   # V3-style symmetric band [t, 1 - t] on calibrated probabilities, t selected on CAL-CONF
        acc = np.mean([x == q["gold3"] for x, q in zip(leafwise("partialmix_h", ctx["p"], lambda x, t=t: T if x >= 1 - t else (F if x <= t else U), only=qd), qd)])
        if best is None or acc > best[0] + 1e-12: best = (acc, t)
    out["v3_band"] = metrics3(leafwise("partialmix_h", ctx["p"], lambda x, t=best[1]: T if x >= 1 - t else (F if x <= t else U)), gold); out["v3_band"]["band_t"] = best[1]
    out["strong_kleene"] = metrics3(leafwise_crc_kleene(ctx), gold)
    out["rho_one"] = metrics3([r[0] for r in run_bench("partialmix_h", ctx=ctx, rho_mode="one", a=a, b_=b_)], gold)
    cov = np.mean([r[0] in ("YES", "NO") for r in run_bench("partialmix_h", ctx=ctx, a=a, b_=b_)])
    out["wmc_matched"] = metrics3(wmc_three("partialmix_h", ctx, cov), gold)
    out["certified_only"] = metrics3([r[0] for r in run_bench("partialmix_h", ctx=ctx, a=a, b_=b_, tier="certified")], gold)
    out["frechet"] = metrics3([r[0] for r in run_bench("partialmix_h", ctx=ctx, a=a, b_=b_, frechet=True)], gold)
    for al in (0.01, 0.02, 0.1):
        c2 = dict(ctx, thr=crc_per_leaf(ctx["p"], al)); out[f"alpha_{al}"] = metrics3([r[0] for r in run_bench("partialmix_h", ctx=c2, a=a, b_=b_)], gold)
    for srcs in (("m7",), ("m7", "owl"), ("m7", "owl", "gdino"), ("q3",)):
        if srcs == ("q3",) and not E["q3_coco"]: continue
        p2 = P(srcs); c2 = {"p": p2, "thr": crc_per_leaf(p2, ALPHA), "iv": va_per_leaf(p2)}
        out["sources_" + "+".join(srcs)] = metrics3([r[0] for r in run_bench("partialmix_h", ctx=c2, a=a, b_=b_)], gold)
    return out
def load_baselines():
    """baseline output files outputs/<name>__<bench>.jsonl, one row per question: {"image_id","category","answer": YES|NO|UNKNOWN} (generation),
    {"samples": [...]} (self-consistency -> majority; ties broken by first occurrence), or {"m_bin": float, "tri": {...}} (scored: binary
    threshold chosen on DEV; three-way = argmax). Gold: gold3 (world gold for PartialMix-W; binary gold for Bool-V4, where UNKNOWN or an
    unparsed answer counts as wrong). A file that does not cover every TEST question is reported as incomplete, never scored."""
    out = {}; K = lambda q: (q["image_id"], q["category"])
    for b in ("partialmix_h", "partialmix_w", "partialmix_lvis", "count_v4", "attr_v4", "bool_v4"):
        T_ = qs(b, "test"); D_ = qs(b, "dev"); ob = out.setdefault(b, {})
        gk = "gold3_world" if b == "partialmix_w" else "gold3"
        gold = [("YES" if q["gold"] else "NO") for q in T_] if b == "bool_v4" else [q[gk] for q in T_]
        dgold = lambda q: (q["gold"] if b == "bool_v4" else q[gk] == "YES")
        for p_ in sorted(glob.glob(f"{BLD}/*__{b}.jsonl")):
            name = os.path.basename(p_).split("__")[0]
            if "_smoke" in name: continue
            R = {}
            for l in open(p_): r = json.loads(l); R[(r["image_id"], r["category"])] = r
            if not R or not all(K(q) in R for q in T_): ob[name] = {"incomplete": True, "n_rows": len(R)}; continue
            r0 = next(iter(R.values()))
            if "answer" in r0 or "samples" in r0:
                def ans(r):
                    if r.get("samples"):
                        c = collections.Counter(x for x in r["samples"] if x); return c.most_common(1)[0][0] if c else "UNPARSED"
                    return r.get("answer") or "UNPARSED"
                pred = [ans(R[K(q)]) for q in T_]
            else:
                ds = [q for q in D_ if K(q) in R]; sc = [R[K(q)]["m_bin"] for q in ds]; y = [dgold(q) for q in ds]
                ts = sorted(set(np.round(sc, 4))); t = max(ts, key=lambda t: np.mean([(x > t) == yy for x, yy in zip(sc, y)])) if ts else 0.0
                pred = [("YES" if R[K(q)]["m_bin"] > t else "NO") for q in T_]
                if "tri" in r0 and b != "bool_v4":
                    ob[name + "[three-way]"] = metrics3([max(("YES", "NO", "UNKNOWN"), key=lambda k: R[K(q)]["tri"][k.lower()]) for q in T_], gold)
            ob[name] = metrics3(pred, gold); ob[name]["_pred"] = pred
    return out
def h1(pred, T_):
    """GROUND-V4 vs the best reasoning-tuned 32B reasoning-only model (corrected prompt, self-consistency); the competitor is chosen by
    accuracy on the CAL-CONF questions of PartialMix-H DEV (never on TEST)."""
    D_ = [q for q in qs("partialmix_h", "dev") if q["image_id"] in set(CALCONF)]; K = lambda q: (q["image_id"], q["category"]); best = None
    for p_ in sorted(glob.glob(f"{BLD}/reason_sc_*_corrected__partialmix_h.jsonl")):
        name = os.path.basename(p_).split("__")[0]; R = {}
        if "_oracle" in name or "_smoke" in name: continue   # oracle-leaves rows are upper bounds, not competitors
        for l in open(p_): r = json.loads(l); R[(r["image_id"], r["category"])] = r
        def ans(r):
            c = collections.Counter(x for x in (r.get("samples") or [r.get("answer")]) if x); return c.most_common(1)[0][0] if c else "UNPARSED"
        if not all(K(q) in R for q in D_ + T_): continue
        dacc = np.mean([ans(R[K(q)]) == q["gold3"] for q in D_])
        if best is None or dacc > best[0]: best = (dacc, name, [ans(R[K(q)]) for q in T_])
    if best is None: return None
    gold = [q["gold3"] for q in T_]; imgs = [q["image_id"] for q in T_]; cats = [q["category"] for q in T_]
    return {"against": best[1], "calconf_acc": 100 * float(best[0]), **pdiff(imgs, cats, [p_ == g for p_, g in zip(pred, gold)], [p_ == g for p_, g in zip(best[2], gold)])}
def h3_tost(ctx, t):
    """accuracy of GROUND-V4 on Bool-V4 TEST with CEGTR formulas vs reference formulas: TOST within +-1 point (90% two-way bootstrap CI)."""
    out = {}
    o = onto("bool_v4")["ontology"]; C = Compiler(tb(o), COCO); Tb = qs("bool_v4", "test"); imgs = [q["image_id"] for q in Tb]; cats = [q["category"] for q in Tb]
    ref = [(ground_v4(concept_formula(C, q["category"]), q["image_id"], ctx, lambda c: 1.0, None, None, forced=True, t=t)[0] == "YES") == q["gold"] for q in Tb]
    for p_ in sorted(glob.glob(f"{BLD}/translate_*_cegtr.json")):
        tr = json.load(open(p_)); name = os.path.basename(p_)[len("translate_"):-5]
        def ok(q):
            f = (tr.get(q["category"]) or {}).get("formula")
            if f is None: return (False == q["gold"])                      # no formula: answer NO
            return (ground_v4(f, q["image_id"], ctx, lambda c: 1.0, None, None, forced=True, t=t)[0] == "YES") == q["gold"]
        cg = [ok(q) for q in Tb]; d = np.asarray(cg, float) - np.asarray(ref, float); bs = boot2(imgs, cats, d)
        lo, hi = 100 * float(np.percentile(bs, 5)), 100 * float(np.percentile(bs, 95))
        out[name] = {"delta": 100 * float(d.mean()), "ci90": [lo, hi], "equivalent_within_1pt": bool(lo > -1.0 and hi < 1.0)}
    return out
def holm(ps):
    ks = sorted(ps, key=ps.get); out = {}; run = 0.0
    for j, k in enumerate(ks): run = max(run, min(1.0, (len(ks) - j) * ps[k])); out[k] = run
    return out
if __name__ == "__main__":
    main()
    for bb in OUT.get("baselines", {}).values():
        for v in bb.values():
            if isinstance(v, dict): v.pop("_pred", None)
    os.makedirs(os.path.dirname(RES), exist_ok=True); json.dump(OUT, open(RES, "w"), indent=1, default=float); print(json.dumps({k: v for k, v in OUT.items() if k != "baselines"}, indent=1, default=float)[:4000])
