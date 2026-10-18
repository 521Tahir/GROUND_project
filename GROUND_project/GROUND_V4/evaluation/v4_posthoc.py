"""GROUND-V4 descriptive tables T8 (VLM-panel validation) and T9 (renaming), and the panel-gold column of T1. Not confirmatory; run once
after v4_confirmatory.py, reading its operating points from the confirmatory JSON (never re-selecting them).
T8  for each panel model and for the panel majority (>= 2 of 3; otherwise no majority): confusion against the formal gold, Cohen's kappa
    (all items / determinate items), agreement on UNKNOWN, pairwise kappa between panel models, and disagreement with the formal gold broken
    down by item pattern (benchmark family and gold state).
T1  panel-gold column: every method that answers the 900 validation items scored against the panel majority where one exists.
T9  every complete method on PartialMix-H / PartialMix-W / Bool-V4 TEST broken down by name condition (real / neutral / misleading / nonce);
    95% image-cluster bootstrap CIs (10,000 resamples) per cell.
Writes GROUND_V4/results/v4_posthoc.json."""
import json, os, sys, glob, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_confirmatory as vc
if os.environ.get("OC_V4_PH_DRY"):   # dry run: every "test" read is redirected to DEV, so TEST is never touched before the confirmatory run
    _qs = vc.qs; vc.qs = lambda b, sp: _qs(b, "dev")
CONF = json.load(open(os.environ.get("OC_V4_RES", "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_confirmatory.json")))
RES = os.environ.get("OC_V4_PH_RES", "/home/tahirahmad/GROUND_project/GROUND_V4/results/v4_posthoc.json"); NB = vc.NB; RNG = np.random.default_rng(0)
ITEMS = json.load(open("/home/tahirahmad/GROUND_project/GROUND_V4/benchmarks_v4/annotation/items.json")); MP = {"YES": "YES", "NO": "NO", "CANNOT_DECIDE": "UNKNOWN"}
OUT = {}
# ---------------- GROUND-V4 predictions at the confirmatory operating points ----------------
p = vc.P(); ctx = {"p": p, "thr": vc.crc_per_leaf(p, vc.ALPHA), "iv": vc.va_per_leaf(p)}; vc.HYP_VA = vc.make_hyp_va()
a, b_ = CONF["ab_selected"]; ah, bh = CONF["ab_world"]["rho_hat"]
RB = vc.run_bench("partialmix_h", ctx=ctx, a=a, b_=b_)
# H2 in the form the theorem bounds (descriptive): P(certified AND wrong) over ALL TEST questions vs the mean of |leaves(f)| * alpha over all
# questions with a compiled formula (the locked H2 compares the conditional error among certified answers with the bound; both are reported)
_Tq = vc.qs("partialmix_h", "test"); _C = vc.Compiler(vc.tb(vc.onto("partialmix_h")["ontology"]), vc.COCO); _fs = [vc.concept_formula(_C, q["category"]) for q in _Tq]
OUT["H2_joint"] = {"n_questions": len(_Tq), "certified_wrong": int(sum(r[1] and r[0] != q["gold3"] for r, q in zip(RB, _Tq))),
                   "realised": float(np.mean([bool(r[1] and r[0] != q["gold3"]) for r, q in zip(RB, _Tq)])),
                   "mean_bound": float(np.mean([vc.answer_risk_bound(len([v for v in vc._vars(f) if not v.startswith("?")]), vc.ALPHA) for f in _fs if f is not None]))}
OURS = {"partialmix_h": [r[0] for r in RB],
        "partialmix_w": [r[0] for r in vc.run_bench("partialmix_w", ctx=ctx, a=ah, b_=bh)]}
OURS["bool_v4"] = vc.run_bool(ctx, CONF["bool_v4"]["t"])
vc.ATTR_P, vc.ATTR_THR = vc.fit_attr()
for b in ("count_v4", "attr_v4"): OURS[b] = vc.run_smt(b, ctx)
if CONF.get("partialmix_lvis"):
    lc = vc.lvis_ctx(); Cl = vc.Compiler(vc.tb(vc.onto("partialmix_lvis")["ontology"]), vc.LVIS); la, lb = CONF["partialmix_lvis"]["ab_selected"]
    OURS["partialmix_lvis"] = [(vc.ground_v4(f, q["image_id"], lc, lambda c: 1.0, la, lb)[0] if (f := vc.concept_formula(Cl, q["category"])) is not None else "REJECTED")
                               for q in vc.qs("partialmix_lvis", "test")]
BASE = vc.load_baselines()
# ---------------- pre-registered probabilistic-logic and abstention baselines (PREREGISTRATION §baselines; same evidence as GROUND-V4) ----------------
# All selection on DEV (CAL-CONF thresholds / CAL-FIT training), never on TEST. Implemented after the lock; see V4_PROGRESS.
from credal.credal import _tree_p
from sklearn.linear_model import LogisticRegression as _LR
def _gk(b): return (lambda q: "YES" if q["gold"] else "NO") if b == "bool_v4" else (lambda q: q["gold3_world" if b == "partialmix_w" else "gold3"])
def _iv_point(f, i):
    iv = {}; cr = {}
    for v in vc._vars(f):
        if v.startswith("?"):
            c = v[1:].replace("other kinds of ", "").replace(" not listed", ""); hs = [vc.hyp_interval(i, h, None) for h in vc.HYPO.get(c, [])]; prod = 1.0
            for lo, hi in hs: prod *= 1.0 - (lo + hi) / 2
            pm = 1.0 - (1.0 - vc.rho_hat(c)[0]) * prod; iv[v] = (pm, pm); cr[v] = vc.external_interval(hs, vc.rho_hat(c)[0])
        else: x = ctx["p"](i, v); iv[v] = (x, x); cr[v] = ctx["iv"](i, v)
    return iv, cr
FEAT = {}
def qfeat(b, q):
    key = (b, q["image_id"], q["category"])
    if key not in FEAT:
        f = FORMS[b].get(q["category"])
        if f is None: FEAT[key] = None
        else:
            iv, cr = _iv_point(f, q["image_id"]); pt = {v: x[0] for v, x in iv.items()}
            try: lo, hi = vc.credal_bounds(f, cr)
            except vc.CredalBudgetError: lo, hi = 0.0, 1.0
            FEAT[key] = {"wmc": vc.wmc(f, pt), "noisy_or": _tree_p(f, pt, {}), "lo": lo, "hi": hi, "n": len(iv), "open": float(any(v.startswith("?") for v in iv)), "f": f}
    return FEAT[key]
FORMS = {}
for b in ("partialmix_h", "partialmix_w", "bool_v4"):
    Cb = vc.Compiler(vc.tb(vc.onto(b)["ontology"]), vc.COCO); FORMS[b] = {k: vc.concept_formula(Cb, k) for k in vc.onto(b)["ontology"]}
CCQ = lambda b: [q for q in vc.qs(b, "dev") if q["image_id"] in set(vc.CALCONF)]; CFQ = lambda b: [q for q in vc.qs(b, "dev") if q["image_id"] in set(vc.CALFIT)]
def _score(b, pred, qq):
    g = [_gk(b)(q) for q in qq]; ok = np.array([x == y for x, y in zip(pred, g)], float)
    return float(np.mean(ok * vc.macro_w(g))) if b == "partialmix_w" else float(np.mean(ok))
def three(x, lo, hi): return "ERROR" if x is None else ("YES" if x > hi else "NO" if x <= lo else "UNKNOWN")
GRID = [k / 20 for k in range(21)]
EXTRA = {}
for b in ("partialmix_h", "partialmix_w", "bool_v4"):
    Tq = vc.qs(b, "test"); D = CCQ(b); EXTRA[b] = {}; binary = b == "bool_v4"
    val = lambda q, key: (None if qfeat(b, q) is None else qfeat(b, q)[key])
    # noisy-OR (product / noisy-OR composition, repeated leaves treated as independent occurrences); thresholds selected on CAL-CONF
    if binary: t = max(GRID, key=lambda t: _score(b, ["YES" if (val(q, "noisy_or") or 0) > t else "NO" for q in D], D)); EXTRA[b]["noisy_or"] = ["YES" if (val(q, "noisy_or") or 0) > t else "NO" for q in Tq]
    else:
        lo, hi = max(((l, h) for l in GRID for h in GRID if l <= h), key=lambda th: _score(b, [three(val(q, "noisy_or"), *th) for q in D], D))
        EXTRA[b]["noisy_or"] = [three(val(q, "noisy_or"), lo, hi) for q in Tq]
    # top-k: the k most probable COCO leaves of the image are present, all others (and external names) absent; k selected on CAL-CONF
    def topk_pred(q, k):
        f = FORMS[b].get(q["category"])
        if f is None: return "REJECTED"
        top = set(sorted(vc.COCO, key=lambda c: -ctx["p"](q["image_id"], c))[:k]); dec = {v: (vc.T if v in top else vc.F) for v in vc._vars(f)}
        return "YES" if vc.eval3(f, dec, "exact") == vc.T else "NO"
    kb = max(range(1, 16), key=lambda k: _score(b, [topk_pred(q, k) for q in D], D)); EXTRA[b]["top_k"] = [topk_pred(q, kb) for q in Tq]
    if not binary:
        # conformal selective prediction on the WMC point probability: answer YES/NO (P > 0.5) when |P - 0.5| >= lam, lam the smallest value with
        # (#selected-and-wrong on CAL-CONF + 1) / (n + 1) <= alpha (conformal risk control of the selective error)
        g = [_gk(b)(q) for q in D]; P = [val(q, "wmc") for q in D]; lam = None
        for l_ in np.linspace(0, 0.5, 501):
            err = sum(1 for x, y in zip(P, g) if x is not None and abs(x - 0.5) >= l_ and ("YES" if x > 0.5 else "NO") != y)
            if (err + 1) / (len(D) + 1) <= vc.ALPHA: lam = float(l_); break
        EXTRA[b]["conformal_selective"] = [("UNKNOWN" if (x := val(q, "wmc")) is None or lam is None or abs(x - 0.5) < lam else ("YES" if x > 0.5 else "NO")) for q in Tq]
        # trained three-way logistic head on DEV CAL-FIT question features (WMC point probability, credal bounds, #variables, open)
        F_ = lambda q: [val(q, "wmc"), val(q, "lo"), val(q, "hi"), val(q, "n"), val(q, "open")]
        Tr = [q for q in CFQ(b) if qfeat(b, q) is not None]
        if len({_gk(b)(q) for q in Tr}) >= 2:
            m = _LR(C=1.0, max_iter=5000).fit(np.array([F_(q) for q in Tr]), [_gk(b)(q) for q in Tr])
            EXTRA[b]["threeway_head"] = [("REJECTED" if qfeat(b, q) is None else str(m.predict(np.array([F_(q)]))[0])) for q in Tq]
    print("extra baselines", b, sorted(EXTRA[b]), flush=True)
# confidence abstention at matched coverage: the in-context B1 scored baselines abstain on the least confident questions (|binary margin|)
# until their coverage equals GROUND-V4's TEST coverage on the same benchmark (predictions only)
for b in ("partialmix_h", "partialmix_w"):
    Tq = vc.qs(b, "test"); cov = float(np.mean([x in ("YES", "NO") for x in (OURS.get(b) or [])])) if OURS.get(b) else None
    for src in sorted(glob.glob(f"{vc.BLD}/incontext_*_B1__{b}.jsonl")):
        nm = os.path.basename(src).split("__")[0]; Rw = {(json.loads(l)["image_id"], json.loads(l)["category"]): json.loads(l) for l in open(src)}
        if cov is None or not all((q["image_id"], q["category"]) in Rw for q in Tq): continue
        m_ = np.array([Rw[(q["image_id"], q["category"])]["m_bin"] for q in Tq]); keep = np.argsort(-np.abs(m_))[:int(round(cov * len(Tq)))]; ks = set(keep.tolist())
        EXTRA[b][f"{nm}_conf_abstain"] = [("YES" if m_[k] > 0 else "NO") if k in ks else "UNKNOWN" for k in range(len(Tq))]
OUT["extra_baselines"] = {b: {k: vc.metrics3(v, [_gk(b)(q) for q in vc.qs(b, "test")]) for k, v in d.items()} for b, d in EXTRA.items()}
for b, d in EXTRA.items():
    for k, v in d.items(): BASE.setdefault(b, {})[k] = {"_pred": v}
def preds(b):
    out = {"GROUND-V4": OURS[b]} if b in OURS else {}
    for k, v in BASE.get(b, {}).items():
        if isinstance(v, dict) and "_pred" in v: out[k] = v["_pred"]
    return out
def gold(b, q): return ("YES" if q["gold"] else "NO") if b == "bool_v4" else q["gold3_world" if b == "partialmix_w" else "gold3"]
def boot_ci(imgs, ok):
    imgs = np.asarray(imgs); ok = np.asarray(ok, float); u, inv = np.unique(imgs, return_inverse=True)
    s = np.bincount(inv, ok, len(u)); n = np.bincount(inv, None, len(u)); bs = []
    for _ in range(NB):
        w = np.bincount(RNG.integers(0, len(u), len(u)), minlength=len(u)); bs.append((w * s).sum() / max(1, (w * n).sum()))
    return [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
# ---------------- T1 / T2 confidence intervals: accuracy per method (image-cluster bootstrap) and GROUND-V4 minus method (two-way) ----------------
CI = {}
for b in ("partialmix_h", "partialmix_w", "partialmix_lvis", "bool_v4", "count_v4", "attr_v4"):
    Tq = vc.qs(b, "test"); imgs = [q["image_id"] for q in Tq]; cats = [q["category"] for q in Tq]; g = [gold(b, q) for q in Tq]; CI[b] = {}
    P_ = preds(b); ours_ok = [x == y for x, y in zip(P_["GROUND-V4"], g)] if "GROUND-V4" in P_ else None
    for meth, pr in P_.items():
        ok = [x == y for x, y in zip(pr, g)]; CI[b][meth] = {"acc": 100 * float(np.mean(ok)), "ci95": boot_ci(imgs, ok)}
        if ours_ok is not None and meth != "GROUND-V4": CI[b][meth]["ground_minus_method"] = vc.pdiff(imgs, cats, ours_ok, ok)
    print("CI", b, len(CI[b]), flush=True)
OUT["T1_ci"] = CI
# ---------------- error taxonomy (paper §Analysis, TA_error_taxonomy): every wrong PartialMix-H TEST answer (formal gold) in exactly one class ----------------
# precedence translation > perception > determinacy > interpretation. Translation: no PartialMix-H method uses a translated formula (all
# evaluate or are told the reference definitions), so it is not applicable (None). Perception, on the COCO leaves of the question's reference
# formula against the exhaustive COCO labels (external names carry no leaf annotation): the system and the baselines computed from the same
# calibrated evidence (posthoc extra baselines) -- some CRC leaf decision is false-determinate or some Venn-Abers leaf interval lies entirely on
# the wrong side of 1/2; reasoning-only baselines -- a leaf decision they received (leaf_decisions_v4.json; gold labels for *_oracle) is
# false-determinate. Determinacy: a determinate answer where the gold is UNKNOWN, or UNKNOWN where the gold is determinate. In-context MLLMs
# expose no leaf evidence: their errors are split into determinacy and other only.
_DEC = json.load(open(f"{vc.OV}/leaf_decisions_v4.json"))["decisions"]; _FH = FORMS["partialmix_h"]
def _wrong_dec(d, y): return (d == "T" and not y) or (d == "F" and y)
def _perc_system(q):
    i = q["image_id"]; f = _FH.get(q["category"])
    for v in ([] if f is None else sorted(x for x in vc._vars(f) if not x.startswith("?"))):
        y = vc.coco_y(i, v); lo, hi = ctx["iv"](i, v)
        if _wrong_dec(vc.leaf_decision(ctx["p"](i, v), ctx["thr"][v]), y) or (y and hi < 0.5) or (not y and lo > 0.5): return True
    return False
def _perc_reason(q):
    f = _FH.get(q["category"]); dec = _DEC[str(q["image_id"])]
    return any(_wrong_dec(dec[v], vc.coco_y(q["image_id"], v)) for v in ([] if f is None else vc._vars(f)) if not v.startswith("?"))
def _group(meth):
    if meth == "GROUND-V4" or meth in EXTRA.get("partialmix_h", {}) and not meth.startswith("incontext"): return "system_evidence"
    if meth.startswith("reason"): return "reasoning_oracle" if "_oracle" in meth else "reasoning"
    return "incontext"
_Tq = vc.qs("partialmix_h", "test"); TAX = {}
for meth, pr in preds("partialmix_h").items():
    grp = _group(meth); cl = collections.Counter(); nerr = 0
    for x, q in zip(pr, _Tq):
        g = q["gold3"]
        if x == g: continue
        nerr += 1; det = (x in ("YES", "NO") and g == "UNKNOWN") or (x == "UNKNOWN" and g in ("YES", "NO"))
        perc = None if grp in ("incontext", "reasoning_oracle") else (_perc_system(q) if grp == "system_evidence" else _perc_reason(q))
        cl["perception" if perc else "determinacy" if det else ("other" if grp == "incontext" else "interpretation")] += 1
    TAX[meth] = {"group": grp, "n": len(_Tq), "errors": nerr, "translation": None, "perception": None if grp == "incontext" else cl["perception"],
                 "determinacy": cl["determinacy"], "interpretation": None if grp == "incontext" else cl["interpretation"], "other": cl["other"] if grp == "incontext" else None}
OUT["error_taxonomy"] = {"benchmark": "partialmix_h", "gold": "gold3", "methods": TAX}
print("error taxonomy", len(TAX), "methods", flush=True)
# ---------------- T9 ----------------
T9 = {}
for b in ("partialmix_h", "partialmix_w", "bool_v4"):
    Tq = vc.qs(b, "test"); conds = sorted({q.get("name_cond") for q in Tq}); T9[b] = {}
    for meth, pr in preds(b).items():
        T9[b][meth] = {}
        for c in conds:
            idx = [k for k, q in enumerate(Tq) if q.get("name_cond") == c]; ok = [pr[k] == gold(b, Tq[k]) for k in idx]
            T9[b][meth][c] = {"n": len(idx), "acc": 100 * float(np.mean(ok)), "ci95": boot_ci([Tq[k]["image_id"] for k in idx], ok)}
    print("T9", b, len(T9[b]), "methods", flush=True)
OUT["T9"] = T9
# ---------------- T8 ----------------
FG = {it["item_id"]: it["formal_gold"] for it in ITEMS}; META = {it["item_id"]: it for it in ITEMS}; PAN = {}
for p_ in sorted(glob.glob(f"{vc.BLD}/panel_*.jsonl")):
    nm = os.path.basename(p_)[len("panel_"):-6]
    if nm.endswith("_smoke"): continue
    PAN[nm] = {json.loads(l)["item_id"]: MP.get(json.loads(l)["answer"], "UNPARSED") for l in open(p_)}
def pattern(it):
    q = next((x for x in vc.qs(it["bench"], "dev") + vc.qs(it["bench"], "test") if x["image_id"] == it["image_id"] and x["category"] == it["item_id"].split("|", 2)[2]), {})
    return q.get("family", it["bench"])
PAT = {k: pattern(it) for k, it in META.items()}
def agreement(A):
    ks = [k for k in FG if k in A]; g = [FG[k] for k in ks]; x = [A[k] for k in ks]; cm = collections.Counter(zip(g, x))
    by = collections.defaultdict(lambda: [0, 0])
    for k in ks: by[f"{PAT[k]}|{FG[k]}"][0] += 1; by[f"{PAT[k]}|{FG[k]}"][1] += FG[k] != A[k]
    return {"n": len(ks), "confusion": {f"{u}->{v}": n for (u, v), n in sorted(cm.items())}, "kappa_all": vc.kappa(g, x),
            "kappa_determinate": vc.kappa([u for u in g if u != "UNKNOWN"], [v for u, v in zip(g, x) if u != "UNKNOWN"]),
            "agreement_unknown": float(np.mean([v == "UNKNOWN" for u, v in zip(g, x) if u == "UNKNOWN"])) if "UNKNOWN" in g else None,
            "disagreement_by_pattern": {k: {"n": n, "disagree": d} for k, (n, d) in sorted(by.items())}}
T8 = {nm: agreement(A) for nm, A in PAN.items()}
if len(PAN) >= 2:
    MAJ = {}
    for k in FG:
        votes = collections.Counter(A[k] for A in PAN.values() if k in A and A[k] != "UNPARSED"); top = votes.most_common(1)
        if top and top[0][1] >= 2: MAJ[k] = top[0][0]
    T8["panel_majority"] = agreement(MAJ); T8["panel_majority"]["items_with_majority"] = len(MAJ)
    names = sorted(PAN); T8["pairwise_kappa"] = {}
    for i_, x in enumerate(names):
        for y in names[i_ + 1:]:
            ks = [k for k in FG if k in PAN[x] and k in PAN[y]]; T8["pairwise_kappa"][f"{x}|{y}"] = vc.kappa([PAN[x][k] for k in ks], [PAN[y][k] for k in ks])
    # T1 panel-gold column: methods scored against the panel majority on the validation items
    PG = {}
    for b in ("partialmix_h", "bool_v4"):
        Tq = vc.qs(b, "test") + vc.qs(b, "dev"); pos = {(q["image_id"], q["category"]): k for k, q in enumerate(vc.qs(b, "test"))}
        its = [it for it in ITEMS if it["bench"] == b and it["item_id"] in MAJ]
        for meth, pr in preds(b).items():
            ok = [pr[pos[(it["image_id"], it["item_id"].split("|", 2)[2])]] == MAJ[it["item_id"]] for it in its if (it["image_id"], it["item_id"].split("|", 2)[2]) in pos]
            if ok: PG.setdefault(b, {})[meth] = {"n": len(ok), "acc": 100 * float(np.mean(ok))}
    OUT["T1_panel_gold"] = PG
OUT["T8"] = T8
os.makedirs(os.path.dirname(RES), exist_ok=True); json.dump(OUT, open(RES, "w"), indent=1, default=float); print("wrote", RES)
