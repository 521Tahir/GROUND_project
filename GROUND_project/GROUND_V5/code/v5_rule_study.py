"""V5 decision-rule study on the existing V3 evidence (CPU only, no GPU). POST-HOC on inspected TEST splits: this study decides which rule
V5 deploys and pre-registers for the fresh V5 confirmatory split; its TEST numbers are reported as exploratory.

Candidate rules (all operating points selected on V3 DEV only, by the same criterion the V3 protocol used: three-state accuracy on
PartialMix, forced accuracy with a U-policy on Bool-V3):
  band      V3 deployed: banded leaf decisions + exact supervaluation (reproduces the frozen V3 number)
  crisp     single leaf threshold + exact supervaluation
  wmc       weighted model counting with external names free (P_min/P_max), thresholds (a, b)
  credal    Venn-Abers leaf intervals from DEV + exact credal bounds (P_min, P_max), thresholds (a, b)   [contains wmc, band, crisp]
  twotier   certified tier (per-leaf conformal risk control at alpha on DEV -> T/F/U -> exact supervaluation; determinate = certified)
            + credal tier for the rest (Venn-Abers intervals, thresholds (a, b)); alpha, a, b selected on DEV
Evidence variants: A4h = the V3 calibrator (historical DEV, unchanged); A4v = the same two-feature logistic calibrator refitted on the V3 DEV
leaf labels (DEV-only, legitimate).
Writes GROUND_V5/results/v5_rule_study.json."""
import json, os, sys, collections, itertools, math, time
import numpy as np
V3 = "/home/tahirahmad/GROUND_project/GROUND_V3"; V4 = "/home/tahirahmad/GROUND_project/GROUND_V4"; V5 = "/home/tahirahmad/GROUND_project/GROUND_V5"
sys.path.insert(0, V3 + "/code"); sys.path.insert(0, V4)
from credal.credal import credal_bounds, CredalBudgetError
from conformal.conformal import mondrian_thresholds, crc_thresholds, venn_abers_table
from ground_onto.semantics import T, F, U
from ground_onto.decide import eval3, concept_formula, decide
src = open(V3 + "/code/evaluation/v3_heldout.py").read(); G = {}
exec(src[:src.index("# ======================= HV3-1")], G)          # V3 machinery: p(i,c), DEC, GRID, qd/qt (PartialMix), bd/bt/REF/sel/force (Bool-V3), band
p = G["p"]; LEAVES = G["LEAVES"]; GOLD = G["GOLD"]; qd, qt, bd, bt = G["qd"], G["qt"], G["bd"], G["bt"]; CPM, CB, REF = G["CPM"], G["CB"], G["REF"]
metrics, pboot, boot2 = G["metrics"], G["pboot"], G["boot2"]; devimgs = G["devimgs"]; PQ, OW, OFF, pooled, sig, fit_lr = G["PQ"], G["OW"], G["OFF"], G["pooled"], G["sig"], G["H"]["fit_lr"]
band_pm = tuple(G["best"]); blo, bhi, bpol = G["blo"], G["bhi"], G["bpol"]
gb = np.array([q["gold"] for q in bt]); imgs_pm = [q["image_id"] for q in qt]; cats_pm = [q["category"] for q in qt]; imgs_b = [q["image_id"] for q in bt]; cats_b = [q["category"] for q in bt]
OUT = {"note": "post-hoc on inspected V3 TEST; operating points on V3 DEV only", "v3_band_pm": list(band_pm), "v3_rule_bool": [blo, bhi, bpol]}
# ---------------- evidence variants ----------------
def refit_v3dev():
    X = [[PQ[i][c], OW[i].get(c, 0.0), 1.0] for i in devimgs for c in LEAVES]; Y = [c in GOLD[i] for i in devimgs for c in LEAVES]; pool = fit_lr(X, Y); off = {}
    for c in LEAVES:
        xs = [[PQ[i][c], OW[i].get(c, 0.0), 1.0] for i in devimgs]; ys = [c in GOLD[i] for i in devimgs]
        if sum(ys) >= 3: off[c] = fit_lr(np.c_[np.asarray(xs) @ pool, np.ones(len(xs))], ys, l2=5.0)
    def pv(i, c):
        z = float(np.array([PQ[i][c], OW[i].get(c, 0.0), 1.0]) @ pool)
        if c in off: z = float(np.array([z, 1.0]) @ off[c])
        return sig(z)
    return pv
EVID = {"A4h": p, "A4v": refit_v3dev()}
# ---------------- helpers ----------------
def formula_pm(cat): return concept_formula(CPM, cat)
def vars_of(f, acc=None):
    acc = [] if acc is None else acc; k = next(iter(f))
    if k == "leaf": acc.append(f["leaf"])
    elif k == "missing": acc.append("?" + f["missing"])
    elif k == "not": vars_of(f["not"], acc)
    else: [vars_of(x, acc) for x in f[k]]
    return acc
A3 = {T: "YES", F: "NO", U: "UNKNOWN"}
def sv(f, dec): return A3[eval3(f, dec, "exact")]
def grid_ab(): return [(a, b) for a in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98) for b in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5) if a >= b]
def three_from_bounds(lo, hi, a, b): return "YES" if lo > a else "NO" if hi <= b else "UNKNOWN"
def acc3(pred, qs): return float(np.mean([a == q["gold3"] for a, q in zip(pred, qs)]))
def facc(pred, qs, pol): return float(np.mean([((a == "YES") or (a == "UNKNOWN" and pol == "YES")) == q["gold"] for a, q in zip(pred, qs)]))
def forced(pred, pol): return np.array([(a == "YES") or (a == "UNKNOWN" and pol == "YES") for a in pred])
def bounds_cache(pv, intervals_fn, qs, formula_fn):
    """(P_min, P_max) per question under interval function intervals_fn(i, c) -> (l, u); external names [0,1]."""
    out = []
    for q in qs:
        f = formula_fn(q["category"]); vs = sorted(set(vars_of(f)))
        iv = {v: ((0.0, 1.0) if v.startswith("?") else intervals_fn(q["image_id"], v)) for v in vs}
        try: out.append(credal_bounds(f, iv, budget=1 << 16))
        except CredalBudgetError: out.append((None, None))
    return out
def ci_vs(ref_correct, pred_correct, imgs, cats):
    return pboot(np.asarray(ref_correct, float) - np.asarray(pred_correct, float), imgs, cats)
# ---------------- per evidence variant ----------------
for ename, pv in EVID.items():
    t0 = time.time(); R = {}
    # calibration set for Venn-Abers / CRC: V3 DEV leaf instances (pooled over leaves) with calibrated score pv
    cal_s = np.array([pv(i, c) for i in devimgs for c in LEAVES]); cal_y = np.array([int(c in GOLD[i]) for i in devimgs for c in LEAVES]); cal_g = np.array([c for i in devimgs for c in LEAVES])
    VA = {}
    def va(i, c):
        k = (i, c)
        if k not in VA: VA[k] = tuple(venn_abers_table(cal_s, cal_y, [pv(i, c)], decimals=3)[0])
        return VA[k]
    point = lambda i, c: (pv(i, c), pv(i, c))
    DECb = lambda i, lo, hi: {c: (T if pv(i, c) > hi else F if pv(i, c) <= lo else U) for c in LEAVES}
    allp = np.array([pv(i, c) for i in devimgs for c in LEAVES]); LOWS = sorted(set(np.quantile(allp, np.linspace(0.80, 0.99, 25)).round(4)))
    GRID = [(lo, hi) for lo in LOWS for hi in sorted({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(1 - lo, 4)}) if hi > lo]
    # ===== PartialMix =====
    PMf = {q["category"]: formula_pm(q["category"]) for q in qd + qt}
    def pm_band(qs, lo, hi): return [sv(PMf[q["category"]], DECb(q["image_id"], lo, hi)) for q in qs]
    bb = max(GRID, key=lambda b: (acc3(pm_band(qd, *b), qd), -b[0])); pred = pm_band(qt, *bb); R["PartialMix"] = {"band": {"op": list(bb), **metrics(pred, qt)}}
    ref_pm = np.array([a == q["gold3"] for a, q in zip(pred, qt)], float) if ename == "A4h" else None
    tc = max(LOWS + [0.5], key=lambda t: (acc3(pm_band(qd, t, t), qd), -t)); pred = pm_band(qt, tc, tc); R["PartialMix"]["crisp"] = {"op": [tc], **metrics(pred, qt)}
    Bd = bounds_cache(pv, point, qd, PMf.__getitem__); Bt = bounds_cache(pv, point, qt, PMf.__getitem__)
    ab = max(grid_ab(), key=lambda ab_: acc3([three_from_bounds(*b_, *ab_) for b_ in Bd], qd)); pred = [three_from_bounds(*b_, *ab) for b_ in Bt]; R["PartialMix"]["wmc"] = {"op": list(ab), **metrics(pred, qt)}
    Cd = bounds_cache(pv, va, qd, PMf.__getitem__); Ct = bounds_cache(pv, va, qt, PMf.__getitem__)
    ab = max(grid_ab(), key=lambda ab_: acc3([three_from_bounds(*b_, *ab_) for b_ in Cd], qd)); pred = [three_from_bounds(*b_, *ab) for b_ in Ct]; R["PartialMix"]["credal"] = {"op": list(ab), **metrics(pred, qt)}
    # two-tier: CRC per-leaf thresholds at alpha (Mondrian with pooled fallback) -> certified tier; credal tier for U
    def crc_dec(alpha):
        M = mondrian_thresholds(cal_s, cal_y, cal_g, alpha); P_ = crc_thresholds(cal_s, cal_y, alpha)
        thr = {c: tuple(x if x is not None else y for x, y in zip(M.get(c, (None, None)), P_)) for c in LEAVES}
        def d(i): return {c: (T if thr[c][1] is not None and pv(i, c) > thr[c][1] else F if thr[c][0] is not None and pv(i, c) <= thr[c][0] else U) for c in LEAVES}
        return d, thr
    best = None
    for alpha in (0.01, 0.02, 0.05, 0.1, 0.2):
        d, thr = crc_dec(alpha); t1 = [sv(PMf[q["category"]], d(q["image_id"])) for q in qd]
        for ab_ in grid_ab():
            pr = [a if a != "UNKNOWN" else three_from_bounds(*b_, *ab_) for a, b_ in zip(t1, Cd)]; sc = acc3(pr, qd)
            if best is None or sc > best[0] + 1e-12: best = (sc, alpha, ab_)
    _, alpha, ab = best; d, thr = crc_dec(alpha); t1 = [sv(PMf[q["category"]], d(q["image_id"])) for q in qt]
    pred = [a if a != "UNKNOWN" else three_from_bounds(*b_, *ab) for a, b_ in zip(t1, Ct)]
    R["PartialMix"]["twotier"] = {"op": {"alpha": alpha, "a_b": list(ab)}, "certified_share": 100 * float(np.mean([a != "UNKNOWN" for a in t1])),
                                  "certified_acc": 100 * float(np.mean([a == q["gold3"] for a, q in zip(t1, qt) if a != "UNKNOWN"])), **metrics(pred, qt)}
    # ===== Bool-V3 (forced) =====
    def b_band(qs, lo, hi): return [sv(REF[q["category"]], DECb(q["image_id"], lo, hi)) for q in qs]
    bbest = None
    for lo, hi in GRID:
        a_ = b_band(bd, lo, hi)
        for pol in ("YES", "NO"):
            s = facc(a_, bd, pol)
            if bbest is None or s > bbest[0] + 1e-12: bbest = (s, lo, hi, pol)
    _, lo, hi, pol = bbest; pr = forced(b_band(bt, lo, hi), pol); R["Bool-V3"] = {"band": {"op": [lo, hi, pol], "acc": 100 * float(np.mean(pr == gb))}}
    ref_b = (pr == gb).astype(float) if ename == "A4h" else None
    cbest = None
    for t in LOWS + [0.5]:
        a_ = b_band(bd, t, t)
        for pol in ("YES", "NO"):
            s = facc(a_, bd, pol)
            if cbest is None or s > cbest[0] + 1e-12: cbest = (s, t, pol)
    _, t, pol = cbest; pr = forced(b_band(bt, t, t), pol); R["Bool-V3"]["crisp"] = {"op": [t, pol], "acc": 100 * float(np.mean(pr == gb))}
    Bd = bounds_cache(pv, point, bd, REF.__getitem__); Bt = bounds_cache(pv, point, bt, REF.__getitem__)       # degenerate intervals -> lo == hi == P(f)
    ts = np.linspace(0.05, 0.95, 91); tw = max(ts, key=lambda t_: float(np.mean([(b_[0] > t_) == q["gold"] for b_, q in zip(Bd, bd)])))
    pr = np.array([b_[0] > tw for b_ in Bt]); R["Bool-V3"]["wmc"] = {"op": [float(tw)], "acc": 100 * float(np.mean(pr == gb))}
    Cd = bounds_cache(pv, va, bd, REF.__getitem__); Ct = bounds_cache(pv, va, bt, REF.__getitem__)
    # credal forced rule: YES iff midpoint > t (contains wmc); report also the three-state coverage
    cb = max(ts, key=lambda t_: float(np.mean([((b_[0] + b_[1]) / 2 > t_) == q["gold"] for b_, q in zip(Cd, bd)])))
    pr = np.array([(b_[0] + b_[1]) / 2 > cb for b_ in Ct]); R["Bool-V3"]["credal"] = {"op": [float(cb)], "acc": 100 * float(np.mean(pr == gb))}
    best = None
    for alpha in (0.01, 0.02, 0.05, 0.1, 0.2):
        d, thr = crc_dec(alpha); t1 = [sv(REF[q["category"]], d(q["image_id"])) for q in bd]
        for t_ in ts:
            prd = [(a == "YES") if a != "UNKNOWN" else ((b_[0] + b_[1]) / 2 > t_) for a, b_ in zip(t1, Cd)]; s = float(np.mean([x == q["gold"] for x, q in zip(prd, bd)]))
            if best is None or s > best[0] + 1e-12: best = (s, alpha, float(t_))
    _, alpha, t_ = best; d, thr = crc_dec(alpha); t1 = [sv(REF[q["category"]], d(q["image_id"])) for q in bt]
    pr = np.array([(a == "YES") if a != "UNKNOWN" else ((b_[0] + b_[1]) / 2 > t_) for a, b_ in zip(t1, Ct)])
    R["Bool-V3"]["twotier"] = {"op": {"alpha": alpha, "t": t_}, "certified_share": 100 * float(np.mean([a != "UNKNOWN" for a in t1])),
                               "certified_acc": 100 * float(np.mean([(a == "YES") == q["gold"] for a, q in zip(t1, bt) if a != "UNKNOWN"])), "acc": 100 * float(np.mean(pr == gb))}
    R["seconds"] = time.time() - t0; OUT[ename] = R
    print(ename, "PM", {k: round(v["acc3"], 2) for k, v in R["PartialMix"].items()}, "Bool", {k: round(v["acc"], 2) for k, v in R["Bool-V3"].items()}, f"{R['seconds']:.0f}s", flush=True)
# ---------------- paired CIs of every rule against the frozen V3 deployment (A4h band) ----------------
def pred_correct_pm(ename, rule):
    return None
os.makedirs(V5 + "/results", exist_ok=True); json.dump(OUT, open(V5 + "/results/v5_rule_study.json", "w"), indent=1); print("wrote", V5 + "/results/v5_rule_study.json")
